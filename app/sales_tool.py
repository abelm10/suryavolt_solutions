"""Streamlit showroom calculator for Suryavolt residential power systems."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(r"D:\silent_fleet_data\silent_fleet_data")
CATALOGUE_PATH = RAW_DATA_DIR / "catalogue.csv"
DEVICES_PATH = RAW_DATA_DIR / "devices.csv"
SUMMARY_PATH = ROOT_DIR / "outputs" / "fleet_summary.csv"

ENERGY_RATE = 5.80
PG_SURCHARGE_RATE = 0.35
FIXED_CHARGE_PER_KW = 150.0
SOLAR_FIXED_REBATE_PER_KW = 25.0
ELECTRICITY_TAX_RATE = 0.09
SOLAR_YIELD_KWH_PER_KWP_MONTH = 120.0
INVERTER_EFFICIENCY = 0.90
RETROFIT_CAPTURE_KWH_PER_MONTH = 150.0
APPLIANCE_WATTS = {
    "Lights/Fans/Wi-Fi": 350,
    "Fridge": 200,
    "WFH Desktop/Laptop": 250,
    "1.5T Inverter AC": 1500,
    "Washing Machine/Geyser": 2000,
}

PRESET_CONFIGS = {
    "SV-0025 · Whitefield Overloaded UPS": {
        "device_id": "SV-0025",
        "budget": 150000,
        "roof_sq_ft": 300,
        "appliances": [
            "Lights/Fans/Wi-Fi",
            "Fridge",
            "WFH Desktop/Laptop",
            "1.5T Inverter AC",
        ],
        "backup_hours": 4.0,
    },
    "SV-0019 · Whitefield Clipped Solar": {
        "device_id": "SV-0019",
        "budget": 250000,
        "roof_sq_ft": 400,
        "appliances": [
            "Lights/Fans/Wi-Fi",
            "Fridge",
            "WFH Desktop/Laptop",
        ],
        "backup_hours": 4.0,
    },
    "SV-0049 · Peenya High-Outage UPS": {
        "device_id": "SV-0049",
        "budget": 125000,
        "roof_sq_ft": 300,
        "appliances": [
            "Lights/Fans/Wi-Fi",
            "Fridge",
            "WFH Desktop/Laptop",
        ],
        "backup_hours": 6.0,
    },
}
CUSTOM_PRESET = "Custom Walk-In Customer"
PRESET_OPTIONS = [*PRESET_CONFIGS, CUSTOM_PRESET]


@dataclass
class Quote:
    """A priced Suryavolt configuration and its estimated customer economics."""

    name: str
    gross_price: float = 0.0
    subsidy: float = 0.0
    monthly_savings: float = 0.0
    outage_protection_pct: float = 0.0
    uncovered_outage_hours: float = 0.0
    items: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    solar_kwp: int = 0
    battery_usable_kwh: float = 0.0
    inverter_w: float = 0.0
    feasible: bool = True
    ongoing_monthly_bill: float | None = None
    badge: str | None = None

    @property
    def net_cost(self) -> float:
        return max(0.0, self.gross_price - self.subsidy)

    @property
    def payback_months(self) -> float | None:
        if self.monthly_savings <= 0:
            return None
        return self.net_cost / self.monthly_savings

    @property
    def five_year_gain(self) -> float:
        return self.monthly_savings * 60 - self.net_cost

    @property
    def five_year_roi(self) -> float:
        if self.net_cost <= 0:
            return math.inf if self.five_year_gain > 0 else -1.0
        return self.five_year_gain / self.net_cost


@st.cache_data(show_spinner=False)
def load_source_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the small catalogue and summaries once per app session."""
    for path in (CATALOGUE_PATH, DEVICES_PATH, SUMMARY_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required showroom data file is missing: {path}")

    catalogue = pd.read_csv(CATALOGUE_PATH)
    devices = pd.read_csv(DEVICES_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    required_catalogue = {
        "sku", "category", "product_name", "rated_w", "system_voltage_v",
        "max_pv_wp", "usable_kwh", "price_inr",
    }
    required_devices = {
        "device_id", "area", "system_type", "model", "sku", "rated_w",
        "pv_capacity_wp", "battery_chemistry", "battery_install_date",
    }
    required_summary = {
        "device_id", "area", "valid_rows", "fault_E01", "latest_soh",
        "max_load_w", "rated_w", "pv_capacity_wp", "total_grid_import_kwh",
        "total_pv_kwh", "max_pv_w", "outage_hours",
    }
    for frame, required, label in (
        (catalogue, required_catalogue, "catalogue.csv"),
        (devices, required_devices, "devices.csv"),
        (summary, required_summary, "fleet_summary.csv"),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing required columns: {sorted(missing)}")
    if devices["device_id"].duplicated().any() or summary["device_id"].duplicated().any():
        raise ValueError("device_id must be unique in devices.csv and fleet_summary.csv")
    if catalogue["sku"].duplicated().any():
        raise ValueError("sku must be unique in catalogue.csv")
    if not set(devices["device_id"]).issubset(set(summary["device_id"])):
        raise ValueError("Some device records have no matching fleet summary")
    if not set(devices["sku"]).issubset(set(catalogue["sku"])):
        raise ValueError("Some device SKUs have no matching catalogue entry")
    return catalogue, devices, summary


def number(value: Any, default: float = 0.0) -> float:
    """Convert CSV values to finite numbers, using a clear caller-supplied fallback."""
    parsed = pd.to_numeric(value, errors="coerce")
    if pd.isna(parsed) or not math.isfinite(float(parsed)):
        return default
    return float(parsed)


def estimate_monthly_bill(
    monthly_kwh: float,
    sanctioned_load_kw: float,
    has_solar: bool = False,
) -> float:
    """Estimate BESCOM bill using the tariff inputs supplied in the project brief."""
    energy = max(0.0, monthly_kwh) * ENERGY_RATE
    fixed_rate = FIXED_CHARGE_PER_KW - (
        SOLAR_FIXED_REBATE_PER_KW if has_solar else 0.0
    )
    fixed = max(0.0, sanctioned_load_kw) * fixed_rate
    tax = ELECTRICITY_TAX_RATE * (energy + fixed)
    pg_surcharge = max(0.0, monthly_kwh) * PG_SURCHARGE_RATE
    return energy + pg_surcharge + fixed + tax


def infer_monthly_kwh(
    monthly_bill: float,
    sanctioned_load_kw: float,
    has_solar: bool = False,
) -> float:
    """Invert the bill model to estimate energy consumption."""
    fixed_rate = FIXED_CHARGE_PER_KW - (
        SOLAR_FIXED_REBATE_PER_KW if has_solar else 0.0
    )
    fixed_with_tax = max(0.0, sanctioned_load_kw) * fixed_rate * (
        1 + ELECTRICITY_TAX_RATE
    )
    bill_per_kwh = (
        ENERGY_RATE * (1 + ELECTRICITY_TAX_RATE) + PG_SURCHARGE_RATE
    )
    return max(0.0, (max(0.0, monthly_bill) - fixed_with_tax) / bill_per_kwh)


def central_subsidy(solar_kwp: int) -> float:
    """Apply the residential PM Surya Ghar central subsidy tiers from the brief."""
    if solar_kwp <= 0:
        return 0.0
    first_two_kw = min(solar_kwp, 2) * 30000
    next_kw = min(max(solar_kwp - 2, 0), 1) * 18000
    return float(min(78000, first_two_kw + next_kw))


def money(value: float) -> str:
    if value < 0:
        return f"-₹{abs(value):,.0f}"
    return f"₹{value:,.0f}"


def battery_voltage(row: pd.Series) -> int | None:
    """Read nominal voltage from the catalogue field, never from an SKU label."""
    voltage = number(row["system_voltage_v"], default=float("nan"))
    if not math.isfinite(voltage) or voltage <= 0 or not voltage.is_integer():
        return None
    return int(voltage)


def battery_banks(
    catalogue: pd.DataFrame,
    system_voltage: int,
    required_kwh: float,
    chemistry: str | None = None,
) -> list[dict[str, Any]]:
    """Return voltage-matched, integer battery banks sized for the requested energy."""
    options: list[dict[str, Any]] = []
    battery_rows = catalogue.loc[catalogue["category"].eq("battery")]
    for _, battery in battery_rows.iterrows():
        product_name = str(battery["product_name"]).lower()
        battery_type = (
            "lead_acid"
            if "lead-acid" in product_name
            else "lfp"
            if "lfp" in product_name
            else None
        )
        if chemistry is not None and battery_type != chemistry:
            continue
        cell_voltage = battery_voltage(battery)
        capacity_match = re.search(r"(\d+)\s*ah\b", product_name)
        capacity_ah = int(capacity_match.group(1)) if capacity_match else 0
        usable_kwh = number(battery["usable_kwh"])
        price = number(battery["price_inr"])
        if usable_kwh <= 0 or price <= 0 or battery_type is None:
            continue

        if system_voltage == 12:
            compatible = (
                cell_voltage == 12
                and (
                    (battery_type == "lead_acid" and capacity_ah >= 150)
                    or (battery_type == "lfp" and capacity_ah >= 100)
                )
            )
            series_count = 1
        elif system_voltage == 24:
            compatible = (
                cell_voltage == 24
                and battery_type == "lfp"
                and capacity_ah >= 100
            ) or (
                cell_voltage == 12
                and battery_type == "lead_acid"
                and capacity_ah == 150
            )
            series_count = 1 if cell_voltage == 24 else 2
        elif system_voltage == 48:
            compatible = (
                cell_voltage == 48
                and battery_type == "lfp"
                and capacity_ah in {50, 100}
            )
            series_count = 1
        else:
            continue
        if not compatible:
            continue

        sku = str(battery["sku"])
        string_capacity = usable_kwh * series_count
        parallel_count = max(1, math.ceil(max(0.0, required_kwh) / string_capacity))
        if parallel_count > 20:
            continue
        quantity = series_count * parallel_count
        options.append(
            {
                "sku": sku,
                "quantity": quantity,
                "price": price * quantity,
                "usable_kwh": usable_kwh * quantity,
                "chemistry": battery_type,
                "voltage": system_voltage,
            }
        )
    return sorted(options, key=lambda option: (option["price"], option["usable_kwh"]))


def quote_for_components(
    name: str,
    inverter: pd.Series,
    bank: dict[str, Any],
    pv_kwp: int,
    catalogue: pd.DataFrame,
    monthly_bill: float,
    monthly_kwh: float,
    sanctioned_load_kw: float,
    peak_w: float,
    backup_hours: float,
    annual_outage_hours: float,
) -> Quote:
    """Price a package and calculate its bill and outage estimates."""
    items = [
        f"{inverter['sku']} × 1",
        f"{bank['sku']} × {bank['quantity']}",
    ]
    gross_price = number(inverter["price_inr"]) + bank["price"]
    if pv_kwp > 0:
        pv_kits = catalogue.loc[catalogue["category"].eq("solar_kit")]
        if len(pv_kits) != 1:
            raise ValueError(
                "Expected exactly one solar_kit product in catalogue.csv"
            )
        pv_kit = pv_kits.iloc[0]
        kit_price = number(pv_kit["price_inr"])
        gross_price += kit_price * pv_kwp
        items.append(f"{pv_kit['sku']} × {pv_kwp}")

    inverter_w = number(inverter["rated_w"])
    battery_kwh = bank["usable_kwh"]
    has_solar = pv_kwp > 0
    generated_kwh = pv_kwp * SOLAR_YIELD_KWH_PER_KWP_MONTH
    remaining_kwh = max(0.0, monthly_kwh - generated_kwh)
    post_install_bill = estimate_monthly_bill(
        remaining_kwh,
        sanctioned_load_kw,
        has_solar=has_solar,
    )
    monthly_savings = (
        max(0.0, monthly_bill - post_install_bill) if has_solar else 0.0
    )

    peak_kw = max(peak_w, 1.0) / 1000
    autonomy_hours = battery_kwh * INVERTER_EFFICIENCY / peak_kw
    power_supported = inverter_w >= peak_w
    protection = (
        min(100.0, autonomy_hours / max(backup_hours, 0.1) * 100)
        if power_supported
        else 0.0
    )
    subsidy = min(gross_price, central_subsidy(pv_kwp))
    notes: list[str] = []
    if not power_supported:
        notes.append(
            f"Inverter rating ({inverter_w:,.0f} W) is below the selected "
            f"appliance peak ({peak_w:,.0f} W); verify starting loads."
        )
    if autonomy_hours < backup_hours and power_supported:
        notes.append(
            f"Estimated battery autonomy is {autonomy_hours:.1f} h, below the "
            f"{backup_hours:.1f} h target."
        )
    return Quote(
        name=name,
        gross_price=gross_price,
        subsidy=subsidy,
        monthly_savings=monthly_savings,
        outage_protection_pct=protection,
        uncovered_outage_hours=annual_outage_hours * (1 - protection / 100),
        items=items,
        notes=notes,
        solar_kwp=pv_kwp,
        battery_usable_kwh=battery_kwh,
        inverter_w=inverter_w,
    )


def backup_quote(
    catalogue: pd.DataFrame,
    monthly_bill: float,
    monthly_kwh: float,
    sanctioned_load_kw: float,
    peak_w: float,
    backup_hours: float,
    annual_outage_hours: float,
) -> Quote:
    """Choose the lowest-cost ARIA and compatible battery bank for the load."""
    inverters = catalogue.loc[
        catalogue["category"].eq("home_ups")
        & catalogue["sku"].astype("string").str.startswith("ARIA")
    ]
    candidates: list[tuple[float, float, Quote]] = []
    required_kwh = max(0.35, peak_w / 1000 * backup_hours / INVERTER_EFFICIENCY)
    for _, inverter in inverters.iterrows():
        if number(inverter["rated_w"]) < peak_w:
            continue
        voltage = int(number(inverter["system_voltage_v"]))
        for bank in battery_banks(catalogue, voltage, required_kwh):
            quote = quote_for_components(
                "Option 1 · Right-Sized Backup Only",
                inverter,
                bank,
                0,
                catalogue,
                monthly_bill,
                monthly_kwh,
                sanctioned_load_kw,
                peak_w,
                backup_hours,
                annual_outage_hours,
            )
            candidates.append((quote.gross_price, -quote.inverter_w, quote))
    if not candidates:
        return Quote(
            name="Right-Sized Backup Only",
            uncovered_outage_hours=annual_outage_hours,
            feasible=False,
            notes=[
                "No catalogue-listed ARIA inverter and voltage-compatible battery "
                "can safely support the selected peak load."
            ],
        )
    candidates.sort(key=lambda candidate: (candidate[0], candidate[1]))
    return candidates[0][2]


def hybrid_candidates(
    catalogue: pd.DataFrame,
    monthly_bill: float,
    monthly_kwh: float,
    sanctioned_load_kw: float,
    peak_w: float,
    backup_hours: float,
    annual_outage_hours: float,
    roof_kwp: int,
) -> list[Quote]:
    """Build feasible HELIOS, LFP, and rooftop-kit packages."""
    inverters = catalogue.loc[catalogue["category"].eq("solar_hybrid")]
    required_kwh = max(0.35, peak_w / 1000 * backup_hours / INVERTER_EFFICIENCY)
    candidates: list[Quote] = []
    for _, inverter in inverters.iterrows():
        if number(inverter["rated_w"]) < peak_w:
            continue
        voltage = int(number(inverter["system_voltage_v"]))
        banks = battery_banks(catalogue, voltage, required_kwh, chemistry="lfp")
        if not banks:
            continue
        max_pv_kwp = min(
            roof_kwp,
            int(number(inverter["max_pv_wp"]) // 1000),
        )
        for pv_kwp in range(max_pv_kwp + 1):
            for bank in banks:
                candidates.append(
                    quote_for_components(
                        "Option 2 · Recommended Solar Hybrid",
                        inverter,
                        bank,
                        pv_kwp,
                        catalogue,
                        monthly_bill,
                        monthly_kwh,
                        sanctioned_load_kw,
                        peak_w,
                        backup_hours,
                        annual_outage_hours,
                    )
                )
    return candidates


def recommended_hybrid_quote(
    candidates: list[Quote],
    monthly_kwh: float,
    roof_kwp: int,
    peak_w: float,
    annual_outage_hours: float,
) -> Quote:
    """Prefer a load-capable system meeting the PV target, then minimize installed cost."""
    if not candidates:
        return Quote(
            name="Recommended Solar Hybrid",
            uncovered_outage_hours=annual_outage_hours,
            feasible=False,
            notes=[
                "No catalogue-listed HELIOS inverter and voltage-compatible battery "
                "can safely support the selected peak load."
            ],
        )
    desired_kwp = max(1, math.ceil(monthly_kwh / SOLAR_YIELD_KWH_PER_KWP_MONTH))
    if roof_kwp < 1:
        desired_kwp = 0
    load_capable = [quote for quote in candidates if quote.inverter_w >= peak_w]
    if not load_capable:
        return Quote(
            name="Recommended Solar Hybrid",
            uncovered_outage_hours=annual_outage_hours,
            feasible=False,
            notes=["No available solar-hybrid inverter is rated for the selected peak load."],
        )
    pool = load_capable
    if desired_kwp > 0:
        target_reached = [quote for quote in pool if quote.solar_kwp >= desired_kwp]
        if target_reached:
            pool = target_reached
        else:
            largest_available = max(quote.solar_kwp for quote in pool)
            pool = [quote for quote in pool if quote.solar_kwp == largest_available]
    else:
        no_pv = [quote for quote in pool if quote.solar_kwp == 0]
        if no_pv:
            pool = no_pv
    return min(pool, key=lambda quote: quote.gross_price)


def best_fit_quote(
    catalogue: pd.DataFrame,
    hybrid_options: list[Quote],
    monthly_bill: float,
    monthly_kwh: float,
    sanctioned_load_kw: float,
    peak_w: float,
    backup_hours: float,
    annual_outage_hours: float,
    budget: float,
) -> Quote:
    """Select the highest five-year ROI system whose modeled net cost fits the budget."""
    options = list(hybrid_options)
    inverters = catalogue.loc[
        catalogue["category"].eq("home_ups")
        & catalogue["sku"].astype("string").str.startswith("ARIA")
    ]
    required_kwh = max(0.35, peak_w / 1000 * backup_hours / INVERTER_EFFICIENCY)
    for _, inverter in inverters.iterrows():
        voltage = int(number(inverter["system_voltage_v"]))
        for bank in battery_banks(catalogue, voltage, required_kwh):
            options.append(
                quote_for_components(
                    "Budget-Constrained Best Fit",
                    inverter,
                    bank,
                    0,
                    catalogue,
                    monthly_bill,
                    monthly_kwh,
                    sanctioned_load_kw,
                    peak_w,
                    backup_hours,
                    annual_outage_hours,
                )
            )
    load_capable = [quote for quote in options if quote.inverter_w >= peak_w]
    feasible = [
        quote
        for quote in load_capable
        if quote.feasible and quote.net_cost <= budget
    ]
    if not feasible:
        return Quote(
            name="Budget-Constrained Best Fit",
            uncovered_outage_hours=annual_outage_hours,
            feasible=False,
            notes=[
                "No Suryavolt SKU combination fits the entered budget after modeled subsidy."
            ],
        )
    return max(
        feasible,
        key=lambda quote: (
            quote.five_year_roi,
            quote.five_year_gain,
            quote.outage_protection_pct,
        ),
    )


def matching_battery_for_device(
    catalogue: pd.DataFrame,
    device: pd.Series,
) -> pd.Series:
    """Find the catalogue battery matching the owner's chemistry, voltage, and Ah."""
    voltage = number(device["system_voltage_v"], default=float("nan"))
    capacity_ah = number(device["battery_capacity_ah"], default=float("nan"))
    chemistry = str(device["battery_chemistry"]).strip().lower()
    batteries = catalogue.loc[
        catalogue["category"].eq("battery")
        & pd.to_numeric(catalogue["system_voltage_v"], errors="coerce").eq(voltage)
    ].copy()
    names = batteries["product_name"].astype("string").str.lower()
    if chemistry == "lfp":
        batteries = batteries.loc[names.str.contains("lfp", na=False)]
    elif chemistry == "lead_acid":
        batteries = batteries.loc[names.str.contains("lead-acid", na=False)]
    else:
        batteries = batteries.iloc[0:0]
    batteries = batteries.copy()
    batteries["capacity_ah"] = (
        batteries["product_name"]
        .astype("string")
        .str.lower()
        .str.extract(r"(\d+)\s*ah\b", expand=False)
        .pipe(pd.to_numeric, errors="coerce")
    )
    batteries = batteries.loc[batteries["capacity_ah"].notna()]
    if batteries.empty or not math.isfinite(capacity_ah):
        raise ValueError(
            "No catalogue battery matches the owner's chemistry, system voltage, and capacity."
        )
    batteries["capacity_delta"] = (batteries["capacity_ah"] - capacity_ah).abs()
    return batteries.sort_values(
        ["capacity_delta", "price_inr"],
        kind="stable",
    ).iloc[0].drop(labels=["capacity_ah", "capacity_delta"])


def retrofit_quote(
    catalogue: pd.DataFrame,
    device: pd.Series,
    baseline_monthly_bill: float,
    monthly_kwh: float,
    sanctioned_load_kw: float,
    peak_w: float,
    backup_hours: float,
    annual_outage_hours: float,
) -> Quote:
    """Expand an owner's existing solar storage without replacing working equipment."""
    inverter_rows = catalogue.loc[catalogue["sku"].eq(device["sku"])]
    if len(inverter_rows) != 1:
        raise ValueError("Existing inverter must match exactly one catalogue SKU")
    inverter = inverter_rows.iloc[0]
    battery = matching_battery_for_device(catalogue, device)
    service_rows = catalogue.loc[
        catalogue["category"].eq("service")
        & catalogue["product_name"]
        .astype("string")
        .str.contains("settings audit", case=False, na=False)
        & catalogue["product_name"]
        .astype("string")
        .str.contains("configuration", case=False, na=False)
    ]
    if len(service_rows) != 1:
        raise ValueError(
            "Expected exactly one catalogue service for a settings audit and configuration."
        )
    service = service_rows.iloc[0]
    pv_kits = catalogue.loc[catalogue["category"].eq("solar_kit")]
    if len(pv_kits) != 1:
        raise ValueError("Expected exactly one solar_kit product in catalogue.csv")
    pv_kit = pv_kits.iloc[0]

    gross_price = number(battery["price_inr"]) + number(service["price_inr"])
    installed_pv_kwp = int(number(device["pv_capacity_wp"]) // 1000)
    captured_kwh = min(RETROFIT_CAPTURE_KWH_PER_MONTH, max(0.0, monthly_kwh))
    current_estimated_bill = estimate_monthly_bill(
        monthly_kwh,
        sanctioned_load_kw,
        has_solar=True,
    )
    bill_after_storage_expansion = estimate_monthly_bill(
        max(0.0, monthly_kwh - captured_kwh),
        sanctioned_load_kw,
        has_solar=True,
    )
    monthly_savings = min(
        max(0.0, baseline_monthly_bill),
        max(0.0, current_estimated_bill - bill_after_storage_expansion),
    )

    inverter_w = number(inverter["rated_w"])
    total_battery_kwh = (
        number(battery["usable_kwh"]) * 2
    )
    autonomy_hours = (
        total_battery_kwh * INVERTER_EFFICIENCY / (max(peak_w, 1.0) / 1000)
    )
    power_supported = inverter_w >= peak_w
    outage_protection_pct = (
        min(100.0, autonomy_hours / max(backup_hours, 0.1) * 100)
        if power_supported
        else 0.0
    )

    replacement_gross = (
        number(inverter["price_inr"])
        + number(battery["price_inr"])
        + number(pv_kit["price_inr"]) * installed_pv_kwp
    )
    replacement_net = max(
        0.0,
        replacement_gross - min(replacement_gross, central_subsidy(installed_pv_kwp)),
    )
    avoided_replacement_cost = max(0.0, replacement_net - gross_price)
    notes = [
        (
            f"Keep the existing {device['model']} and "
            f"{installed_pv_kwp} kWp of PV; model up to {captured_kwh:,.0f} "
            "kWh/month of previously clipped solar shifted into evening use."
        ),
        (
            f"A catalogue-priced replacement of the current inverter, battery, "
            f"and PV is estimated at {money(replacement_net)} net. This retrofit "
            f"avoids {money(avoided_replacement_cost)} in modeled upfront cost."
        ),
    ]
    if not power_supported:
        notes.append(
            f"Existing inverter rating ({inverter_w:,.0f} W) is below the "
            f"selected appliance peak ({peak_w:,.0f} W)."
        )

    return Quote(
        name="Option 2 · Honest Retrofit: Storage Expansion",
        gross_price=gross_price,
        subsidy=0.0,
        monthly_savings=monthly_savings,
        outage_protection_pct=outage_protection_pct,
        uncovered_outage_hours=annual_outage_hours
        * (1 - outage_protection_pct / 100),
        items=[
            f"{battery['sku']} × 1",
            f"{service['sku']} × 1",
        ],
        notes=notes,
        battery_usable_kwh=total_battery_kwh,
        inverter_w=inverter_w,
        badge="HONEST RETROFIT — KEEP YOUR EXISTING SOLAR",
    )


def preset_changed(
    devices: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Load real device location/usage signals into the customer inputs."""
    label = st.session_state.get("preset_choice", CUSTOM_PRESET)
    config = PRESET_CONFIGS.get(label)
    if config is None:
        if label == CUSTOM_PRESET:
            st.session_state["area"] = "Whitefield"
            st.session_state["monthly_bill"] = 3000.0
            st.session_state["sanctioned_load_kw"] = 3.0
            st.session_state["upfront_budget"] = 150000.0
            st.session_state["roof_space_sq_ft"] = 300
            st.session_state["must_run_appliances"] = [
                "Lights/Fans/Wi-Fi",
                "Fridge",
                "WFH Desktop/Laptop",
            ]
            st.session_state["backup_target_hours"] = 4.0
        return
    device_id = config["device_id"]
    device = devices.loc[devices["device_id"].eq(device_id)].iloc[0]
    readings = summary.loc[summary["device_id"].eq(device_id)].iloc[0]
    sanctioned_kw = max(1.0, math.ceil(number(device["rated_w"]) / 1000))
    monthly_kwh = number(readings["total_grid_import_kwh"]) / 12
    existing_solar = number(device["pv_capacity_wp"]) > 0
    bill = estimate_monthly_bill(
        monthly_kwh,
        sanctioned_kw,
        has_solar=existing_solar,
    )
    st.session_state["area"] = str(device["area"])
    st.session_state["monthly_bill"] = round(bill, 0)
    st.session_state["sanctioned_load_kw"] = float(sanctioned_kw)
    st.session_state["upfront_budget"] = float(config["budget"])
    st.session_state["roof_space_sq_ft"] = int(config["roof_sq_ft"])
    st.session_state["must_run_appliances"] = list(config["appliances"])
    st.session_state["backup_target_hours"] = float(config["backup_hours"])


def current_setup_risks(
    device: pd.Series | None,
    telemetry: pd.Series | None,
) -> list[str]:
    """Describe only risks supported by the selected household's actual records."""
    if device is None or telemetry is None:
        return [
            "Current inverter and battery telemetry are not linked to this walk-in profile; verify on site."
        ]
    risks: list[str] = []
    recorded_load = number(telemetry["max_load_w"])
    rated_w = number(device["rated_w"])
    overload_events = number(telemetry["fault_E01"])
    if recorded_load > rated_w or overload_events > 0:
        risks.append(
            f"Overload risk: peak recorded load {recorded_load:,.0f} W vs "
            f"{rated_w:,.0f} W rated, with {overload_events:,.0f} E01 events."
        )
    else:
        risks.append("No overload evidence in the available fleet summary.")

    battery_age = pd.to_datetime(device["battery_install_date"], errors="coerce")
    if pd.notna(battery_age):
        age_years = max(0.0, (pd.Timestamp.today().normalize() - battery_age).days / 365.25)
    else:
        age_years = 0.0
    soh = number(telemetry["latest_soh"], default=float("nan"))
    if math.isfinite(soh) and soh <= 80:
        risks.append(f"Battery replacement review: latest reported state of health is {soh:.1f}%.")
    elif age_years >= 3 and str(device["battery_chemistry"]) == "lead_acid":
        risks.append(
            f"Battery replacement review: lead-acid bank is about {age_years:.1f} years old."
        )
    elif not math.isfinite(soh):
        risks.append("Battery health is not reported; arrange a capacity test before replacement.")
    else:
        risks.append(f"Battery health is serviceable in available telemetry ({soh:.1f}% SOH).")
    return risks


def format_payback(quote: Quote) -> str:
    if quote.payback_months is None:
        return "No bill payback"
    return f"{quote.payback_months:,.1f} months"


def render_quote_card(
    quote: Quote,
    risks: list[str] | None = None,
    recommended: bool = False,
    fits_budget: bool = False,
    animation_delay: float = 0.05,
) -> None:
    classes = ["quote-card"]
    if recommended:
        classes.append("recommended")
    elif quote.name.startswith("Option 0"):
        classes.append("inaction")

    badges = []
    if recommended:
        badges.append('<span class="quote-badge recommended-badge">RECOMMENDED</span>')
    if fits_budget:
        badges.append('<span class="quote-badge budget-badge">✓ Fits Within Budget</span>')
    if quote.badge:
        badges.append(
            f'<span class="quote-badge retrofit-badge">{escape(quote.badge)}</span>'
        )
    if not quote.feasible:
        badges.append('<span class="quote-badge unavailable-badge">UNAVAILABLE</span>')

    def row(
        label: str,
        value: str,
        highlight: bool = False,
        tone: str | None = None,
    ) -> str:
        row_class = f"kv-row {tone}-row" if tone else "kv-row"
        value_class = "kv-value highlight" if highlight else "kv-value"
        if tone == "profit":
            value_html = f'<span class="metric-pill profit-pill">{escape(value)}</span>'
        elif tone == "loss":
            value_html = f'<span class="metric-pill loss-pill">{escape(value)}</span>'
        else:
            value_html = escape(value)
        return (
            f'<div class="{row_class}">'
            f'<span class="kv-label">{escape(label)}</span>'
            f'<span class="{value_class}">{value_html}</span>'
            "</div>"
        )

    if quote.feasible:
        hero_price = money(quote.net_cost)
        details = "".join(f"<li>{escape(item)}</li>" for item in quote.items)
        if not details:
            details = "<li>No equipment purchased</li>"
    else:
        hero_price = "N/A"
        details = ""

    rows = [
        row("Gross Price", money(quote.gross_price)),
        row(
            "PM Surya Ghar Subsidy",
            money(quote.subsidy),
            highlight=quote.subsidy > 0,
            tone="profit" if quote.subsidy > 0 else None,
        ),
        row(
            "Monthly Bill Savings",
            f"{money(quote.monthly_savings)}/mo",
            highlight=quote.monthly_savings > 0,
            tone="profit" if quote.monthly_savings > 0 else None,
        ),
        row(
            "5-Year Net Gain",
            money(quote.five_year_gain),
            highlight=quote.five_year_gain >= 0,
            tone="profit" if quote.five_year_gain >= 0 else "loss",
        ),
        row("Outage Protection", f"{quote.outage_protection_pct:.0f}%"),
        row(
            "Uncovered Outage / Year",
            f"{quote.uncovered_outage_hours:,.1f} h",
            tone="loss" if quote.uncovered_outage_hours > 0 else None,
        ),
    ]
    if quote.ongoing_monthly_bill is not None:
        rows.insert(0, row("Ongoing BESCOM Bill", f"{money(quote.ongoing_monthly_bill)}/mo"))

    messages = []
    if risks:
        for risk in risks:
            tone = "risk-red" if ("Overload risk" in risk or "replacement review" in risk) else "risk-amber"
            messages.append(f'<div class="risk-note {tone}">{escape(risk)}</div>')
    for note in quote.notes:
        tone = "risk-amber" if quote.feasible else "risk-red"
        messages.append(f'<div class="risk-note {tone}">{escape(note)}</div>')

    solar_note = ""
    if quote.solar_kwp:
        generation = quote.solar_kwp * SOLAR_YIELD_KWH_PER_KWP_MONTH
        solar_note = (
            f'<div class="solar-note">{quote.solar_kwp} kWp PV'
            f' <span>·</span> ~{generation:,.0f} kWh/month</div>'
        )

    card_html = f"""
    <article class="{' '.join(classes)}" style="--enter-delay: {animation_delay:.2f}s">
      <div class="quote-heading">
        <h3>{escape(quote.name)}</h3>
        <div class="badge-row">{''.join(badges)}</div>
      </div>
      <div class="quote-hero">
        <div class="hero-block">
          <span class="hero-label">NET OUT-OF-POCKET</span>
          <strong class="hero-price">{escape(hero_price)}</strong>
        </div>
        <div class="hero-block payback-block">
          <span class="hero-label">PAYBACK PERIOD</span>
          <strong class="hero-payback">{escape(format_payback(quote))}</strong>
        </div>
      </div>
      <div class="quote-kv">{''.join(rows)}</div>
      {solar_note}
      {''.join(messages)}
      <details class="sku-details">
        <summary>Package SKUs</summary>
        <ul>{details}</ul>
      </details>
    </article>
    """
    st.markdown(card_html, unsafe_allow_html=True)


DARK_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
:root {
  color-scheme: dark;
  --obsidian: #060606;
  --sidebar: #090A0B;
  --surface: #0D0F10;
  --border: #1E2224;
  --emerald: #22C55E;
  --blue: #38BDF8;
  --amber: #F59E0B;
  --red: #EF4444;
  --white: #F8FAFC;
  --muted: #A1A1AA;
}
.stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse 80% 40% at 50% -10%, rgba(34, 197, 94, 0.08), transparent),
    var(--obsidian);
  background-attachment: fixed;
  color: var(--white);
  font-family: Inter, "Segoe UI", system-ui, sans-serif;
}
[data-testid="stHeader"] { background: rgba(6, 6, 6, 0.94); }
section[data-testid="stSidebar"] {
  background: var(--sidebar);
  border-right: 1px solid #1A1D1F;
}
section[data-testid="stSidebar"] > div { background: var(--sidebar); }
.block-container { max-width: 1560px; padding-top: 1.1rem; padding-bottom: 2rem; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
h1, h2, h3 {
  font-family: "Instrument Serif", Georgia, serif !important;
  font-weight: 400 !important;
}
p, label, li, summary { font-family: Inter, "Segoe UI", system-ui, sans-serif; }
h1 {
  color: var(--white);
  font-size: clamp(1.7rem, 2.7vw, 2.6rem) !important;
  letter-spacing: -0.015em;
  line-height: 1.08;
}
h2 { color: var(--white); font-size: 1.7rem !important; letter-spacing: -0.015em; }
h3 { color: var(--white); }
p, li { color: #CBD5E1; }
.stMarkdown em {
  color: #A7F3D0;
  font-family: "Instrument Serif", Georgia, serif;
}
[data-testid="stCaptionContainer"] { color: var(--muted); }
[data-testid="stMarkdownContainer"] a { color: var(--emerald); }
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stMultiSelect"] > div > div {
  background: #0D0F10;
  border-color: #1E2224;
  color: var(--white);
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background: var(--emerald);
}
[data-testid="stCheckbox"] label p { color: #CBD5E1; }
[data-testid="stAlert"] { border-radius: 10px; }
.snapshot-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin: 0.45rem 0 1rem;
}
.snapshot-tile:nth-child(1) { animation-delay: 0.05s; }
.snapshot-tile:nth-child(2) { animation-delay: 0.12s; }
.snapshot-tile:nth-child(3) { animation-delay: 0.19s; }
.snapshot-tile:nth-child(4) { animation-delay: 0.26s; }
.snapshot-tile {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  min-height: 84px;
  padding: 14px 16px;
  box-shadow: inset 0 0 18px rgba(34, 197, 94, 0.025);
  animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.snapshot-label, .hero-label {
  color: var(--muted);
  display: block;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
}
.snapshot-value, .hero-price, .hero-payback, .kv-value, .metric-pill {
  font-family: "JetBrains Mono", Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
.snapshot-value {
  color: var(--white);
  display: block;
  font-size: clamp(1rem, 1.45vw, 1.27rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  margin-top: 5px;
}
.engine-status {
  align-items: center;
  background: rgba(13, 15, 16, 0.82);
  border: 1px solid #1E2224;
  border-radius: 999px;
  color: #A1A1AA;
  display: inline-flex;
  font: 500 0.64rem "JetBrains Mono", Consolas, monospace;
  gap: 9px;
  letter-spacing: 0.07em;
  margin: 0.05rem 0 0.55rem;
  padding: 7px 11px;
}
.engine-dot, .pulse-dot {
  background: #22C55E;
  border-radius: 50%;
  box-shadow: 0 0 12px rgba(34, 197, 94, 0.72);
  display: inline-block;
  height: 7px;
  width: 7px;
  animation: pulseDot 1.8s ease-in-out infinite;
}
.section-eyebrow {
  color: #71717A;
  font: 500 0.72rem "JetBrains Mono", Consolas, monospace;
  letter-spacing: 0.14em;
  margin: 1.1rem 0 0.55rem;
  text-transform: uppercase;
}
.section-eyebrow em, .hero-deck em {
  color: #A7F3D0;
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.15em;
  font-weight: 400;
  letter-spacing: 0;
}
.hero-deck em { font-style: italic; }
.gruha-banner {
  background: rgba(245, 158, 11, 0.09);
  border: 1px solid rgba(245, 158, 11, 0.42);
  border-radius: 10px;
  color: #FDE68A;
  margin: 0.45rem 0 1rem;
  padding: 11px 14px;
}
.preset-context {
  background: rgba(13, 15, 16, 0.82);
  border-left: 2px solid #33443A;
  border-radius: 4px 9px 9px 4px;
  color: #CBD5E1;
  margin: 0.45rem 0 0.8rem;
  padding: 9px 12px;
}
.quote-card {
  background: #0D0F10;
  border: 1px solid #1E2224;
  border-radius: 14px;
  color: #F8FAFC;
  height: 100%;
  margin: 0.35rem 0 0.8rem;
  padding: 17px 17px 13px;
  position: relative;
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
  animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) var(--enter-delay, 0.05s) both;
}
.quote-card:hover {
  border-color: #3A4246;
  box-shadow: 0 10px 32px rgba(148, 163, 184, 0.08);
  transform: translateY(-4px);
}
.quote-card.recommended {
  background: linear-gradient(180deg, rgba(56, 189, 248, 0.13) 0%, #0A1016 58%);
  border: 1.5px solid rgba(56, 189, 248, 0.55);
  box-shadow: 0 0 32px rgba(56, 189, 248, 0.12);
  overflow: hidden;
}
.quote-card.recommended::after {
  animation: topShimmer 4.8s ease-in-out infinite;
  background: linear-gradient(90deg, transparent, rgba(125, 211, 252, 0.9), transparent);
  content: "";
  height: 2px;
  left: -55%;
  position: absolute;
  top: 0;
  width: 48%;
  pointer-events: none;
}
.quote-card.recommended:hover {
  border-color: rgba(56, 189, 248, 0.85);
  box-shadow: 0 0 38px rgba(56, 189, 248, 0.2);
}
.quote-card.inaction {
  border-color: rgba(239, 68, 68, 0.32);
  background: linear-gradient(180deg, rgba(239, 68, 68, 0.11) 0%, #0D0A0B 55%);
}
.quote-card.inaction:hover {
  border-color: rgba(239, 68, 68, 0.62);
  box-shadow: 0 0 30px rgba(239, 68, 68, 0.12);
}
.quote-heading {
  align-items: flex-start;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: space-between;
  min-height: 45px;
}
.quote-heading h3 {
  font-size: 1.2rem;
  font-weight: 400;
  line-height: 1.3;
  margin: 0;
  max-width: 70%;
}
.badge-row { display: flex; flex-wrap: wrap; gap: 5px; justify-content: flex-end; }
.quote-badge {
  border-radius: 999px;
  display: inline-block;
  font-size: 0.59rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  padding: 5px 8px;
  text-transform: uppercase;
  white-space: nowrap;
}
.recommended-badge, .retrofit-badge {
  background: rgba(56, 189, 248, 0.16);
  border: 1px solid rgba(56, 189, 248, 0.45);
  color: #38BDF8;
}
.recommended-badge::before {
  animation: pulseDot 1.8s ease-in-out infinite;
  background: #38BDF8;
  border-radius: 50%;
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.75);
  content: "";
  display: inline-block;
  height: 6px;
  margin-right: 5px;
  vertical-align: 1px;
  width: 6px;
}
.budget-badge {
  background: rgba(34, 197, 94, 0.14);
  border: 1px solid rgba(34, 197, 94, 0.45);
  color: #4ADE80;
}
.unavailable-badge {
  background: rgba(239, 68, 68, 0.12);
  border: 1px solid rgba(239, 68, 68, 0.4);
  color: #FCA5A5;
}
.quote-hero {
  align-items: flex-end;
  border-bottom: 1px solid #1E2224;
  display: flex;
  gap: 8px;
  justify-content: space-between;
  margin: 12px 0 8px;
  padding: 12px 0 13px;
}
.hero-price {
  color: #F8FAFC;
  display: block;
  font-size: clamp(1.35rem, 2vw, 1.85rem);
  font-weight: 800;
  letter-spacing: -0.045em;
  line-height: 1.2;
  margin-top: 5px;
}
.recommended .hero-price, .recommended .hero-payback { color: #7DD3FC; }
.hero-payback {
  color: #E2E8F0;
  display: block;
  font-size: 0.9rem;
  font-weight: 700;
  margin-top: 8px;
  text-align: right;
}
.payback-block { text-align: right; }
.quote-kv { display: grid; gap: 1px; }
.kv-row {
  align-items: baseline;
  border-bottom: 1px solid rgba(30, 34, 36, 0.7);
  display: flex;
  gap: 8px;
  justify-content: space-between;
  padding: 6px 0;
}
.kv-label { color: #94A3B8; font-size: 0.75rem; }
.kv-value { color: #E2E8F0; font-size: 0.77rem; font-weight: 650; text-align: right; }
.kv-value.highlight { color: #4ADE80; }
.profit-row {
  background: linear-gradient(90deg, rgba(34, 197, 94, 0.14) 0%, rgba(34, 197, 94, 0.04) 100%);
  border: 1px solid rgba(34, 197, 94, 0.35);
  border-radius: 7px;
  margin: 3px 0;
  padding: 7px 8px;
}
.metric-pill {
  border-radius: 999px;
  display: inline-block;
  font-size: 0.69rem;
  padding: 3px 7px;
}
.profit-pill {
  background: linear-gradient(90deg, rgba(34, 197, 94, 0.14) 0%, rgba(34, 197, 94, 0.04) 100%);
  border: 1px solid rgba(34, 197, 94, 0.35);
  color: #4ADE80;
}
.loss-pill {
  background: rgba(239, 68, 68, 0.12);
  border: 1px solid rgba(239, 68, 68, 0.25);
  color: #F87171;
}
.inaction .hero-price, .inaction .hero-payback { color: #FCA5A5; }
.solar-note { color: #4ADE80; font-size: 0.72rem; margin-top: 9px; }
.solar-note span { color: #64748B; padding: 0 3px; }
.risk-note {
  border-radius: 7px;
  font-size: 0.7rem;
  line-height: 1.4;
  margin-top: 8px;
  padding: 7px 9px;
}
.risk-red { background: rgba(239, 68, 68, 0.09); border-left: 2px solid #EF4444; color: #FCA5A5; }
.risk-amber { background: rgba(245, 158, 11, 0.08); border-left: 2px solid #F59E0B; color: #FCD34D; }
.sku-details {
  border-top: 1px solid #1E2224;
  color: #94A3B8;
  font-size: 0.7rem;
  margin-top: 10px;
  padding-top: 9px;
}
.sku-details summary { color: #CBD5E1; cursor: pointer; font-weight: 650; }
.sku-details ul { margin: 6px 0 0; padding-left: 17px; }
.sku-details li { color: #94A3B8; font-size: 0.69rem; padding: 2px 0; }
.sku-details li {
  font-family: "JetBrains Mono", Consolas, monospace;
}
.sku-details summary, .hero-label, .kv-label {
  font-family: Inter, "Segoe UI", system-ui, sans-serif;
}
.stCode { border: 1px solid #1E2224; border-radius: 10px; }
.stCode pre { background: #0D0F10; color: #E2E8F0; font-family: "JetBrains Mono", Consolas, monospace; }
@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseDot {
  0%, 100% { opacity: 0.72; transform: scale(0.86); }
  50% { opacity: 1; transform: scale(1.14); }
}
@keyframes topShimmer {
  0%, 22% { left: -55%; }
  58%, 100% { left: 110%; }
}
@media (max-width: 900px) {
  .snapshot-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .snapshot-grid { grid-template-columns: 1fr 1fr; gap: 7px; }
  .snapshot-tile { min-height: 74px; padding: 10px; }
  .quote-card { padding: 13px; }
  .quote-heading h3 { max-width: 100%; }
  .quote-hero { align-items: flex-start; flex-direction: column; }
  .payback-block { text-align: left; }
  .hero-payback { text-align: left; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    scroll-behavior: auto !important;
    transition-duration: 0.01ms !important;
  }
}
</style>
"""


def render_section_eyebrow(label: str) -> None:
    st.markdown(
        f'<div class="section-eyebrow">{escape(label)}</div>',
        unsafe_allow_html=True,
    )


def render_cash_flow_chart(quotes: list[Quote]) -> None:
    months = list(range(61))
    colors = {
        "Option 0": "#EF4444",
        "Option 1": "#94A3B8",
        "Option 2": "#38BDF8",
        "Option 3": "#F59E0B",
    }
    figure, axis = plt.subplots(figsize=(11, 4.3), facecolor="#0A0B0C")
    axis.set_facecolor("#0A0B0C")
    label_offsets = [8, 18, -10, -20]
    plotted_index = 0
    series: list[tuple[Quote, str, list[float]]] = []
    for quote in quotes:
        if not quote.feasible:
            continue
        option_label = quote.name.split("·")[0].strip()
        cash_flow = [
            quote.monthly_savings * month - quote.net_cost for month in months
        ]
        series.append((quote, option_label, cash_flow))

    for quote, option_label, cash_flow in series:
        if option_label == "Option 2":
            # The no-purchase baseline stays at zero; tint the proposal before payback.
            axis.fill_between(
                months,
                cash_flow,
                0,
                where=[value < 0 for value in cash_flow],
                color="#EF4444",
                alpha=0.06,
                interpolate=True,
                zorder=1,
            )
        if option_label == "Option 2" and quote.monthly_savings > 0:
            break_even_month = math.ceil(quote.net_cost / quote.monthly_savings)
            axis.fill_between(
                months,
                cash_flow,
                0,
                where=[
                    month >= break_even_month and value >= 0
                    for month, value in zip(months, cash_flow)
                ],
                color="#22C55E",
                alpha=0.12,
                interpolate=True,
                zorder=2,
            )

    for quote, option_label, cash_flow in series:
        color = colors.get(option_label, "#A1A1AA")
        linestyle = "--" if option_label == "Option 0" else "-"
        linewidth = 2.8 if option_label == "Option 2" else 2.1
        axis.plot(
            months,
            cash_flow,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=option_label,
        )
        axis.annotate(
            f"{option_label} · {money(cash_flow[-1])}",
            (60, cash_flow[-1]),
            xytext=(8, label_offsets[plotted_index % len(label_offsets)]),
            textcoords="offset points",
            color=color,
            fontsize=8,
            fontweight="bold",
            va="center",
            clip_on=False,
        )
        plotted_index += 1

    axis.axhline(0, color="#4B5563", linewidth=0.8, alpha=0.8)
    axis.set_xlim(0, 73)
    axis.set_xlabel("Months", color="#A1A1AA", labelpad=8, fontfamily="DejaVu Sans Mono")
    axis.set_ylabel(
        "Cumulative cash flow (₹)",
        color="#A1A1AA",
        labelpad=8,
        fontfamily="DejaVu Sans Mono",
    )
    axis.grid(color="#1B1F23", linestyle="--", linewidth=0.7, alpha=0.9)
    axis.tick_params(axis="both", colors="#A1A1AA", labelsize=8)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontfamily("DejaVu Sans Mono")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#1B1F23")
    axis.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"₹{value / 1000:,.0f}k")
    )
    legend = axis.legend(
        loc="upper left",
        frameon=True,
        ncol=4,
        fontsize=8,
        facecolor="#0D0F10",
        edgecolor="#1E2224",
    )
    if legend:
        for text in legend.get_texts():
            text.set_color("#CBD5E1")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def main() -> None:
    st.set_page_config(
        page_title="Suryavolt Showroom Advisor — Bengaluru",
        page_icon="⚡",
        layout="wide",
    )
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
    st.title("Suryavolt Showroom Advisor — Bengaluru")
    st.markdown(
        '<div class="engine-status"><span class="engine-dot"></span>'
        "<span>LIVE ENGINE · BESCOM FY26–27 + PM SURYA GHAR</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "A fast, <em>telemetry-informed</em> estimate for backup and rooftop solar packages. "
        "Final system design and subsidy eligibility require site verification.",
        help="Showroom estimate only; verify final site loads and scheme eligibility before sale.",
        unsafe_allow_html=True,
    )

    try:
        catalogue, devices, summary = load_source_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Unable to load showroom data: {error}")
        st.stop()
    area_names = sorted(devices["area"].dropna().astype(str).unique())
    area_median_outage = (
        summary.groupby("area", dropna=True)["outage_hours"].median().to_dict()
    )

    st.session_state.setdefault("preset_choice", CUSTOM_PRESET)
    st.session_state.setdefault("area", "Whitefield")
    st.session_state.setdefault("monthly_bill", 3000.0)
    st.session_state.setdefault("sanctioned_load_kw", 3.0)
    st.session_state.setdefault("upfront_budget", 150000.0)
    st.session_state.setdefault("roof_space_sq_ft", 300)
    st.session_state.setdefault(
        "must_run_appliances",
        ["Lights/Fans/Wi-Fi", "Fridge", "WFH Desktop/Laptop"],
    )
    st.session_state.setdefault("backup_target_hours", 4.0)
    st.session_state.setdefault("apply_gruha_jyothi", False)

    with st.sidebar:
        st.header("Customer profile")
        st.selectbox(
            "Preset household",
            PRESET_OPTIONS,
            key="preset_choice",
            on_change=preset_changed,
            args=(devices, summary),
            help="Presets load real location and annual usage/outage records from the fleet.",
        )
        area = st.selectbox(
            "Area",
            area_names,
            key="area",
            help="Custom profiles use the median annual outage duration for this fleet area.",
        )
        monthly_bill = st.number_input(
            "Monthly BESCOM Bill (₹)",
            min_value=0.0,
            max_value=500000.0,
            step=250.0,
            key="monthly_bill",
        )
        apply_gruha_jyothi = st.checkbox(
            "Apply Gruha Jyothi (≤200 units/mo free)",
            key="apply_gruha_jyothi",
        )
        sanctioned_load_kw = st.number_input(
            "Sanctioned Load (kW)",
            min_value=0.5,
            max_value=100.0,
            step=0.5,
            key="sanctioned_load_kw",
        )
        budget = st.number_input(
            "Upfront Budget (₹)",
            min_value=0.0,
            max_value=10000000.0,
            step=5000.0,
            key="upfront_budget",
        )
        roof_space_sq_ft = st.number_input(
            "Available Roof Space (sq ft)",
            min_value=0,
            max_value=100000,
            step=50,
            key="roof_space_sq_ft",
            help="Planning rule: 100 sq ft per kWp; kits are sold in 1 kWp increments.",
        )
        selected_appliances = st.multiselect(
            "Must-Run Appliances",
            options=list(APPLIANCE_WATTS),
            key="must_run_appliances",
            help="Peak watts are summed for inverter and battery sizing.",
        )
        backup_hours = st.slider(
            "Backup autonomy target (hours)",
            min_value=1.0,
            max_value=12.0,
            step=0.5,
            key="backup_target_hours",
            help="Design target per outage; fleet data gives annual outage hours, not event lengths.",
        )
        st.caption(
            "Preset area, system, and telemetry are sourced from the fleet. "
            "Bills are modeled from observed grid imports; budget, roof, and sanctioned-load "
            "defaults are editable planning estimates."
        )

    selected_device_id = PRESET_CONFIGS.get(
        st.session_state["preset_choice"], {}
    ).get("device_id")
    selected_device = (
        devices.loc[devices["device_id"].eq(selected_device_id)].iloc[0]
        if selected_device_id
        else None
    )
    selected_telemetry = (
        summary.loc[summary["device_id"].eq(selected_device_id)].iloc[0]
        if selected_device_id
        else None
    )
    if selected_telemetry is not None:
        annual_outage_hours = number(selected_telemetry["outage_hours"])
        outage_source = f"device {selected_device_id}"
    else:
        annual_outage_hours = number(area_median_outage.get(area))
        outage_source = f"{area} fleet median"
    risks = current_setup_risks(selected_device, selected_telemetry)

    peak_w = float(sum(APPLIANCE_WATTS[name] for name in selected_appliances))
    if selected_device_id == "SV-0025" and selected_telemetry is not None:
        peak_w = max(peak_w, number(selected_telemetry["max_load_w"]))
    sizing_peak_w = max(peak_w, 350.0)
    if not selected_appliances:
        st.warning("Select at least one must-run appliance; sizing currently uses a 350 W minimum.")

    existing_solar = (
        selected_device is not None
        and number(selected_device["pv_capacity_wp"]) > 0
    )
    monthly_kwh = infer_monthly_kwh(
        monthly_bill,
        sanctioned_load_kw,
        has_solar=existing_solar,
    )
    gruha_jyothi_eligible = apply_gruha_jyothi and monthly_kwh <= 200
    baseline_monthly_bill = 0.0 if gruha_jyothi_eligible else monthly_bill
    roof_kwp = int(roof_space_sq_ft // 100)

    snapshot_values = [
        ("Inferred Usage", f"{monthly_kwh:,.0f} kWh/mo"),
        ("Current BESCOM Bill", f"{money(baseline_monthly_bill)}/mo"),
        ("Peak Load", f"{peak_w:,.0f} W"),
        ("Annual Outage Exposure", f"{annual_outage_hours:,.1f} h/yr"),
    ]
    snapshot_html = "".join(
        '<div class="snapshot-tile">'
        f'<span class="snapshot-label">{escape(label)}</span>'
        f'<span class="snapshot-value">{escape(value)}</span>'
        "</div>"
        for label, value in snapshot_values
    )
    render_section_eyebrow("01 // CUSTOMER TELEMETRY")
    st.markdown(
        f'<div class="snapshot-grid">{snapshot_html}</div>',
        unsafe_allow_html=True,
    )
    if gruha_jyothi_eligible:
        st.markdown(
            '<div class="gruha-banner">Gruha Jyothi eligible (≤200 units/mo): '
            "grid bill is ₹0, so backup reliability—not bill savings—is the primary "
            "purchase driver.</div>",
            unsafe_allow_html=True,
        )
    elif apply_gruha_jyothi:
        st.caption("Gruha Jyothi baseline not applied: inferred usage is above 200 units/month.")

    if selected_telemetry is not None:
        system_context = (
            f"Current system: **{selected_device['model']}** "
            f"({number(selected_device['rated_w']):,.0f} W rated)."
        )
        installed_pv_kwp = number(selected_device["pv_capacity_wp"]) / 1000
        if installed_pv_kwp > 0:
            system_context += (
                f" Installed PV: **{installed_pv_kwp:.1f} kWp**, with "
                f"{number(selected_telemetry['total_pv_kwh']) / 12:,.0f} "
                f"observed PV kWh/month and {number(selected_telemetry['max_pv_w']):,.0f} W "
                "peak telemetry."
            )
        st.markdown(
            f'<div class="preset-context">Preset <strong>{escape(selected_device_id)}</strong> '
            f'· {number(selected_telemetry["max_load_w"]):,.0f} W recorded peak · '
            f'{number(selected_telemetry["outage_hours"]):,.1f} recorded outage h/year · '
            f'{escape(system_context)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Walk-in outage reference: {annual_outage_hours:,.1f} h/year ({outage_source}).")

    st.caption(
        f"Must-run peak {peak_w:,.0f} W · {backup_hours:.1f} h backup target · "
        f"{roof_kwp} kWp roof planning limit."
    )

    option_zero = Quote(
        name="Option 0 · Buy Nothing / Keep Current Setup",
        uncovered_outage_hours=annual_outage_hours,
        ongoing_monthly_bill=baseline_monthly_bill,
    )
    option_one = backup_quote(
        catalogue,
        baseline_monthly_bill,
        monthly_kwh,
        sanctioned_load_kw,
        sizing_peak_w,
        backup_hours,
        annual_outage_hours,
    )
    hybrid_options = hybrid_candidates(
        catalogue,
        baseline_monthly_bill,
        monthly_kwh,
        sanctioned_load_kw,
        sizing_peak_w,
        backup_hours,
        annual_outage_hours,
        roof_kwp,
    )
    if selected_device_id == "SV-0019" and selected_device is not None:
        option_two = retrofit_quote(
            catalogue,
            selected_device,
            baseline_monthly_bill,
            monthly_kwh,
            sanctioned_load_kw,
            sizing_peak_w,
            backup_hours,
            annual_outage_hours,
        )
    else:
        option_two = recommended_hybrid_quote(
            hybrid_options,
            monthly_kwh,
            roof_kwp,
            sizing_peak_w,
            annual_outage_hours,
        )
        if option_two.feasible:
            desired_kwp = max(
                1,
                math.ceil(monthly_kwh / SOLAR_YIELD_KWH_PER_KWP_MONTH),
            )
            if roof_kwp < 1:
                option_two.notes.append(
                    "Roof allowance is below 100 sq ft; no PV kit can be included."
                )
            elif option_two.solar_kwp < desired_kwp:
                option_two.notes.append(
                    f"Roof/inverter capacity allows {option_two.solar_kwp} kWp vs "
                    f"{desired_kwp} kWp estimated to offset current grid use."
                )

    option_three = best_fit_quote(
        catalogue,
        hybrid_options,
        baseline_monthly_bill,
        monthly_kwh,
        sanctioned_load_kw,
        sizing_peak_w,
        backup_hours,
        annual_outage_hours,
        budget,
    )
    option_three = replace(option_three, name="Option 3 · Budget-Constrained Best Fit")

    same_bundle_and_price = (
        option_two.feasible
        and option_three.feasible
        and option_two.items == option_three.items
        and math.isclose(option_two.gross_price, option_three.gross_price, abs_tol=0.01)
    )
    option_two_fits_budget = (
        option_two.feasible and option_two.net_cost <= budget
    )
    option_three_is_distinct_and_cheaper = (
        option_three.feasible
        and option_three.net_cost <= budget
        and not same_bundle_and_price
        and (
            not option_two.feasible
            or option_three.net_cost < option_two.net_cost
        )
    )
    show_option_three = (
        not option_two_fits_budget and option_three_is_distinct_and_cheaper
    )

    render_section_eyebrow("02 // SYSTEM PROPOSALS")
    st.subheader("Showroom Options")
    st.caption(
        "Net gain is five years of modeled bill savings minus net upfront cost; "
        "unpriced outage and comfort benefits are not monetized."
    )
    quotes = [option_zero, option_one, option_two]
    if show_option_three:
        quotes.append(option_three)
    columns = st.columns(len(quotes), gap="medium")
    for index, (column, quote) in enumerate(zip(columns, quotes)):
        with column:
            render_quote_card(
                quote,
                risks if quote is option_zero else None,
                recommended=quote is option_two,
                fits_budget=quote is option_two and option_two_fits_budget,
                animation_delay=0.05 + index * 0.07,
            )

    render_section_eyebrow("03 // 60-MONTH CASH FLOW")
    st.subheader("60-Month Cumulative Cash Flow")
    render_cash_flow_chart(quotes)

    recommended_package = option_three if show_option_three else option_two
    recommended_skus = (
        ", ".join(recommended_package.items)
        if recommended_package.feasible and recommended_package.items
        else "No feasible package available"
    )
    quote_text = "\n".join(
        [
            "Suryavolt Showroom Advisor — Bengaluru",
            f"Customer Area: {area}",
            f"Recommended Package SKUs: {recommended_skus}",
            f"Gross Price: {money(recommended_package.gross_price)}",
            f"PM Surya Ghar Subsidy: {money(recommended_package.subsidy)}",
            f"Net Out-of-Pocket Cost: {money(recommended_package.net_cost)}",
            f"Estimated Monthly Savings: {money(recommended_package.monthly_savings)}/mo",
            f"Payback Period: {format_payback(recommended_package)}",
            f"Outage Protection: {recommended_package.outage_protection_pct:.0f}%",
        ]
    )
    render_section_eyebrow("04 // SHOWROOM QUOTE")
    st.subheader("Ready-to-Send Customer Quote")
    st.code(quote_text, language="text")

    with st.expander("Assumptions & Sources"):
        st.markdown(
            f"""
            **Tariff model (FY 2026–27 LT-1 Domestic inputs):**
            energy ₹{ENERGY_RATE:.2f}/kWh, P&G surcharge ₹{PG_SURCHARGE_RATE:.2f}/kWh,
            fixed charge ₹{FIXED_CHARGE_PER_KW:.0f}/kW/month, solar fixed rebate
            ₹{SOLAR_FIXED_REBATE_PER_KW:.0f}/kW/month, and 9% electricity tax on
            energy plus fixed charge. The calculation uses the tariff inputs supplied
            for this project; confirm the applicable tariff category and order before quoting.

            **Subsidy:** modeled as ₹30,000/kW for the first 2 kW and ₹18,000 for the
            next kW, capped at ₹78,000 for eligible residential rooftop solar. Actual
            central financial assistance depends on current MNRE rules, vendor,
            commissioning, and portal approval.

            **Sizing and savings:** rooftop kits are modeled in 1 kWp increments,
            100 sq ft/kWp, and {SOLAR_YIELD_KWH_PER_KWP_MONTH:.0f} kWh/kWp/month.
            Annual outage hours come from the selected device's cleaned fleet summary,
            or the area median for a walk-in profile. The fleet contains cumulative
            outage hours, not individual outage lengths; outage protection is therefore
            an autonomy estimate against the selected backup-hours target, not a guarantee.
            Preset bills are estimated from annual grid imports; sanctioned-load defaults
            are rounded up from the existing inverter rating, while budget and roof-space
            defaults are editable planning values rather than measured customer facts.
            When selected, the Gruha Jyothi toggle sets the bill baseline to ₹0 only when
            inferred monthly usage is at or below 200 units; modeled bill savings are then
            zero and the comparison emphasizes backup reliability.
            Battery autonomy assumes {INVERTER_EFFICIENCY:.0%} conversion efficiency.
            Energy savings assume solar generation offsets grid purchases; export credits,
            degradation, financing, replacement costs, and the value of avoided blackouts
            are excluded. Subsidy is treated as reducing upfront out-of-pocket cost.

            **Sources**
            - [Karnataka Electricity Regulatory Commission (KERC)](https://kerc.karnataka.gov.in/) — tariff orders and regulatory notices.
            - [MNRE: PM Surya Ghar Muft Bijli Yojana](https://mnre.gov.in/en/pm-surya-ghar-muft-bijli-yojana/) and [National Portal](https://pmsuryaghar.gov.in/).
            - Local inputs: `D:\\silent_fleet_data\\silent_fleet_data\\catalogue.csv`,
              `devices.csv`, and `outputs\\fleet_summary.csv` (cleaned Suryavolt fleet telemetry).
            """
        )


if __name__ == "__main__":
    main()
