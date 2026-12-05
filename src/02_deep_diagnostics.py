"""Run focused fleet diagnostics against the cleaned telemetry and raw legacy files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(r"D:\silent_fleet_data\silent_fleet_data")
TELEMETRY_DIR = RAW_DATA_DIR / "telemetry"
OUTPUT_DIR = PROJECT_DIR / "outputs"
PARQUET_PATH = OUTPUT_DIR / "clean_fleet.parquet"
DEVICES_PATH = RAW_DATA_DIR / "devices.csv"

TELEMETRY_COLUMNS = [
    "device_id",
    "timestamp",
    "grid_voltage_v",
    "grid_power_w",
    "pv_power_w",
    "load_power_w",
    "battery_voltage_v",
    "battery_status",
    "battery_soc_pct",
    "battery_soh_pct",
    "battery_temp_c",
    "cell_imbalance_mv",
    "cycle_count",
]
SOH_JUMP_THRESHOLD_PCT = 2.0
OUTAGE_GAP = pd.Timedelta(minutes=15)
SAMPLE_MINUTES = 5.0
DAYTIME_START_HOUR = 8
DAYTIME_END_HOUR = 17
MIN_PRIORITY_CONTRADICTION_ROWS = 12
MIN_PRIORITY_CONTRADICTION_RATE = 0.005
LEGACY_FAULT_DEVICES = ("SV-0016", "SV-0023", "SV-0032")


def require_files() -> None:
    required = (PARQUET_PATH, DEVICES_PATH, TELEMETRY_DIR)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required diagnostic input(s) missing: {', '.join(missing)}")


def load_devices() -> pd.DataFrame:
    devices = pd.read_csv(DEVICES_PATH)
    required_columns = {
        "device_id",
        "area",
        "area_type",
        "system_type",
        "system_voltage_v",
        "rated_w",
        "output_priority",
        "charger_priority",
    }
    missing_columns = required_columns.difference(devices.columns)
    if missing_columns:
        raise ValueError(f"devices.csv is missing columns: {sorted(missing_columns)}")
    if devices["device_id"].duplicated().any():
        raise ValueError("devices.csv contains duplicate device_id values")
    devices["device_id"] = devices["device_id"].astype("string")
    return devices


def nullable_float(value: Any) -> float:
    return float(value) if pd.notna(value) else float("nan")


def profile_outage_events(
    frame: pd.DataFrame,
    device_id: str,
    area: str,
    area_type: str,
) -> list[dict[str, Any]]:
    """Find contiguous low-voltage runs; each sample represents five minutes."""
    voltage = frame["grid_voltage_v"]
    is_outage = voltage.lt(150).fillna(False)
    time_gap = frame["timestamp"].diff()
    starts_event = is_outage & (
        ~is_outage.shift(1, fill_value=False) | time_gap.gt(OUTAGE_GAP)
    )
    event_group = starts_event.cumsum()
    outage_rows = frame.loc[
        is_outage,
        ["timestamp"],
    ].assign(event_group=event_group.loc[is_outage].to_numpy())
    events: list[dict[str, Any]] = []
    for _, rows in outage_rows.groupby("event_group", sort=False):
        start = rows["timestamp"].iloc[0]
        end = rows["timestamp"].iloc[-1]
        duration_min = (end - start).total_seconds() / 60 + SAMPLE_MINUTES
        events.append(
            {
                "device_id": device_id,
                "area": area,
                "area_type": area_type,
                "start_timestamp": start,
                "end_timestamp": end,
                "duration_min": duration_min,
            }
        )
    return events


def device_outage_summary(
    device_id: str,
    area: str,
    area_type: str,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    durations = [event["duration_min"] for event in events]
    return {
        "device_id": device_id,
        "area": area,
        "area_type": area_type,
        "outage_event_count": len(durations),
        "avg_outage_min": sum(durations) / len(durations) if durations else 0.0,
        "median_outage_min": (
            float(pd.Series(durations).median()) if durations else 0.0
        ),
        "max_outage_min": max(durations) if durations else 0.0,
        "total_outage_hours": sum(durations) / 60,
    }


def area_outage_summary(
    devices: pd.DataFrame,
    outage_events: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    events_by_area = {
        key: group
        for key, group in outage_events.groupby(["area", "area_type"], dropna=False)
    }
    for (area, area_type), area_devices in devices.groupby(
        ["area", "area_type"], dropna=False
    ):
        area_events = events_by_area.get((area, area_type))
        durations = (
            area_events["duration_min"].astype(float)
            if area_events is not None
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "area": area,
                "area_type": area_type,
                "device_count": len(area_devices),
                "outage_event_count": len(durations),
                "avg_outage_min": float(durations.mean()) if not durations.empty else 0.0,
                "median_outage_min": (
                    float(durations.median()) if not durations.empty else 0.0
                ),
                "max_outage_min": float(durations.max()) if not durations.empty else 0.0,
                "total_outage_hours": float(durations.sum() / 60),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "total_outage_hours", ascending=False, kind="stable"
    )


def lead_acid_summary(frame: pd.DataFrame, metadata: pd.Series) -> dict[str, Any]:
    soc = frame["battery_soc_pct"].dropna()
    temperatures = frame["battery_temp_c"].dropna()
    rated_w = pd.to_numeric(metadata["rated_w"], errors="coerce")
    load = frame["load_power_w"].dropna()
    max_load_w = nullable_float(load.max()) if not load.empty else float("nan")
    max_load_ratio = (
        max_load_w / float(rated_w)
        if pd.notna(rated_w) and float(rated_w) > 0 and pd.notna(max_load_w)
        else float("nan")
    )

    discharging = frame.loc[
        frame["battery_status"].eq("discharging"),
        "battery_voltage_v",
    ].dropna()
    system_voltage = pd.to_numeric(metadata["system_voltage_v"], errors="coerce")
    voltage_per_12v_block = (
        float(discharging.min()) / (float(system_voltage) / 12)
        if not discharging.empty and pd.notna(system_voltage) and system_voltage > 0
        else float("nan")
    )
    overload_rows = (
        int(frame["load_power_w"].gt(float(rated_w)).sum())
        if pd.notna(rated_w) and float(rated_w) > 0
        else 0
    )
    return {
        "device_id": metadata["device_id"],
        "area": metadata["area"],
        "min_soc_pct": nullable_float(soc.min()) if not soc.empty else float("nan"),
        "p05_soc_pct": (
            nullable_float(soc.quantile(0.05)) if not soc.empty else float("nan")
        ),
        "max_dod_pct": (
            100 - float(soc.min()) if not soc.empty else float("nan")
        ),
        "min_batt_v_discharging": voltage_per_12v_block,
        "max_temp_c": (
            nullable_float(temperatures.max()) if not temperatures.empty else float("nan")
        ),
        "hours_above_38c": (
            int(frame["battery_temp_c"].gt(38).sum()) * SAMPLE_MINUTES / 60
        ),
        "overload_rows": overload_rows,
        "max_load_w": max_load_w,
        "max_load_ratio": max_load_ratio,
    }


def collect_soh_jumps(
    frame: pd.DataFrame,
    device_id: str,
) -> tuple[float, float, list[dict[str, Any]]]:
    soh_rows = frame.loc[
        frame["battery_soh_pct"].notna(),
        [
            "timestamp",
            "battery_soh_pct",
            "cycle_count",
            "cell_imbalance_mv",
        ],
    ]
    if soh_rows.empty:
        return float("nan"), float("nan"), []

    soh_rows = soh_rows.sort_values("timestamp", kind="stable").reset_index(drop=True)
    soh_min = float(soh_rows["battery_soh_pct"].min())
    soh_latest = float(soh_rows["battery_soh_pct"].iloc[-1])
    delta = soh_rows["battery_soh_pct"].diff()
    jumps: list[dict[str, Any]] = []
    for after_index in delta.index[delta.gt(SOH_JUMP_THRESHOLD_PCT)]:
        before = soh_rows.iloc[after_index - 1]
        after = soh_rows.iloc[after_index]
        jumps.append(
            {
                "device_id": device_id,
                "jump_date": pd.Timestamp(after["timestamp"]).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "soh_before": float(before["battery_soh_pct"]),
                "soh_after": float(after["battery_soh_pct"]),
                "cycle_count_before": nullable_float(before["cycle_count"]),
                "cycle_count_after": nullable_float(after["cycle_count"]),
                "imbalance_before_mv": nullable_float(before["cell_imbalance_mv"]),
                "imbalance_after_mv": nullable_float(after["cell_imbalance_mv"]),
                "soh_delta_pct": float(delta.loc[after_index]),
            }
        )
    return soh_min, soh_latest, jumps


def priority_check_counts(
    frame: pd.DataFrame,
    metadata: pd.Series,
) -> dict[str, Any]:
    timestamp = frame["timestamp"]
    daytime = timestamp.dt.hour.between(DAYTIME_START_HOUR, DAYTIME_END_HOUR)
    grid_available = frame["grid_voltage_v"].ge(150)
    eligible = (
        daytime
        & grid_available
        & frame["pv_power_w"].notna()
        & frame["load_power_w"].notna()
        & frame["grid_power_w"].notna()
    )
    pv = frame["pv_power_w"]
    load = frame["load_power_w"]
    grid = frame["grid_power_w"]

    output_priority = str(metadata["output_priority"]).strip().lower()
    charger_priority = str(metadata["charger_priority"]).strip().lower()
    if output_priority == "solar_first":
        output_contradiction = (
            eligible & grid.gt(50) & pv.gt(load + 50)
        )
    elif output_priority == "utility_first":
        output_contradiction = (
            eligible
            & pv.gt(50)
            & load.gt(50)
            & grid.le(50)
            & ~frame["battery_status"].eq("discharging")
        )
    else:
        output_contradiction = pd.Series(False, index=frame.index)

    if charger_priority == "solar_only":
        charger_contradiction = (
            eligible
            & frame["battery_status"].eq("charging")
            & pv.le(50)
            & grid.gt(50)
        )
    else:
        charger_contradiction = pd.Series(False, index=frame.index)

    return {
        "eligible_daytime_rows": int(eligible.sum()),
        "output_priority_contradiction_rows": int(output_contradiction.sum()),
        "charger_priority_contradiction_rows": int(charger_contradiction.sum()),
    }


def qualifies_as_priority_contradiction(row_count: int, eligible_count: int) -> bool:
    return (
        row_count >= MIN_PRIORITY_CONTRADICTION_ROWS
        and eligible_count > 0
        and row_count / eligible_count >= MIN_PRIORITY_CONTRADICTION_RATE
    )


def build_metadata_anomalies(
    home_ups_pv: list[dict[str, Any]],
    solar_metrics: dict[str, dict[str, Any]],
    devices: pd.DataFrame,
) -> pd.DataFrame:
    anomalies = [
        {
            "device_id": item["device_id"],
            "system_type": "home_ups",
            "anomaly_type": "pv_output_on_home_ups",
            "evidence_rows": item["pv_rows_over_50"],
            "eligible_daytime_rows": "",
            "max_pv_w": item["max_pv_w"],
            "details": f"PV telemetry exceeded 50 W; first seen {item['first_timestamp']}",
        }
        for item in home_ups_pv
    ]

    for _, metadata in devices.loc[devices["system_type"].eq("solar_hybrid")].iterrows():
        device_id = str(metadata["device_id"])
        metrics = solar_metrics[device_id]
        eligible = metrics["eligible_daytime_rows"]
        output_rows = metrics["output_priority_contradiction_rows"]
        charger_rows = metrics["charger_priority_contradiction_rows"]
        output_priority = metadata["output_priority"]
        charger_priority = metadata["charger_priority"]

        if pd.isna(output_priority) or pd.isna(charger_priority):
            anomalies.append(
                {
                    "device_id": device_id,
                    "system_type": "solar_hybrid",
                    "anomaly_type": "missing_priority_metadata",
                    "evidence_rows": 0,
                    "eligible_daytime_rows": eligible,
                    "max_pv_w": "",
                    "details": "output_priority or charger_priority is blank in devices.csv",
                }
            )
        if qualifies_as_priority_contradiction(output_rows, eligible):
            anomalies.append(
                {
                    "device_id": device_id,
                    "system_type": "solar_hybrid",
                    "anomaly_type": "output_priority_contradicts_daytime",
                    "evidence_rows": output_rows,
                    "eligible_daytime_rows": eligible,
                    "max_pv_w": "",
                    "details": (
                        f"Configured output_priority={output_priority}; repeated "
                        "daytime telemetry showed the opposite source behavior"
                    ),
                }
            )
        if qualifies_as_priority_contradiction(charger_rows, eligible):
            anomalies.append(
                {
                    "device_id": device_id,
                    "system_type": "solar_hybrid",
                    "anomaly_type": "charger_priority_contradicts_daytime",
                    "evidence_rows": charger_rows,
                    "eligible_daytime_rows": eligible,
                    "max_pv_w": "",
                    "details": (
                        f"Configured charger_priority={charger_priority}; battery "
                        "charging coincided with grid import and PV at or below 50 W"
                    ),
                }
            )
    return pd.DataFrame(
        anomalies,
        columns=[
            "device_id",
            "system_type",
            "anomaly_type",
            "evidence_rows",
            "eligible_daytime_rows",
            "max_pv_w",
            "details",
        ],
    ).sort_values(["system_type", "device_id", "anomaly_type"], kind="stable")


def raw_legacy_fault_diagnostics() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    measures = ("vac_in", "p_out", "tbat_c", "soc", "dv_cell")
    for device_id in LEGACY_FAULT_DEVICES:
        path = TELEMETRY_DIR / f"{device_id}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required raw legacy telemetry is missing: {path}")
        raw = pd.read_csv(path, dtype={"err": "string"})
        required = {"err", "vac_in", "p_out", "tbat", "soc", "dv_cell"}
        missing = required.difference(raw.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        raw_err = raw["err"].astype("string")
        numeric_err = pd.to_numeric(raw_err.str.strip(), errors="coerce")
        known = numeric_err.between(0, 6) & numeric_err.mod(1).eq(0)
        unknown = raw_err.notna() & ~known.fillna(False)
        unknown_rows = raw.loc[unknown].copy()
        unknown_rows["raw_err"] = raw_err.loc[unknown]
        unknown_rows["vac_in"] = pd.to_numeric(
            unknown_rows["vac_in"], errors="coerce"
        )
        unknown_rows["p_out"] = pd.to_numeric(
            unknown_rows["p_out"], errors="coerce"
        )
        unknown_rows["tbat_c"] = (
            pd.to_numeric(unknown_rows["tbat"], errors="coerce") - 32
        ) * 5 / 9
        unknown_rows["soc"] = pd.to_numeric(unknown_rows["soc"], errors="coerce")
        unknown_rows["dv_cell"] = pd.to_numeric(
            unknown_rows["dv_cell"], errors="coerce"
        )
        for raw_err_value, group in unknown_rows.groupby(
            "raw_err", dropna=False, sort=True
        ):
            result: dict[str, Any] = {
                "device_id": device_id,
                "raw_err": raw_err_value,
                "row_count": len(group),
            }
            for measure in measures:
                values = group[measure].dropna()
                result[f"{measure}_mean"] = (
                    float(values.mean()) if not values.empty else float("nan")
                )
                result[f"{measure}_min"] = (
                    float(values.min()) if not values.empty else float("nan")
                )
                result[f"{measure}_max"] = (
                    float(values.max()) if not values.empty else float("nan")
                )
            rows.append(result)
    return pd.DataFrame(rows)


def print_table(title: str, frame: pd.DataFrame, columns: list[str] | None = None) -> None:
    print(f"\n{title}")
    if frame.empty:
        print("(none)")
        return
    display = frame[columns] if columns is not None else frame
    print(display.to_string(index=False, max_rows=None))


def main() -> None:
    require_files()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    devices = load_devices()
    if len(devices) != 54:
        raise ValueError(f"Expected 54 device metadata rows; found {len(devices)}")
    if int(devices["system_type"].eq("home_ups").sum()) != 25:
        raise ValueError("Expected 25 home_ups devices in devices.csv")

    metadata_by_id = devices.set_index("device_id", drop=False)
    parquet = pq.ParquetFile(PARQUET_PATH)
    missing_columns = set(TELEMETRY_COLUMNS).difference(parquet.schema.names)
    if missing_columns:
        raise ValueError(f"clean_fleet.parquet is missing columns: {sorted(missing_columns)}")

    device_outages: list[dict[str, Any]] = []
    outage_events: list[dict[str, Any]] = []
    lead_acid_rows: list[dict[str, Any]] = []
    soh_jumps: list[dict[str, Any]] = []
    soh_range: dict[str, tuple[float, float]] = {}
    home_ups_pv: list[dict[str, Any]] = []
    solar_metrics: dict[str, dict[str, Any]] = {}
    seen_devices: set[str] = set()

    for row_group_index in range(parquet.num_row_groups):
        frame = parquet.read_row_group(
            row_group_index,
            columns=TELEMETRY_COLUMNS,
        ).to_pandas()
        row_group_devices = frame["device_id"].dropna().astype(str).unique()
        if len(row_group_devices) != 1:
            raise ValueError(
                f"Expected one device per Parquet row group; row group "
                f"{row_group_index} contains {len(row_group_devices)}"
            )
        device_id = row_group_devices[0]
        if device_id not in metadata_by_id.index:
            raise ValueError(f"Parquet contains unknown device_id {device_id}")
        if device_id in seen_devices:
            raise ValueError(f"Parquet has multiple row groups for {device_id}")
        seen_devices.add(device_id)
        metadata = metadata_by_id.loc[device_id]
        frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)

        minimum_soh, latest_soh, device_jumps = collect_soh_jumps(frame, device_id)
        soh_range[device_id] = (minimum_soh, latest_soh)
        soh_jumps.extend(device_jumps)

        events = profile_outage_events(
            frame,
            device_id,
            str(metadata["area"]),
            str(metadata["area_type"]),
        )
        outage_events.extend(events)
        device_outages.append(
            device_outage_summary(
                device_id,
                str(metadata["area"]),
                str(metadata["area_type"]),
                events,
            )
        )

        if metadata["system_type"] == "home_ups":
            lead_acid_rows.append(lead_acid_summary(frame, metadata))
            pv_mask = frame["pv_power_w"].gt(50)
            if pv_mask.any():
                home_ups_pv.append(
                    {
                        "device_id": device_id,
                        "pv_rows_over_50": int(pv_mask.sum()),
                        "max_pv_w": float(frame.loc[pv_mask, "pv_power_w"].max()),
                        "first_timestamp": frame.loc[pv_mask, "timestamp"].min(),
                    }
                )
        if metadata["system_type"] == "solar_hybrid":
            solar_metrics[device_id] = priority_check_counts(frame, metadata)

    if seen_devices != set(metadata_by_id.index.astype(str)):
        absent = sorted(set(metadata_by_id.index.astype(str)) - seen_devices)
        raise ValueError(f"clean_fleet.parquet is missing device row groups: {absent}")

    soh_jump_frame = pd.DataFrame(soh_jumps)
    if not soh_jump_frame.empty:
        eligible_soh_devices = {
            device_id
            for device_id, (minimum, latest) in soh_range.items()
            if pd.notna(minimum) and pd.notna(latest) and latest > minimum
        }
        soh_jump_frame = soh_jump_frame.loc[
            soh_jump_frame["device_id"].isin(eligible_soh_devices)
        ].sort_values(["device_id", "jump_date"], kind="stable")

    outage_event_frame = pd.DataFrame(
        outage_events,
        columns=[
            "device_id",
            "area",
            "area_type",
            "start_timestamp",
            "end_timestamp",
            "duration_min",
        ],
    )
    device_outage_frame = pd.DataFrame(device_outages).sort_values(
        "device_id", kind="stable"
    )
    area_outage_frame = area_outage_summary(devices, outage_event_frame)
    lead_acid_frame = pd.DataFrame(lead_acid_rows).sort_values(
        ["overload_rows", "max_temp_c"],
        ascending=[False, False],
        na_position="last",
        kind="stable",
    )
    metadata_anomalies = build_metadata_anomalies(
        home_ups_pv,
        solar_metrics,
        devices,
    )
    legacy_faults = raw_legacy_fault_diagnostics()

    outputs = {
        "soh_jumps.csv": soh_jump_frame,
        "metadata_anomalies.csv": metadata_anomalies,
        "unknown_legacy_faults.csv": legacy_faults,
        "device_outage_profile.csv": device_outage_frame,
        "outage_events.csv": outage_event_frame,
        "area_outage_profile.csv": area_outage_frame,
        "lead_acid_health.csv": lead_acid_frame,
    }
    for filename, result in outputs.items():
        result.to_csv(OUTPUT_DIR / filename, index=False)

    print("DEEP DIAGNOSTICS")
    print(
        f"Scanned {len(seen_devices)} devices and "
        f"{parquet.metadata.num_rows:,} cleaned telemetry rows."
    )
    print(
        "SOH jump rule: adjacent valid SOH readings increase by more than "
        f"{SOH_JUMP_THRESHOLD_PCT:.0f} percentage points; only devices with "
        "latest_soh > min_soh are included."
    )
    print_table(
        "1. Battery SOH jumps",
        soh_jump_frame,
        [
            "device_id",
            "jump_date",
            "soh_before",
            "soh_after",
            "cycle_count_before",
            "cycle_count_after",
            "imbalance_before_mv",
            "imbalance_after_mv",
        ],
    )
    print(
        "\nPriority heuristic: daytime 08:00-17:59 with grid voltage >=150 V; "
        "requires at least 12 contradictory samples and 0.5% of eligible samples."
    )
    print(
        f"Checked {int(devices['system_type'].eq('home_ups').sum())} home_ups units "
        f"for PV above 50 W; flagged {len(home_ups_pv)}."
    )
    print(
        f"Checked {int(devices['system_type'].eq('solar_hybrid').sum())} solar_hybrid "
        "units for priority metadata and daytime contradictions."
    )
    print_table("1. Metadata anomalies", metadata_anomalies)

    print(
        "\n2. Unknown raw 1.x faults (tbat converted from F to C; "
        "statistics grouped by device and exact raw err value)"
    )
    print_table("Unknown fault conditions", legacy_faults)

    print(
        "\n3. Outages: contiguous low-voltage samples (<150 V), split at "
        "non-low rows or gaps >15 minutes; each event includes one final "
        "five-minute sample interval."
    )
    print(
        "Duration precision is limited by the five-minute telemetry cadence; "
        "the data cannot establish an exact nine-minute outage."
    )
    print_table(
        "Area outage profile (all areas)",
        area_outage_frame,
        [
            "area",
            "area_type",
            "device_count",
            "outage_event_count",
            "avg_outage_min",
            "median_outage_min",
            "max_outage_min",
            "total_outage_hours",
        ],
    )
    print_table(
        "4. Top 8 lead-acid units by overload rows, then maximum temperature",
        lead_acid_frame.head(8),
        [
            "device_id",
            "area",
            "min_soc_pct",
            "p05_soc_pct",
            "max_dod_pct",
            "min_batt_v_discharging",
            "max_temp_c",
            "hours_above_38c",
            "overload_rows",
            "max_load_ratio",
        ],
    )
    print("\nSaved diagnostic CSVs:")
    for filename in outputs:
        print(f"  {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()
