"""Generate dark editorial charts for the fleet pitch deck."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
FLEET_SUMMARY_PATH = OUTPUT_DIR / "fleet_summary.csv"
LEAD_ACID_PATH = OUTPUT_DIR / "lead_acid_health.csv"
AREA_PROFILE_PATH = OUTPUT_DIR / "area_outage_profile.csv"

COLORS = {
    "background": "#060606",
    "panel": "#0D0F10",
    "border": "#1E2224",
    "red": "#EF4444",
    "blue": "#38BDF8",
    "green": "#22C55E",
    "white": "#F8FAFC",
    "muted": "#A1A1AA",
    "amber": "#F59E0B",
}


def read_report(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required report not found: {path}")
    frame = pd.read_csv(path)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def finite_number(row: pd.Series, column: str, default: float = 0.0) -> float:
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else default


def make_call_priority_chart() -> Path:
    fleet = read_report(
        FLEET_SUMMARY_PATH,
        {
            "device_id",
            "area",
            "model",
            "fault_E01",
            "fault_E04",
            "min_soh",
            "latest_soh",
            "max_load_w",
            "rated_w",
            "pv_capacity_wp",
            "max_pv_w",
            "total_pv_kwh",
            "total_grid_import_kwh",
        },
    )
    lead = read_report(
        LEAD_ACID_PATH,
        {"device_id", "overload_rows", "max_load_ratio"},
    )
    if lead["device_id"].duplicated().any():
        raise ValueError("Lead-acid health report contains duplicate device_id values")
    if fleet["device_id"].duplicated().any():
        raise ValueError("Fleet summary contains duplicate device_id values")
    lead = lead.set_index("device_id")
    fleet = fleet.set_index("device_id")

    required_devices = {
        "SV-0004",
        "SV-0035",
        "SV-0054",
        "SV-0025",
        "SV-0019",
    }
    missing_devices = required_devices.difference(fleet.index)
    if missing_devices:
        raise ValueError(
            f"Fleet summary is missing call-priority devices: {sorted(missing_devices)}"
        )
    if "SV-0025" not in lead.index:
        raise ValueError("Lead-acid health report is missing SV-0025")

    groups: list[tuple[str, str, list[tuple[str, ...]]]] = []
    battery_rows = []
    for device_id in ("SV-0004", "SV-0035", "SV-0054"):
        row = fleet.loc[device_id]
        before_soh = finite_number(row, "min_soh")
        latest_soh = finite_number(row, "latest_soh")
        details = (
            f"E04 fault rows {finite_number(row, 'fault_E04'):,.0f}"
            f"  |  min SOH {before_soh:.1f}%  ->  latest {latest_soh:.1f}%"
        )
        battery_rows.append(
            (
                device_id,
                f"{row['area']}  |  {row['model']}",
                details,
            )
        )
    groups.append(
        ("CRITICAL BATTERY HEALTH / E04", COLORS["red"], battery_rows)
    )

    overload = fleet.loc["SV-0025"]
    lead_overload = lead.loc["SV-0025"]
    groups.append(
        (
            "CHRONIC OVERLOAD / E01",
            COLORS["amber"],
            [
                (
                    "SV-0025",
                    f"{overload['area']}  |  {overload['model']}",
                    (
                        f"{finite_number(overload, 'fault_E01'):,.0f} E01 fault rows"
                        f"  |  peak {finite_number(overload, 'max_load_w'):,.0f} W"
                        f" vs {finite_number(overload, 'rated_w'):,.0f} W rated"
                    ),
                    f"{finite_number(lead_overload, 'overload_rows'):,.0f} overload samples"
                    f"  |  {finite_number(lead_overload, 'max_load_ratio'):.2f}x rated",
                )
            ],
        )
    )

    solar = fleet.loc["SV-0019"]
    groups.append(
        (
            "CLIPPED SOLAR / STORAGE RETROFIT",
            COLORS["blue"],
            [
                (
                    "SV-0019",
                    f"{solar['area']}  |  {solar['model']}",
                    (
                        f"{finite_number(solar, 'pv_capacity_wp') / 1000:.1f} kWp installed"
                        f"  |  max PV telemetry {finite_number(solar, 'max_pv_w'):,.0f} W"
                    ),
                    (
                        f"Recorded PV {finite_number(solar, 'total_pv_kwh'):,.0f} kWh"
                        f"  |  grid import {finite_number(solar, 'total_grid_import_kwh'):,.0f} kWh"
                    ),
                )
            ],
        )
    )

    figure, axis = plt.subplots(figsize=(13, 8), facecolor=COLORS["background"])
    axis.set_facecolor(COLORS["background"])
    axis.set_xlim(0, 1000)
    axis.set_ylim(0, 650)
    axis.axis("off")

    axis.text(
        45,
        626,
        "CALL THIS WEEK",
        color=COLORS["white"],
        fontsize=23,
        fontweight="bold",
        family="DejaVu Sans",
        va="top",
    )
    axis.text(
        47,
        590,
        "Five priority accounts  /  evidence-led outreach from fleet telemetry",
        color=COLORS["muted"],
        fontsize=11,
        family="DejaVu Sans",
        va="top",
    )

    cursor_y = 548
    priority = 1
    for heading, accent, rows in groups:
        axis.add_patch(
            Rectangle(
                (45, cursor_y - 4),
                4,
                18,
                facecolor=accent,
                edgecolor="none",
            )
        )
        axis.text(
            62,
            cursor_y + 5,
            heading,
            color=accent,
            fontsize=10,
            fontweight="bold",
            family="DejaVu Sans Mono",
            va="center",
        )
        cursor_y -= 32

        for item in rows:
            device_id, context, primary = item[:3]
            secondary = item[3] if len(item) > 3 else ""
            card_y = cursor_y - 23
            axis.add_patch(
                FancyBboxPatch(
                    (45, card_y),
                    910,
                    48,
                    boxstyle="round,pad=0.012,rounding_size=7",
                    facecolor=COLORS["panel"],
                    edgecolor=COLORS["border"],
                    linewidth=0.9,
                )
            )
            axis.add_patch(
                Rectangle(
                    (45, card_y),
                    4,
                    48,
                    facecolor=accent,
                    edgecolor="none",
                )
            )
            axis.text(
                63,
                card_y + 24,
                f"{priority:02d}",
                color=accent,
                fontsize=10,
                fontweight="bold",
                family="DejaVu Sans Mono",
                va="center",
            )
            axis.text(
                104,
                card_y + 29,
                device_id,
                color=COLORS["white"],
                fontsize=12,
                fontweight="bold",
                family="DejaVu Sans Mono",
                va="center",
            )
            axis.text(
                104,
                card_y + 11,
                context,
                color=COLORS["muted"],
                fontsize=8.5,
                family="DejaVu Sans",
                va="center",
            )
            axis.text(
                935,
                card_y + 29,
                primary,
                color=COLORS["white"],
                fontsize=9.2,
                family="DejaVu Sans Mono",
                ha="right",
                va="center",
            )
            if secondary:
                axis.text(
                    935,
                    card_y + 11,
                    secondary,
                    color=COLORS["muted"],
                    fontsize=8.5,
                    family="DejaVu Sans",
                    ha="right",
                    va="center",
                )
            priority += 1
            cursor_y -= 57
        cursor_y -= 10

    axis.text(
        48,
        14,
        "Source: fleet_summary.csv + lead_acid_health.csv  |  Validate conditions at site before proposal.",
        color=COLORS["muted"],
        fontsize=8,
        family="DejaVu Sans",
        va="bottom",
    )
    figure.subplots_adjust(left=0.025, right=0.985, top=0.985, bottom=0.025)
    output_path = CHART_DIR / "slide2_call_priority.png"
    figure.savefig(
        output_path,
        dpi=300,
        facecolor=COLORS["background"],
        bbox_inches="tight",
    )
    plt.close(figure)
    return output_path


def assign_area_tiers(areas: pd.DataFrame) -> pd.DataFrame:
    """Split the outage ranking into transparent high/mid/low groups of four."""
    ranked = areas.sort_values(
        "total_outage_hours",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)
    if len(ranked) != 12:
        raise ValueError(f"Expected 12 Bengaluru areas, found {len(ranked)}")
    if ranked["area"].duplicated().any():
        raise ValueError("Area outage profile contains duplicate areas")

    tier_labels = (
        "Tier 1  |  Hybrid + LFP",
        "Tier 2  |  Mid-Hybrid",
        "Tier 3  |  Grid-Tie Solar",
    )
    tier_colors = (COLORS["red"], COLORS["blue"], COLORS["green"])
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["tier"] = [tier_labels[min(index // 4, 2)] for index in range(len(ranked))]
    ranked["tier_color"] = [
        tier_colors[min(index // 4, 2)] for index in range(len(ranked))
    ]
    return ranked


def make_area_ranking_chart() -> Path:
    areas = read_report(
        AREA_PROFILE_PATH,
        {
            "area",
            "area_type",
            "avg_outage_min",
            "total_outage_hours",
        },
    )
    areas["avg_outage_min"] = pd.to_numeric(
        areas["avg_outage_min"], errors="raise"
    )
    areas["total_outage_hours"] = pd.to_numeric(
        areas["total_outage_hours"], errors="raise"
    )
    ranked = assign_area_tiers(areas)

    figure, axis = plt.subplots(figsize=(14, 9), facecolor=COLORS["background"])
    axis.set_facecolor(COLORS["panel"])
    y_positions = list(range(len(ranked)))
    bars = axis.barh(
        y_positions,
        ranked["total_outage_hours"],
        height=0.62,
        color=ranked["tier_color"],
        edgecolor=COLORS["background"],
        linewidth=0.7,
        zorder=3,
    )
    axis.set_yticks(y_positions)
    axis.set_yticklabels(
        [
            f"{area}  |  {area_type}"
            for area, area_type in zip(ranked["area"], ranked["area_type"])
        ],
        color=COLORS["white"],
        fontsize=9,
        family="DejaVu Sans",
    )
    axis.invert_yaxis()

    max_hours = float(ranked["total_outage_hours"].max())
    axis.set_xlim(0, max_hours * 1.4)
    for bar, row in zip(bars, ranked.itertuples(index=False)):
        axis.text(
            bar.get_width() + max_hours * 0.018,
            bar.get_y() + bar.get_height() / 2,
            (
                f"{row.total_outage_hours:,.0f} h"
                f"  |  avg {row.avg_outage_min:.1f} min/event"
            ),
            color=COLORS["white"],
            fontsize=8.5,
            family="DejaVu Sans Mono",
            va="center",
        )

    axis.set_title(
        "BENGALURU  /  ANNUAL OUTAGE EXPOSURE BY AREA",
        loc="left",
        color=COLORS["white"],
        fontsize=19,
        fontweight="bold",
        family="DejaVu Sans",
        pad=22,
    )
    axis.text(
        0,
        1.015,
        "Ranked by area fleet outage hours  |  Labels show average duration per event",
        transform=axis.transAxes,
        color=COLORS["muted"],
        fontsize=9,
        family="DejaVu Sans",
    )
    axis.set_xlabel(
        "Total outage hours across area fleet",
        color=COLORS["muted"],
        labelpad=12,
        fontsize=10,
        family="DejaVu Sans",
    )
    axis.xaxis.grid(
        True,
        color=COLORS["border"],
        linestyle="--",
        linewidth=0.8,
        zorder=0,
    )
    axis.tick_params(axis="x", colors=COLORS["muted"], labelsize=8)
    axis.tick_params(axis="y", length=0, pad=10)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(COLORS["border"])

    legend_items = [
        Patch(facecolor=COLORS["red"], label="Tier 1  |  Hybrid + LFP  (highest 4)"),
        Patch(facecolor=COLORS["blue"], label="Tier 2  |  Mid-Hybrid  (middle 4)"),
        Patch(facecolor=COLORS["green"], label="Tier 3  |  Grid-Tie Solar  (lowest 4)"),
    ]
    legend = axis.legend(
        handles=legend_items,
        loc="lower right",
        frameon=True,
        facecolor=COLORS["panel"],
        edgecolor=COLORS["border"],
        fontsize=8,
    )
    for text in legend.get_texts():
        text.set_color(COLORS["white"])

    figure.subplots_adjust(left=0.29, right=0.98, top=0.91, bottom=0.1)
    output_path = CHART_DIR / "slide3_area_ranking.png"
    figure.savefig(
        output_path,
        dpi=300,
        facecolor=COLORS["background"],
        bbox_inches="tight",
    )
    plt.close(figure)
    return output_path


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    generated = [make_call_priority_chart(), make_area_ranking_chart()]
    for path in generated:
        print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
