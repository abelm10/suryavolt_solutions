"""Normalize the fleet telemetry exports and write a cleaned Parquet dataset."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


RAW_DATA_DIR = Path(r"D:\silent_fleet_data\silent_fleet_data")
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
LEGACY_DEVICE_IDS = {
    "SV-0001",
    "SV-0006",
    "SV-0016",
    "SV-0020",
    "SV-0022",
    "SV-0023",
    "SV-0029",
    "SV-0032",
    "SV-0033",
    "SV-0036",
    "SV-0046",
    "SV-0048",
}

TELEMETRY_VALUE_COLUMNS = [
    "grid_voltage_v",
    "grid_power_w",
    "pv_power_w",
    "load_power_w",
    "battery_voltage_v",
    "battery_current_a",
    "battery_soc_pct",
    "battery_soh_pct",
    "battery_temp_c",
    "cell_imbalance_mv",
    "battery_status",
    "fault_code",
    "cycle_count",
]
NUMERIC_COLUMNS = [
    "grid_voltage_v",
    "grid_power_w",
    "pv_power_w",
    "load_power_w",
    "battery_voltage_v",
    "battery_current_a",
    "battery_soc_pct",
    "battery_soh_pct",
    "battery_temp_c",
    "cell_imbalance_mv",
    "cycle_count",
]
STRING_DATASET_COLUMNS = [
    "device_id",
    "area",
    "system_type",
    "model",
    "gateway_fw",
    "sku",
    "catalogue_category",
    "catalogue_product_name",
]
DATASET_COLUMNS = (
    ["device_id"]
    + ["timestamp"]
    + [column for column in TELEMETRY_VALUE_COLUMNS if column not in {"battery_status", "fault_code"}]
    + ["battery_status", "fault_code"]
    + STRING_DATASET_COLUMNS[1:]
    + ["rated_w", "pv_capacity_wp", "catalogue_price_inr"]
)
KNOWN_FAULT_CODES = {f"E{code:02d}" for code in range(7)}
INTERVAL_HOURS = 5 / 60


def build_parquet_schema() -> pa.Schema:
    """Return a fixed schema so every device can be written as one row group."""
    fields = [
        pa.field("device_id", pa.string()),
        pa.field("timestamp", pa.timestamp("ns")),
    ]
    fields.extend(
        pa.field(column, pa.float64())
        for column in NUMERIC_COLUMNS
        if column != "cycle_count"
    )
    fields.extend(
        [
            pa.field("battery_status", pa.string()),
            pa.field("fault_code", pa.string()),
            pa.field("cycle_count", pa.float64()),
            pa.field("area", pa.string()),
            pa.field("system_type", pa.string()),
            pa.field("model", pa.string()),
            pa.field("gateway_fw", pa.string()),
            pa.field("sku", pa.string()),
            pa.field("catalogue_category", pa.string()),
            pa.field("catalogue_product_name", pa.string()),
            pa.field("rated_w", pa.float64()),
            pa.field("pv_capacity_wp", pa.float64()),
            pa.field("catalogue_price_inr", pa.float64()),
        ]
    )
    return pa.schema(fields)


def record_count(
    counts: dict[str, dict[str, int]],
    check: str,
    values_affected: int,
    rows_affected: int | None = None,
) -> None:
    entry = counts[check]
    entry["values_affected"] += values_affected
    entry["rows_affected"] += (
        values_affected if rows_affected is None else rows_affected
    )


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def normalize_telemetry(
    path: Path,
    expected_device_id: str,
    counts: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Read and normalize one firmware-specific CSV."""
    raw = pd.read_csv(path)
    is_legacy = "device_id" not in raw.columns
    if is_legacy != (expected_device_id in LEGACY_DEVICE_IDS):
        raise ValueError(f"Unexpected telemetry schema for {path.name}")

    if is_legacy:
        expected_columns = {
            "ts", "unit", "state", "soc", "vbat", "ibat", "tbat", "vac_in",
            "p_out", "p_grid", "p_pv", "soh", "dv_cell", "err", "cyc",
        }
        missing_columns = expected_columns.difference(raw.columns)
        if missing_columns:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")

        device_ids = (
            raw["unit"]
            .astype("string")
            .str.replace(r"^SV(\d{4})$", r"SV-\1", regex=True)
        )
        if not device_ids.eq(expected_device_id).all():
            raise ValueError(f"Device identifiers in {path.name} do not match its filename")

        epoch_seconds = pd.to_numeric(raw["ts"], errors="coerce")
        timestamps = (
            pd.to_datetime(epoch_seconds, unit="s", utc=True, errors="coerce")
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )
        err = pd.to_numeric(raw["err"], errors="coerce")
        invalid_err = err.notna() & (
            ~err.between(0, 6) | (err % 1 != 0)
        )
        record_count(
            counts,
            "legacy_err_values_mapped_to_unknown",
            int(invalid_err.sum()),
        )
        fault_codes = err.map({code: f"E{code:02d}" for code in range(7)})
        fault_codes = fault_codes.astype("string")
        fault_codes.loc[invalid_err] = "E99_UNKNOWN"

        normalized = pd.DataFrame(
            {
                "device_id": device_ids,
                "timestamp": timestamps,
                "grid_voltage_v": numeric_series(raw, "vac_in"),
                "grid_power_w": numeric_series(raw, "p_grid"),
                "pv_power_w": numeric_series(raw, "p_pv"),
                "load_power_w": numeric_series(raw, "p_out"),
                "battery_voltage_v": numeric_series(raw, "vbat"),
                "battery_current_a": -numeric_series(raw, "ibat"),
                "battery_soc_pct": numeric_series(raw, "soc"),
                "battery_soh_pct": numeric_series(raw, "soh"),
                "battery_temp_c": (numeric_series(raw, "tbat") - 32) * 5 / 9,
                "cell_imbalance_mv": numeric_series(raw, "dv_cell"),
                "battery_status": raw["state"].map(
                    {"CHG": "charging", "DSG": "discharging", "IDLE": "idle"}
                ).astype("string"),
                "fault_code": fault_codes,
                "cycle_count": numeric_series(raw, "cyc"),
            }
        )
    else:
        expected_columns = {
            "device_id", "timestamp", *TELEMETRY_VALUE_COLUMNS,
        }
        missing_columns = expected_columns.difference(raw.columns)
        if missing_columns:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")
        if not raw["device_id"].astype("string").eq(expected_device_id).all():
            raise ValueError(f"Device identifiers in {path.name} do not match its filename")

        source_timestamps = raw["timestamp"].astype("string")
        placeholder_rows = source_timestamps.str.startswith("2000-", na=False)
        record_count(
            counts,
            "placeholder_timestamp_rows_dropped",
            int(placeholder_rows.sum()),
        )
        raw = raw.loc[~placeholder_rows].copy()
        source_timestamps = source_timestamps.loc[~placeholder_rows]
        timestamps = pd.to_datetime(source_timestamps, errors="coerce")
        normalized = pd.DataFrame(
            {
                "device_id": raw["device_id"].astype("string"),
                "timestamp": timestamps,
                **{
                    column: numeric_series(raw, column)
                    for column in NUMERIC_COLUMNS
                },
                "battery_status": raw["battery_status"].astype("string"),
                "fault_code": raw["fault_code"].astype("string"),
            }
        )

    invalid_timestamps = normalized["timestamp"].isna()
    record_count(
        counts,
        "invalid_timestamp_rows_dropped",
        int(invalid_timestamps.sum()),
    )
    normalized = normalized.loc[~invalid_timestamps].copy()

    sanity_checks = [
        ("battery_soc_pct_out_of_range_nulled", "battery_soc_pct", 0, 100),
        ("battery_soh_pct_out_of_range_nulled", "battery_soh_pct", 0, 100),
        ("battery_temp_c_out_of_range_nulled", "battery_temp_c", 0, 80),
        ("grid_voltage_v_out_of_range_nulled", "grid_voltage_v", 0, 350),
    ]
    for check, column, lower, upper in sanity_checks:
        values = normalized[column]
        invalid = values.notna() & ~values.between(lower, upper)
        record_count(counts, check, int(invalid.sum()))
        normalized.loc[invalid, column] = float("nan")

    for column in ("load_power_w", "pv_power_w"):
        invalid = normalized[column].notna() & normalized[column].lt(0)
        record_count(
            counts,
            f"negative_{column}_nulled",
            int(invalid.sum()),
        )
        normalized.loc[invalid, column] = float("nan")

    normalized = normalized.sort_values(
        ["device_id", "timestamp"], kind="stable"
    )
    duplicate_rows = normalized.duplicated(
        subset=["device_id", "timestamp"], keep="last"
    )
    record_count(
        counts,
        "duplicate_device_timestamp_rows_dropped",
        int(duplicate_rows.sum()),
    )
    return normalized.loc[~duplicate_rows].reset_index(drop=True)


def nullable_max(values: pd.Series) -> float:
    result = values.max()
    return float(result) if pd.notna(result) else float("nan")


def nullable_min(values: pd.Series) -> float:
    result = values.min()
    return float(result) if pd.notna(result) else float("nan")


def build_device_summary(
    frame: pd.DataFrame,
    metadata: pd.Series,
) -> dict[str, Any]:
    """Summarize one device; missing_pct covers 13 telemetry fields, energy assumes five-minute rows."""
    latest_soh = frame["battery_soh_pct"].dropna()
    faults = frame["fault_code"]
    missing_pct = (
        frame[TELEMETRY_VALUE_COLUMNS].isna().to_numpy().mean() * 100
        if not frame.empty
        else float("nan")
    )

    return {
        "device_id": metadata["device_id"],
        "area": metadata["area"],
        "system_type": metadata["system_type"],
        "model": metadata["model"],
        "gateway_fw": metadata["gateway_fw"],
        "valid_rows": len(frame),
        "missing_pct": missing_pct,
        "min_soh": nullable_min(frame["battery_soh_pct"]),
        "latest_soh": float(latest_soh.iloc[-1]) if not latest_soh.empty else float("nan"),
        "max_temp_c": nullable_max(frame["battery_temp_c"]),
        "max_imbalance_mv": nullable_max(frame["cell_imbalance_mv"]),
        "fault_E01": int(faults.eq("E01").sum()),
        "fault_E03": int(faults.eq("E03").sum()),
        "fault_E04": int(faults.eq("E04").sum()),
        "fault_E05": int(faults.eq("E05").sum()),
        "unknown_faults": int(
            (faults.notna() & ~faults.isin(KNOWN_FAULT_CODES)).sum()
        ),
        "max_load_w": nullable_max(frame["load_power_w"]),
        "rated_w": metadata["rated_w"],
        "pv_capacity_wp": metadata["pv_capacity_wp"],
        "max_pv_w": nullable_max(frame["pv_power_w"]),
        "total_pv_kwh": float(frame["pv_power_w"].fillna(0).sum() * INTERVAL_HOURS / 1000),
        "total_grid_import_kwh": float(
            frame["grid_power_w"].clip(lower=0).fillna(0).sum()
            * INTERVAL_HOURS
            / 1000
        ),
        "total_grid_export_kwh": float(
            -frame["grid_power_w"].clip(upper=0).fillna(0).sum()
            * INTERVAL_HOURS
            / 1000
        ),
        "outage_hours": float(
            frame["grid_voltage_v"].lt(150).sum() * INTERVAL_HOURS
        ),
    }


def main() -> None:
    telemetry_dir = RAW_DATA_DIR / "telemetry"
    devices_path = RAW_DATA_DIR / "devices.csv"
    catalogue_path = RAW_DATA_DIR / "catalogue.csv"
    if not devices_path.is_file() or not catalogue_path.is_file() or not telemetry_dir.is_dir():
        raise FileNotFoundError(f"Expected devices.csv, catalogue.csv, and telemetry/ under {RAW_DATA_DIR}")

    devices = pd.read_csv(devices_path)
    catalogue = pd.read_csv(catalogue_path)
    if devices["device_id"].duplicated().any() or catalogue["sku"].duplicated().any():
        raise ValueError("devices.csv device_id and catalogue.csv sku values must be unique")

    legacy_from_metadata = set(
        devices.loc[devices["gateway_fw"].astype("string").str.startswith("1."), "device_id"]
    )
    if legacy_from_metadata != LEGACY_DEVICE_IDS:
        raise ValueError("The fw 1.x device list does not match devices.csv")

    catalogue_fields = catalogue[
        ["sku", "category", "product_name", "price_inr"]
    ].rename(
        columns={
            "category": "catalogue_category",
            "product_name": "catalogue_product_name",
            "price_inr": "catalogue_price_inr",
        }
    )
    device_metadata = devices.merge(
        catalogue_fields,
        on="sku",
        how="left",
        validate="many_to_one",
    )
    if device_metadata["catalogue_product_name"].isna().any():
        raise ValueError("Some device SKUs have no matching catalogue entry")
    device_metadata = device_metadata.set_index("device_id", drop=False)

    files = sorted(telemetry_dir.glob("*.csv"))
    expected_ids = set(device_metadata.index)
    file_ids = {path.stem for path in files}
    if len(files) != 54 or file_ids != expected_ids:
        raise ValueError(
            f"Expected one telemetry CSV for each of 54 devices; found {len(files)} files"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = OUTPUT_DIR / "clean_fleet.parquet"
    summary_path = OUTPUT_DIR / "fleet_summary.csv"
    log_path = OUTPUT_DIR / "cleaning_log.csv"
    parquet_temp = parquet_path.with_suffix(".parquet.tmp")
    summary_temp = summary_path.with_suffix(".csv.tmp")
    log_temp = log_path.with_suffix(".csv.tmp")
    counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"values_affected": 0, "rows_affected": 0}
    )
    summaries: list[dict[str, Any]] = []
    schema = build_parquet_schema()

    with pq.ParquetWriter(parquet_temp, schema, compression="snappy") as writer:
        for path in files:
            device_id = path.stem
            frame = normalize_telemetry(path, device_id, counts)
            metadata = device_metadata.loc[device_id]
            summaries.append(build_device_summary(frame, metadata))

            for column in STRING_DATASET_COLUMNS:
                if column == "device_id":
                    value = device_id
                else:
                    value = metadata[column]
                frame[column] = pd.Series(value, index=frame.index, dtype="string")
            for column in ("rated_w", "pv_capacity_wp", "catalogue_price_inr"):
                frame[column] = float(metadata[column]) if pd.notna(metadata[column]) else float("nan")
            frame = frame.reindex(columns=DATASET_COLUMNS)

            table = pa.Table.from_pandas(
                frame,
                schema=schema,
                preserve_index=False,
                safe=False,
            )
            writer.write_table(table)

    summary = pd.DataFrame(summaries).sort_values("device_id")
    summary.to_csv(summary_temp, index=False, float_format="%.4f")
    log_rows = [
        {
            "check": check,
            "values_affected": values["values_affected"],
            "rows_affected": values["rows_affected"],
            "action": (
                "mapped to E99_UNKNOWN"
                if check == "legacy_err_values_mapped_to_unknown"
                else "dropped"
                if check.endswith("_dropped")
                else "nulled"
            ),
        }
        for check, values in sorted(counts.items())
    ]
    cleaning_log = pd.DataFrame(
        log_rows,
        columns=["check", "values_affected", "rows_affected", "action"],
    )
    cleaning_log.to_csv(log_temp, index=False)

    parquet_temp.replace(parquet_path)
    summary_temp.replace(summary_path)
    log_temp.replace(log_path)

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 240,
    ):
        print(summary.to_string(index=False))
    print(f"\nWrote {len(summary)} device summaries to {summary_path}")
    print(f"Wrote cleaned telemetry to {parquet_path}")
    print(f"Wrote cleaning counts to {log_path}")
    print("\nCleaning counts:")
    print(cleaning_log.to_string(index=False))


if __name__ == "__main__":
    main()
