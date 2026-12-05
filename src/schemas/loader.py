"""External dataset ingestion and serialization adapters (CSV, Parquet, JSON/JSONL)."""

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from src.schemas.instruments import (
    BondTermSheet,
    SovereignQuote,
    TradeObservation,
    ValuationRequest,
)


def _parse_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def _read_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p)
        return df.where(pd.notna(df), None).to_dict(orient="records")
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
        return df.where(pd.notna(df), None).to_dict(orient="records")
    if suffix == ".json":
        with p.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {p}, got {type(payload).__name__}")
        return payload
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records
    raise ValueError(f"Unsupported file format '{suffix}' for {p}; expected CSV, Parquet, JSON, or JSONL")


def _write_records(models: Sequence[BaseModel], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [m.model_dump(mode="json") for m in models]

    suffix = p.suffix.lower()
    if suffix == ".csv":
        pd.DataFrame(rows).to_csv(p, index=False)
    elif suffix in {".parquet", ".pq"}:
        pd.DataFrame(rows).to_parquet(p, index=False)
    elif suffix == ".json":
        with p.open("w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
    elif suffix == ".jsonl":
        with p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    else:
        raise ValueError(f"Unsupported export format '{suffix}' for {p}")
    return p


def load_bonds(path: str | Path) -> list[BondTermSheet]:
    """Load and validate bond term sheets from CSV, Parquet, JSON, or JSONL."""
    return [BondTermSheet.model_validate(row) for row in _read_records(path)]


def save_bonds(bonds: Sequence[BondTermSheet], path: str | Path) -> Path:
    """Serialize bond term sheets to CSV, Parquet, JSON, or JSONL."""
    return _write_records(bonds, path)


def load_sovereign_quotes(path: str | Path) -> list[SovereignQuote]:
    """Load and validate sovereign yield curve quotes."""
    return [SovereignQuote.model_validate(row) for row in _read_records(path)]


def save_sovereign_quotes(quotes: Sequence[SovereignQuote], path: str | Path) -> Path:
    """Serialize sovereign yield curve quotes."""
    return _write_records(quotes, path)


def load_trades(path: str | Path) -> list[TradeObservation]:
    """Load and validate historical trade observations."""
    return [TradeObservation.model_validate(row) for row in _read_records(path)]


def save_trades(trades: Sequence[TradeObservation], path: str | Path) -> Path:
    """Serialize trade observations."""
    return _write_records(trades, path)


def load_valuation_requests(
    requests_path: str | Path,
    bonds_by_isin: dict[str, BondTermSheet],
) -> list[ValuationRequest]:
    """Load valuation requests, joining flat snapshot rows against a bond catalog."""
    raw_rows = _read_records(requests_path)
    out: list[ValuationRequest] = []
    for row in raw_rows:
        if "bond" in row and isinstance(row["bond"], dict):
            out.append(ValuationRequest.model_validate(row))
            continue

        isin = str(row["isin"])
        if isin not in bonds_by_isin:
            raise KeyError(f"ISIN '{isin}' referenced in {requests_path} not found in bond catalog")

        conf_raw = row.get("confidence_levels")
        if isinstance(conf_raw, str):
            conf_levels = tuple(float(x.strip()) for x in conf_raw.strip("[]()").split(",") if x.strip())
        elif isinstance(conf_raw, (list, tuple)):
            conf_levels = tuple(float(x) for x in conf_raw)
        else:
            conf_levels = (0.50, 0.90, 0.95)

        out.append(
            ValuationRequest(
                as_of_date=_parse_date(row["as_of_date"]),
                bond=bonds_by_isin[isin],
                days_since_last_trade=float(row["days_since_last_trade"]),
                trailing_30d_trade_count=int(row.get("trailing_30d_trade_count") or 0),
                trailing_30d_volume_cr=float(row.get("trailing_30d_volume_cr") or 0.0),
                last_observed_yield=(
                    float(row["last_observed_yield"])
                    if row.get("last_observed_yield") is not None
                    else None
                ),
                confidence_levels=conf_levels,
            )
        )
    return out
