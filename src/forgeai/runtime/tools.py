"""ForgeAI runtime tools – deterministic csv_lookup, calculator, current_date, weather."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional


def csv_lookup(
    csv_path: str | Path,
    filters: Optional[dict[str, str]] = None,
    limit: int = 10,
) -> list[dict[str, str]]:
    """Typed row lookup on a CSV file with case-insensitive substring column filters."""
    path = Path(csv_path)
    if not path.exists():
        return [{"error": f"CSV not found: {csv_path}"}]

    matches: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if not filters:
                matches.append(dict(row))
            else:
                ok = True
                for col, val in filters.items():
                    cell = str(row.get(col, "")).lower()
                    if str(val).lower() not in cell:
                        ok = False
                        break
                if ok:
                    matches.append(dict(row))
            if len(matches) >= limit:
                break
    return matches


def calculator(op: str, a: str | float | int, b: str | float | int) -> dict[str, Any]:
    """Safe Decimal arithmetic: add, sub, mul, div."""
    try:
        da = Decimal(str(a))
        db = Decimal(str(b))
    except (InvalidOperation, ValueError) as exc:
        return {"error": f"Invalid number: {exc}"}

    op_norm = op.lower().strip()
    if op_norm in ("add", "+"):
        res = da + db
    elif op_norm in ("sub", "-"):
        res = da - db
    elif op_norm in ("mul", "*"):
        res = da * db
    elif op_norm in ("div", "/"):
        if db == 0:
            return {"error": "Division by zero"}
        res = da / db
    else:
        return {"error": f"Unsupported op: {op}"}

    return {"result": str(res.normalize())}


def current_date(frozen_iso: Optional[str] = None) -> dict[str, str]:
    """Return current UTC date/time, or frozen ISO timestamp during deterministic evals."""
    if frozen_iso:
        return {"iso": frozen_iso, "frozen": "true"}
    now = datetime.now(timezone.utc)
    return {"iso": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "frozen": "false"}


def weather(location: str, fixture_data: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Return weather for location; uses fixture_data during evals."""
    if fixture_data is not None:
        return fixture_data.get(location, {"location": location, "summary": "Fixture unavailable"})
    return {"location": location, "error": "Live weather disabled in offline mode"}
