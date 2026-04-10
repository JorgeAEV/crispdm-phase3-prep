from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.logging import RichHandler


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
    )
    return logging.getLogger("phase3_prep")


def timestamp_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def clean_column_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[\t\n\r]+", " ", name)
    name = name.replace("/", "_").replace("-", "_")
    name = re.sub(r"[()'´`]+", "", name)
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"__+", "_", name)
    return name.strip("_")


def save_json(data: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
