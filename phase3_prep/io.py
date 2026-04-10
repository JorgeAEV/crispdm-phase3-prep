from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DataSourceConfig
from .utils import clean_column_name


def _try_fetch_uci(uci_id: int) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo  # optional dependency

    dataset = fetch_ucirepo(id=uci_id)
    x = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    if y is not None:
        df = pd.concat([x, y], axis=1)
    else:
        df = x
    return df


def load_dataset(cfg: DataSourceConfig) -> pd.DataFrame:
    if cfg.mode == "uci":
        try:
            df = _try_fetch_uci(cfg.uci_id)
        except Exception:
            df = pd.read_csv(cfg.csv_path, sep=cfg.sep)
    else:
        df = pd.read_csv(cfg.csv_path, sep=cfg.sep)

    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def save_dataframe(df: pd.DataFrame, base_path: str | Path, save_csv: bool = True, save_parquet: bool = True) -> list[str]:
    paths: list[str] = []
    base_path = Path(base_path)
    if save_csv:
        csv_path = base_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        paths.append(str(csv_path))
    if save_parquet:
        try:
            pq_path = base_path.with_suffix(".parquet")
            df.to_parquet(pq_path, index=False)
            paths.append(str(pq_path))
        except Exception:
            pass
    return paths
