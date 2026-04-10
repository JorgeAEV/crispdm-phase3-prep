from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from phase3_prep.config import PrepConfig
from phase3_prep.pipeline import run_data_preparation


def test_smoke_run(tmp_path):
    cfg = PrepConfig.from_yaml(BASE / "configs" / "portalegre.yaml")
    cfg.artifacts_dir = str(tmp_path / "artifacts")
    cfg.data_source.csv_path = str(BASE.parent / "data.csv")
    summary = run_data_preparation(cfg)
    assert summary["rows_raw"] > 0
    assert summary["n_train"] > 0
    assert summary["n_model_features"] > 0
