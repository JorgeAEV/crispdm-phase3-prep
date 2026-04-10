from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataSourceConfig:
    mode: str = "csv"
    csv_path: str = "../data.csv"
    sep: str = ";"
    uci_id: int = 697


@dataclass
class TargetConfig:
    column: str = "Target"
    mode: str = "multiclass"
    positive_label: str = "Dropout"


@dataclass
class SelectionConfig:
    profile: str = "all"
    include_columns: list[str] = field(default_factory=list)
    exclude_columns: list[str] = field(default_factory=list)
    drop_id_like: bool = False


@dataclass
class OutlierClippingConfig:
    enabled: bool = False
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99


@dataclass
class CleaningConfig:
    drop_duplicates: bool = True
    coerce_numeric: bool = False
    outlier_clipping: OutlierClippingConfig = field(default_factory=OutlierClippingConfig)


@dataclass
class FeaturesConfig:
    enabled: bool = True
    add_academic_rates: bool = True
    add_semester_aggregates: bool = True
    add_semester_deltas: bool = True
    add_binary_flags: bool = True


@dataclass
class FormattingConfig:
    test_size: float = 0.2
    stratify: bool = True
    numeric_imputer: str = "median"
    categorical_imputer: str = "most_frequent"
    scaler: str = "standard"
    one_hot_drop: str | None = None
    sparse_output: bool = False


@dataclass
class ValidationConfig:
    use_pandera_if_available: bool = True
    fail_on_error: bool = False


@dataclass
class ProfilingConfig:
    enabled: bool = False


@dataclass
class ExportsConfig:
    save_csv: bool = True
    save_parquet: bool = True
    save_preprocessor: bool = True
    save_feature_catalog: bool = True
    save_reports: bool = True


@dataclass
class PrepConfig:
    project_name: str = "crispdm_phase3_portalegre"
    run_name: str = "portalegre_full"
    random_state: int = 42
    artifacts_dir: str = "artifacts"
    data_source: DataSourceConfig = field(default_factory=DataSourceConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    formatting: FormattingConfig = field(default_factory=FormattingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    exports: ExportsConfig = field(default_factory=ExportsConfig)

    @staticmethod
    def _merge_dataclass(cls, values: dict[str, Any] | None):
        if values is None:
            return cls()
        base = asdict(cls())
        base.update(values)
        if cls is CleaningConfig and isinstance(base.get("outlier_clipping"), dict):
            base["outlier_clipping"] = OutlierClippingConfig(**base["outlier_clipping"])
        return cls(**base)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PrepConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(
            project_name=raw.get("project_name", cls().project_name),
            run_name=raw.get("run_name", cls().run_name),
            random_state=raw.get("random_state", cls().random_state),
            artifacts_dir=raw.get("artifacts_dir", cls().artifacts_dir),
            data_source=cls._merge_dataclass(DataSourceConfig, raw.get("data_source")),
            target=cls._merge_dataclass(TargetConfig, raw.get("target")),
            selection=cls._merge_dataclass(SelectionConfig, raw.get("selection")),
            cleaning=cls._merge_dataclass(CleaningConfig, raw.get("cleaning")),
            features=cls._merge_dataclass(FeaturesConfig, raw.get("features")),
            formatting=cls._merge_dataclass(FormattingConfig, raw.get("formatting")),
            validation=cls._merge_dataclass(ValidationConfig, raw.get("validation")),
            profiling=cls._merge_dataclass(ProfilingConfig, raw.get("profiling")),
            exports=cls._merge_dataclass(ExportsConfig, raw.get("exports")),
        )
