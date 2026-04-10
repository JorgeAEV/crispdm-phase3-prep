from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PrepConfig
from .features import build_features
from .io import load_dataset, save_dataframe
from .reports import duplicate_report, missing_report, outlier_report_iqr
from .schema import validate_dataset
from .utils import ensure_dir, save_json, setup_logging, timestamp_run_id


PROFILE_MAP = {
    "enrollment_only": lambda cols: [c for c in cols if not c.startswith("Curricular_units_")],
    "enrollment_plus_1st_sem": lambda cols: [c for c in cols if not c.startswith("Curricular_units_2nd_sem")],
    "all": lambda cols: list(cols),
}


def infer_feature_types(df: pd.DataFrame, target_col: str) -> tuple[list[str], list[str]]:
    X = df.drop(columns=[target_col], errors="ignore")
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    for col in list(numeric_cols):
        nunique = X[col].nunique(dropna=True)
        if pd.api.types.is_integer_dtype(X[col]) and nunique <= 10:
            numeric_cols.remove(col)
            categorical_cols.append(col)

    categorical_cols = sorted(set(categorical_cols))
    numeric_cols = [c for c in numeric_cols if c not in categorical_cols]
    return categorical_cols, numeric_cols


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str], cfg: PrepConfig) -> ColumnTransformer:
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy=cfg.formatting.categorical_imputer)),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop=cfg.formatting.one_hot_drop,
            sparse_output=cfg.formatting.sparse_output,
        )),
    ])

    num_steps = [("imputer", SimpleImputer(strategy=cfg.formatting.numeric_imputer))]
    if cfg.formatting.scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    return ColumnTransformer(
        transformers=[
            ("categorical", cat_pipe, categorical_cols),
            ("numeric", num_pipe, numeric_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def select_columns(df: pd.DataFrame, cfg: PrepConfig) -> tuple[pd.DataFrame, dict]:
    target_col = cfg.target.column
    cols = [c for c in df.columns if c != target_col]

    if cfg.selection.profile == "explicit":
        selected = list(cfg.selection.include_columns)
    else:
        selected = PROFILE_MAP.get(cfg.selection.profile, PROFILE_MAP["all"])(cols)

    if cfg.selection.exclude_columns:
        selected = [c for c in selected if c not in cfg.selection.exclude_columns]

    if cfg.selection.drop_id_like:
        selected = [c for c in selected if "id" not in c.lower() and "code" not in c.lower()]

    selected = [c for c in selected if c in df.columns]
    selected_df = df[selected + [target_col]].copy()

    rationale = {
        "profile": cfg.selection.profile,
        "included_columns": selected,
        "excluded_columns": [c for c in df.columns if c not in selected and c != target_col],
        "target_column": target_col,
    }
    return selected_df, rationale


def clean_dataset(df: pd.DataFrame, cfg: PrepConfig) -> tuple[pd.DataFrame, dict]:
    cleaned = df.copy()
    summary: dict = {}

    dup_before = int(cleaned.duplicated().sum())
    if cfg.cleaning.drop_duplicates and dup_before > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    summary["duplicates_removed"] = dup_before

    if cfg.cleaning.coerce_numeric:
        for col in cleaned.columns:
            if col == cfg.target.column:
                continue
            cleaned[col] = pd.to_numeric(cleaned[col], errors="ignore")

    if cfg.cleaning.outlier_clipping.enabled:
        numeric_cols = cleaned.drop(columns=[cfg.target.column]).select_dtypes(include=[np.number]).columns.tolist()
        low_q = cfg.cleaning.outlier_clipping.lower_quantile
        high_q = cfg.cleaning.outlier_clipping.upper_quantile
        bounds = {}
        for col in numeric_cols:
            lo = cleaned[col].quantile(low_q)
            hi = cleaned[col].quantile(high_q)
            cleaned[col] = cleaned[col].clip(lo, hi)
            bounds[col] = {"lower": float(lo), "upper": float(hi)}
        summary["outlier_clipping"] = bounds

    return cleaned, summary


def transform_target(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    df = df.copy()
    target_col = cfg.target.column
    if cfg.target.mode == "binary_dropout":
        df[target_col] = np.where(df[target_col].astype(str) == cfg.target.positive_label, cfg.target.positive_label, "No_Dropout")
    return df


def maybe_profile(df: pd.DataFrame, out_dir: Path, enabled: bool) -> str | None:
    if not enabled:
        return None
    try:
        from ydata_profiling import ProfileReport
        profile = ProfileReport(df, title="Phase 3 Profiling Report", minimal=True)
        out_path = out_dir / "profile.html"
        profile.to_file(out_path)
        return str(out_path)
    except Exception:
        return None


def run_data_preparation(cfg: PrepConfig) -> dict:
    logger = setup_logging()
    run_id = timestamp_run_id(cfg.run_name)
    root = ensure_dir(Path(cfg.artifacts_dir) / run_id)
    raw_dir = ensure_dir(root / "raw")
    selected_dir = ensure_dir(root / "selected")
    cleaned_dir = ensure_dir(root / "cleaned")
    features_dir = ensure_dir(root / "features")
    formatted_dir = ensure_dir(root / "formatted")
    metadata_dir = ensure_dir(root / "metadata")
    profiling_dir = ensure_dir(root / "profiling")

    logger.info("Cargando dataset...")
    df = load_dataset(cfg.data_source)
    save_dataframe(df, raw_dir / "dataset_raw", cfg.exports.save_csv, cfg.exports.save_parquet)

    validation = validate_dataset(df, cfg.target.column, cfg.validation.use_pandera_if_available)
    if cfg.validation.fail_on_error and not validation.valid:
        raise ValueError("Validación fallida: " + " | ".join(validation.errors))

    logger.info("Seleccionando columnas...")
    df = transform_target(df, cfg)
    selected_df, rationale = select_columns(df, cfg)
    save_dataframe(selected_df, selected_dir / "dataset_selected", cfg.exports.save_csv, cfg.exports.save_parquet)
    save_json(rationale, metadata_dir / "selection_rationale.json")

    logger.info("Limpiando dataset...")
    cleaned_df, cleaning_summary = clean_dataset(selected_df, cfg)
    save_dataframe(cleaned_df, cleaned_dir / "dataset_cleaned", cfg.exports.save_csv, cfg.exports.save_parquet)

    miss = missing_report(cleaned_df)
    dup = duplicate_report(cleaned_df)
    numeric_for_outliers = cleaned_df.drop(columns=[cfg.target.column]).select_dtypes(include=[np.number]).columns.tolist()
    outliers = outlier_report_iqr(cleaned_df, numeric_for_outliers)
    if cfg.exports.save_reports:
        save_dataframe(miss, cleaned_dir / "missing_report", True, cfg.exports.save_parquet)
        save_dataframe(dup, cleaned_dir / "duplicate_report", True, cfg.exports.save_parquet)
        save_dataframe(outliers, cleaned_dir / "outlier_report", True, cfg.exports.save_parquet)

    if cfg.features.enabled:
        logger.info("Construyendo atributos derivados...")
        features_df, feature_catalog = build_features(cleaned_df, cfg.features)
    else:
        features_df, feature_catalog = cleaned_df.copy(), []
    save_dataframe(features_df, features_dir / "dataset_features", cfg.exports.save_csv, cfg.exports.save_parquet)
    if cfg.exports.save_feature_catalog:
        save_json({"features": feature_catalog}, metadata_dir / "feature_catalog.json")

    logger.info("Formateando para modelado...")
    X = features_df.drop(columns=[cfg.target.column])
    y = features_df[cfg.target.column].copy()

    stratify = y if cfg.formatting.stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.formatting.test_size,
        random_state=cfg.random_state,
        stratify=stratify,
    )

    categorical_cols, numeric_cols = infer_feature_types(pd.concat([X_train, y_train], axis=1), cfg.target.column)
    preprocessor = build_preprocessor(categorical_cols, numeric_cols, cfg)

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()
    X_train_df = pd.DataFrame(X_train_t, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_t, columns=feature_names, index=X_test.index)

    save_dataframe(X_train_df.reset_index(drop=True), formatted_dir / "X_train", cfg.exports.save_csv, cfg.exports.save_parquet)
    save_dataframe(X_test_df.reset_index(drop=True), formatted_dir / "X_test", cfg.exports.save_csv, cfg.exports.save_parquet)
    save_dataframe(y_train.reset_index(drop=True).to_frame(name=cfg.target.column), formatted_dir / "y_train", cfg.exports.save_csv, cfg.exports.save_parquet)
    save_dataframe(y_test.reset_index(drop=True).to_frame(name=cfg.target.column), formatted_dir / "y_test", cfg.exports.save_csv, cfg.exports.save_parquet)
    save_json({"feature_names": feature_names}, metadata_dir / "formatted_feature_names.json")

    if cfg.exports.save_preprocessor:
        joblib.dump(preprocessor, formatted_dir / "preprocessor.joblib")

    profile_path = maybe_profile(features_df, profiling_dir, cfg.profiling.enabled)

    summary = {
        "run_id": run_id,
        "project_name": cfg.project_name,
        "rows_raw": int(df.shape[0]),
        "rows_selected": int(selected_df.shape[0]),
        "rows_cleaned": int(cleaned_df.shape[0]),
        "rows_features": int(features_df.shape[0]),
        "n_columns_features": int(features_df.shape[1]),
        "target_distribution": y.value_counts(dropna=False).to_dict(),
        "validation": asdict(validation),
        "cleaning_summary": cleaning_summary,
        "n_feature_catalog": len(feature_catalog),
        "n_train": int(X_train_df.shape[0]),
        "n_test": int(X_test_df.shape[0]),
        "n_model_features": int(X_train_df.shape[1]),
        "profile_report": profile_path,
    }
    save_json(summary, metadata_dir / "run_summary.json")

    logger.info("Ejecución finalizada. Run ID: %s", run_id)
    return summary
