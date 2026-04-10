from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]


EXPECTED_TARGETS = {"Dropout", "Enrolled", "Graduate"}


def basic_validate(df: pd.DataFrame, target_col: str) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    if target_col not in df.columns:
        errors.append(f"No existe la columna objetivo: {target_col}")
        return ValidationResult(False, errors, warnings)

    if df.empty:
        errors.append("El dataset está vacío")

    if df.columns.duplicated().any():
        errors.append("Existen nombres de columna duplicados")

    observed = set(df[target_col].dropna().astype(str).unique().tolist())
    missing_targets = EXPECTED_TARGETS - observed
    if missing_targets:
        warnings.append(f"Faltan clases esperadas en target: {sorted(missing_targets)}")

    return ValidationResult(len(errors) == 0, errors, warnings)


def pandera_validate(df: pd.DataFrame, target_col: str) -> ValidationResult:
    try:
        import pandera.pandas as pa
        from pandera import Check
    except Exception:
        return basic_validate(df, target_col)

    checks = []
    if target_col in df.columns:
        checks.append(Check.isin(list(EXPECTED_TARGETS)))

    schema = pa.DataFrameSchema({
        target_col: pa.Column(str, nullable=False, checks=checks),
    }, coerce=False, strict=False)

    try:
        schema.validate(df)
        return basic_validate(df, target_col)
    except Exception as exc:
        res = basic_validate(df, target_col)
        res.errors.append(str(exc))
        res.valid = False
        return res


def validate_dataset(df: pd.DataFrame, target_col: str, use_pandera_if_available: bool = True) -> ValidationResult:
    if use_pandera_if_available:
        return pandera_validate(df, target_col)
    return basic_validate(df, target_col)
