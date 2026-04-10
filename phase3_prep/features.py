from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .config import FeaturesConfig


@dataclass
class FeatureDefinition:
    name: str
    formula: str
    description: str


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.replace(0, np.nan)
    out = a / b
    return out.fillna(0.0)


def build_features(df: pd.DataFrame, cfg: FeaturesConfig) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    catalog: list[FeatureDefinition] = []

    s1_enrolled = "Curricular_units_1st_sem_enrolled"
    s1_eval = "Curricular_units_1st_sem_evaluations"
    s1_approved = "Curricular_units_1st_sem_approved"
    s1_grade = "Curricular_units_1st_sem_grade"
    s2_enrolled = "Curricular_units_2nd_sem_enrolled"
    s2_eval = "Curricular_units_2nd_sem_evaluations"
    s2_approved = "Curricular_units_2nd_sem_approved"
    s2_grade = "Curricular_units_2nd_sem_grade"

    if cfg.add_academic_rates:
        if all(c in df.columns for c in [s1_approved, s1_enrolled]):
            df["rate_approved_1st_sem"] = _safe_div(df[s1_approved], df[s1_enrolled])
            catalog.append(FeatureDefinition("rate_approved_1st_sem", f"{s1_approved}/{s1_enrolled}", "Tasa de aprobación del primer semestre"))
        if all(c in df.columns for c in [s2_approved, s2_enrolled]):
            df["rate_approved_2nd_sem"] = _safe_div(df[s2_approved], df[s2_enrolled])
            catalog.append(FeatureDefinition("rate_approved_2nd_sem", f"{s2_approved}/{s2_enrolled}", "Tasa de aprobación del segundo semestre"))
        if all(c in df.columns for c in [s1_eval, s1_enrolled]):
            df["rate_evaluated_1st_sem"] = _safe_div(df[s1_eval], df[s1_enrolled])
            catalog.append(FeatureDefinition("rate_evaluated_1st_sem", f"{s1_eval}/{s1_enrolled}", "Tasa de evaluaciones del primer semestre"))
        if all(c in df.columns for c in [s2_eval, s2_enrolled]):
            df["rate_evaluated_2nd_sem"] = _safe_div(df[s2_eval], df[s2_enrolled])
            catalog.append(FeatureDefinition("rate_evaluated_2nd_sem", f"{s2_eval}/{s2_enrolled}", "Tasa de evaluaciones del segundo semestre"))

    if cfg.add_semester_aggregates:
        cols = [c for c in [s1_enrolled, s1_eval, s1_approved, s1_grade, s2_enrolled, s2_eval, s2_approved, s2_grade] if c in df.columns]
        if cols:
            if all(c in df.columns for c in [s1_approved, s2_approved]):
                df["total_approved_year1"] = df[s1_approved] + df[s2_approved]
                catalog.append(FeatureDefinition("total_approved_year1", f"{s1_approved}+{s2_approved}", "Total de unidades aprobadas en el primer año"))
            if all(c in df.columns for c in [s1_eval, s2_eval]):
                df["total_evaluations_year1"] = df[s1_eval] + df[s2_eval]
                catalog.append(FeatureDefinition("total_evaluations_year1", f"{s1_eval}+{s2_eval}", "Total de evaluaciones en el primer año"))
            if all(c in df.columns for c in [s1_enrolled, s2_enrolled]):
                df["total_enrolled_year1"] = df[s1_enrolled] + df[s2_enrolled]
                catalog.append(FeatureDefinition("total_enrolled_year1", f"{s1_enrolled}+{s2_enrolled}", "Total de unidades inscritas en el primer año"))
            if all(c in df.columns for c in [s1_grade, s2_grade]):
                df["mean_grade_year1"] = (df[s1_grade] + df[s2_grade]) / 2.0
                catalog.append(FeatureDefinition("mean_grade_year1", f"({s1_grade}+{s2_grade})/2", "Promedio simple de calificaciones del primer año"))

    if cfg.add_semester_deltas:
        if all(c in df.columns for c in [s2_approved, s1_approved]):
            df["delta_approved_s2_s1"] = df[s2_approved] - df[s1_approved]
            catalog.append(FeatureDefinition("delta_approved_s2_s1", f"{s2_approved}-{s1_approved}", "Cambio en aprobaciones de segundo vs primer semestre"))
        if all(c in df.columns for c in [s2_grade, s1_grade]):
            df["delta_grade_s2_s1"] = df[s2_grade] - df[s1_grade]
            catalog.append(FeatureDefinition("delta_grade_s2_s1", f"{s2_grade}-{s1_grade}", "Cambio en calificación de segundo vs primer semestre"))

    if cfg.add_binary_flags:
        if "Debtor" in df.columns:
            df["is_debtor"] = df["Debtor"].astype(int)
            catalog.append(FeatureDefinition("is_debtor", "int(Debtor)", "Indicador binario de deuda"))
        if "Scholarship_holder" in df.columns:
            df["has_scholarship"] = df["Scholarship_holder"].astype(int)
            catalog.append(FeatureDefinition("has_scholarship", "int(Scholarship_holder)", "Indicador binario de beca"))
        if "Displaced" in df.columns:
            df["is_displaced"] = df["Displaced"].astype(int)
            catalog.append(FeatureDefinition("is_displaced", "int(Displaced)", "Indicador binario de desplazamiento"))

    return df, [asdict(c) for c in catalog]
