from __future__ import annotations

import pandas as pd


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(4),
        "dtype": df.dtypes.astype(str),
    }).reset_index(names="column")
    return report.sort_values(["missing_count", "column"], ascending=[False, True])


def duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    duplicated = df.duplicated()
    return pd.DataFrame({
        "duplicate_rows": [int(duplicated.sum())],
        "duplicate_pct": [round(float(duplicated.mean() * 100), 4)],
    })


def outlier_report_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    if not numeric_cols:
        return pd.DataFrame(columns=["variable", "outliers", "percentage", "lower_bound", "upper_bound"])

    q1 = df[numeric_cols].quantile(0.25)
    q3 = df[numeric_cols].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_counts = ((df[numeric_cols] < lower) | (df[numeric_cols] > upper)).sum()

    rows = []
    for col in numeric_cols:
        rows.append({
            "variable": col,
            "outliers": int(outlier_counts[col]),
            "percentage": round(float(outlier_counts[col] / len(df) * 100), 4),
            "lower_bound": float(lower[col]),
            "upper_bound": float(upper[col]),
        })
    return pd.DataFrame(rows).sort_values("outliers", ascending=False)
