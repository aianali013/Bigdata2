"""
████████████████████████████████████████████████████████████████████████
  СТУДЕНТКЕ АРНАЛҒАН ТАПСЫРМА — осы файлдың барлық TODO бөлімдерін толтыр
████████████████████████████████████████████████████████████████████████

Бұл модуль ТЗ 2.2 талаптарын іске асырады:
  ✅  get_shape()        — жол/баған саны
  ✅  get_null_info()    — бос мәндер статистикасы
  ✅  get_numeric_stats()— min / max / mean
  ✅  get_top_values()   — ең жиі кездесетін мәндер
  ➕  clean_data()       — деректерді тазалау (Қосымша)

Барлық функция pandas DataFrame қабылдайды және dict қайтарады.
"""

import pandas as pd
from typing import Any

import pandas as pd
from typing import Any

# ═══════════════════════════════════════════════════════════════════════
# 1. ЖОЛ / БАҒАН САНЫ
# ═══════════════════════════════════════════════════════════════════════

def get_shape(df: pd.DataFrame) -> dict:
    """
    DataFrame-дің жол және баған санын қайтарады.
    """
    row_count, column_count = df.shape

    return {
        "row_count": int(row_count),
        "column_count": int(column_count),
        "column_names": df.columns.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════
# 2. БОС МӘНДЕР (NULL) СТАТИСТИКАСЫ
# ═══════════════════════════════════════════════════════════════════════

def get_null_info(df: pd.DataFrame) -> dict:
    """
    Әр бағандағы бос мәндер (NaN/None) санын есептейді.
    """
    null_series = df.isnull().sum()
    null_counts = {col: int(val) for col, val in null_series.to_dict().items()}
    total_nulls = int(null_series.sum())

    row_count = len(df)
    if row_count == 0:
        null_percent = {col: 0.0 for col in df.columns}
    else:
        null_percent = {
            col: round((count / row_count) * 100, 2)
            for col, count in null_counts.items()
        }

    return {
        "null_counts": null_counts,
        "total_nulls": total_nulls,
        "null_percent": null_percent,
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. САНДЫҚ БАҒАНДАР СТАТИСТИКАСЫ
# ═══════════════════════════════════════════════════════════════════════

def get_numeric_stats(df: pd.DataFrame) -> dict:
    """
    Сандық (numeric) бағандар бойынша min, max, орташа мән есептейді.
    """
    numeric_df = df.select_dtypes(include="number")
    stats = {}

    for col in numeric_df.columns:
        col_series = numeric_df[col].dropna()

        if col_series.empty:
            stats[col] = {
                "min": None,
                "max": None,
                "mean": None,
            }
        else:
            stats[col] = {
                "min": round(float(col_series.min()), 2),
                "max": round(float(col_series.max()), 2),
                "mean": round(float(col_series.mean()), 2),
            }

    return {
        "stats": stats,
        "numeric_columns": numeric_df.columns.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. ЕҢ ЖИІІ КЕЗДЕСЕТІН МӘНДЕР (TOP-N)
# ═══════════════════════════════════════════════════════════════════════

def get_top_values(df: pd.DataFrame, top_n: int = 5) -> dict:
    """
    Әр бағандағы праоаоарапоаооең жиі кездесетін top_n мәнді қайтарады.
    """
    result = {}

    for col in df.columns:
        value_counts = df[col].value_counts(dropna=False).head(top_n)
        top_list = []

        for value, count in value_counts.items():
            if pd.isna(value):
                value = None

            top_list.append({
                "value": value,
                "count": int(count),
            })

        result[col] = top_list

    return {
        "top_values": result
    }


# ═══════════════════════════════════════════════════════════════════════
# 5. ДЕРЕКТЕРДІ ТАЗАЛАУ — ҚОСЫМША ТАПСЫРМА (+5 балл)
# ═══════════════════════════════════════════════════════════════════════

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Деректерді тазалайды және тазаланған DataFrame қайтарады.
    """
    cleaned_df = df.copy()

    cleaned_df.columns = cleaned_df.columns.str.strip().str.lower()

    for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[col] = cleaned_df[col].astype("string").str.strip()

    cleaned_df = cleaned_df.drop_duplicates()

    numeric_cols = cleaned_df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if cleaned_df[col].isnull().any():
            mean_value = cleaned_df[col].mean()
            cleaned_df[col] = cleaned_df[col].fillna(mean_value)

    return cleaned_df