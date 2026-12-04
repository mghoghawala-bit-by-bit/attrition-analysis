"""Tests for loading and cleaning.

Every metric counts a leaver only when attrition is exactly "Yes", so these
tests check that cleaning produces those exact labels and fills gaps.
"""

import numpy as np
import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data
from src.metrics import attrition_rate


def make_raw(**overrides):
    """Two valid employees; pass a column name to replace its values."""
    data = {
        "employee_id": [1, 2],
        "department": ["Sales", "HR"],
        "age": [30, 40],
        "monthly_income": [4000, 6000],
        "job_satisfaction": [2, 4],
        "overtime": ["Yes", "No"],
        "travel_frequency": ["Frequent", "Rarely"],
        "years_at_company": [2, 8],
        "attrition": ["Yes", "No"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_missing_required_column_raises():
    raw = make_raw().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(raw)


def test_all_required_columns_are_kept():
    cleaned = clean_employee_data(make_raw())
    assert set(REQUIRED_COLUMNS) <= set(cleaned.columns)


def test_attrition_labels_are_normalised_so_metrics_count_them():
    cleaned = clean_employee_data(make_raw(attrition=[" yes", "NO "]))
    assert list(cleaned["attrition"]) == ["Yes", "No"]
    assert attrition_rate(cleaned) == 50.0


def test_text_columns_are_trimmed():
    cleaned = clean_employee_data(make_raw(department=[" Sales ", "HR"], overtime=["Yes ", " No"]))
    assert list(cleaned["department"]) == ["Sales", "HR"]
    assert list(cleaned["overtime"]) == ["Yes", "No"]


def test_missing_values_are_filled_with_documented_defaults():
    raw = make_raw(
        department=[np.nan, "HR"],
        overtime=[np.nan, "No"],
        travel_frequency=[np.nan, "Rarely"],
        job_satisfaction=[np.nan, 4],
        monthly_income=[np.nan, 6000],
    )
    cleaned = clean_employee_data(raw)
    first = cleaned.iloc[0]
    assert first["department"] == "Unknown"
    assert first["overtime"] == "No"
    assert first["travel_frequency"] == "Rarely"
    assert first["job_satisfaction"] == 3
    assert first["monthly_income"] == 6000  # median of the known incomes


def test_cleaning_does_not_change_the_input():
    raw = make_raw(attrition=[" yes", "No"])
    clean_employee_data(raw)
    assert raw.loc[0, "attrition"] == " yes"
