"""Tests for the attrition metrics.

Each small test uses a tiny, hand-made table so the expected answer can be
worked out on paper. The tests at the bottom run the metrics on the real
dataset and check that the numbers agree with each other.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_by_travel,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def small_df():
    """Six employees with outcomes that are easy to count by hand.

    Sales:   3 employees, 2 left  -> 66.67%
    HR:      2 employees, 0 left  ->  0.00%
    IT:      1 employee,  1 left  -> 100.00%
    Overall: 6 employees, 3 left  ->  50.00%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes"],
            "travel_frequency": ["Frequent", "Rarely", "Rarely", "Rarely", "Rarely", "Frequent"],
            "job_satisfaction": [1, 2, 2, 4, 4, 2],
            "monthly_income": [3000, 4000, 5000, 7000, 8000, 3500],
            "attrition": ["Yes", "Yes", "No", "No", "No", "Yes"],
        }
    )


@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_PATH))


def row_for(table, column, value):
    """Return the single row of `table` where `column` equals `value`."""
    rows = table[table[column] == value]
    assert len(rows) == 1, f"expected one row for {column}={value!r}"
    return rows.iloc[0]


# --- attrition_rate --------------------------------------------------------

def test_attrition_rate_returns_expected_percent(small_df):
    assert attrition_rate(small_df) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_on_empty_table_is_zero(small_df):
    assert attrition_rate(small_df.iloc[0:0]) == 0.0


# --- attrition_by_department ----------------------------------------------

def test_attrition_by_department_returns_expected_columns(small_df):
    result = attrition_by_department(small_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_counts_and_rates(small_df):
    result = attrition_by_department(small_df)

    sales = row_for(result, "department", "Sales")
    assert (sales["employees"], sales["leavers"], sales["attrition_rate"]) == (3, 2, 66.67)

    hr = row_for(result, "department", "HR")
    assert (hr["employees"], hr["leavers"], hr["attrition_rate"]) == (2, 0, 0.0)

    it = row_for(result, "department", "IT")
    assert (it["employees"], it["leavers"], it["attrition_rate"]) == (1, 1, 100.0)


def test_attrition_by_department_is_sorted_highest_rate_first(small_df):
    result = attrition_by_department(small_df)
    assert list(result["department"]) == ["IT", "Sales", "HR"]


def test_attrition_by_department_counts_rows_with_missing_id(small_df):
    small_df.loc[0, "employee_id"] = None
    result = attrition_by_department(small_df)
    assert result["employees"].sum() == len(small_df)


# --- attrition_by_overtime ------------------------------------------------

def test_attrition_by_overtime_counts_and_rates(small_df):
    result = attrition_by_overtime(small_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]

    yes = row_for(result, "overtime", "Yes")
    assert (yes["employees"], yes["leavers"], yes["attrition_rate"]) == (3, 3, 100.0)

    no = row_for(result, "overtime", "No")
    assert (no["employees"], no["leavers"], no["attrition_rate"]) == (3, 0, 0.0)


# --- attrition_by_travel -------------------------------------------------

def test_attrition_by_travel_counts_and_rates(small_df):
    result = attrition_by_travel(small_df)
    assert list(result.columns) == ["travel_frequency", "employees", "leavers", "attrition_rate"]

    # Frequent: both travellers left. Rarely: 1 of 4 left.
    frequent = row_for(result, "travel_frequency", "Frequent")
    assert (frequent["employees"], frequent["leavers"], frequent["attrition_rate"]) == (2, 2, 100.0)

    rarely = row_for(result, "travel_frequency", "Rarely")
    assert (rarely["employees"], rarely["leavers"], rarely["attrition_rate"]) == (4, 1, 25.0)

    assert list(result["travel_frequency"]) == ["Frequent", "Rarely"]


# --- average_income_by_attrition ------------------------------------------

def test_average_income_by_attrition(small_df):
    result = average_income_by_attrition(small_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]

    # Leavers: (3000 + 4000 + 3500) / 3 = 3500.00
    assert row_for(result, "attrition", "Yes")["avg_monthly_income"] == 3500.0
    # Stayers: (5000 + 7000 + 8000) / 3 = 6666.67 after rounding
    assert row_for(result, "attrition", "No")["avg_monthly_income"] == 6666.67


# --- satisfaction_summary --------------------------------------------------

def test_satisfaction_summary_counts(small_df):
    result = satisfaction_summary(small_df)
    assert list(result["job_satisfaction"]) == [1, 2, 4]

    level_2 = row_for(result, "job_satisfaction", 2)
    assert (level_2["total_employees"], level_2["leavers"]) == (3, 2)


def test_satisfaction_summary_rate_is_within_each_level(small_df):
    result = satisfaction_summary(small_df)
    # Level 1: 1 of 1 left; level 2: 2 of 3 left; level 4: 0 of 2 left.
    assert row_for(result, "job_satisfaction", 1)["attrition_rate"] == 100.0
    assert row_for(result, "job_satisfaction", 2)["attrition_rate"] == 66.67
    assert row_for(result, "job_satisfaction", 4)["attrition_rate"] == 0.0


# --- Real dataset: the numbers should agree with each other ----------------

def test_real_data_overall_rate(real_df):
    # 13 of 30 employees left.
    assert attrition_rate(real_df) == 43.33


@pytest.mark.parametrize(
    "breakdown",
    [attrition_by_department, attrition_by_overtime, attrition_by_travel],
    ids=["department", "overtime", "travel"],
)
def test_real_data_breakdowns_add_up_to_totals(real_df, breakdown):
    result = breakdown(real_df)
    assert result["employees"].sum() == len(real_df)
    assert result["leavers"].sum() == (real_df["attrition"] == "Yes").sum()


def test_real_data_satisfaction_counts_add_up_to_totals(real_df):
    result = satisfaction_summary(real_df)
    assert result["total_employees"].sum() == len(real_df)
    assert result["leavers"].sum() == (real_df["attrition"] == "Yes").sum()


def test_real_data_satisfaction_rates(real_df):
    # Every employee at levels 1 and 2 left; nobody at levels 3 and 4 did.
    result = satisfaction_summary(real_df)
    assert list(result["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]


def test_real_data_rates_are_valid_percentages(real_df):
    for table in (
        attrition_by_department(real_df),
        attrition_by_overtime(real_df),
        attrition_by_travel(real_df),
        satisfaction_summary(real_df),
    ):
        assert table["attrition_rate"].between(0, 100).all()
