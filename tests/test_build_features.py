import pandas as pd
import numpy as np
import pytest

from src.features.build_features import (
    add_time_features,
    add_cyclical_features,
    add_route_feature,
    add_distance_bucket,
    add_departure_period,
    compute_smoothed_target_encoding,
    apply_target_encoding,
    validate_dataframe,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "FL_DATE": ["2024-01-15", "2024-06-20"],   # Monday, Thursday
        "AIRLINE": ["Delta Air Lines Inc.", "Southwest Airlines Co."],
        "ORIGIN": ["ORD", "LAX"],
        "ORIGIN_CITY": ["Chicago, IL", "Los Angeles, CA"],
        "DEST": ["LAX", "JFK"],
        "DEST_CITY": ["Los Angeles, CA", "New York, NY"],
        "CRS_DEP_TIME": [830, 1830],
        "CRS_ARR_TIME": [1130, 2330],
        "CRS_ELAPSED_TIME": [300.0, 300.0],
        "DISTANCE": [1745.0, 2475.0],
        "is_delayed": [0, 1],
    })


def test_add_time_features_extracts_hour_correctly(sample_df):
    out = add_time_features(sample_df)
    assert out["sched_hour"].tolist() == [8, 18]


def test_add_time_features_day_of_week(sample_df):
    out = add_time_features(sample_df)
    assert out["day_of_week"].tolist() == [0, 3]


def test_is_weekend_flag(sample_df):
    out = add_time_features(sample_df)
    assert out["is_weekend"].tolist() == [0, 0]


def test_cyclical_features_are_bounded(sample_df):
    out = add_time_features(sample_df)
    out = add_cyclical_features(out)
    for col in ["hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos"]:
        assert out[col].between(-1, 1).all()


def test_route_feature_format(sample_df):
    out = add_route_feature(sample_df)
    assert out["route"].tolist() == ["ORD_LAX", "LAX_JFK"]


def test_distance_bucket_assigns_expected_labels(sample_df):
    out = add_distance_bucket(sample_df)
    assert out["distance_bucket"].tolist() == ["long", "very_long"]


def test_departure_period_labels(sample_df):
    out = add_time_features(sample_df)
    out = add_departure_period(out)
    assert out["departure_period"].tolist() == ["Morning", "Evening"]


def test_smoothed_encoding_pulls_low_count_toward_global_mean():
    train = pd.DataFrame({
        "AIRLINE": ["A", "A", "A", "A", "B"],
        "is_delayed": [1, 1, 1, 1, 0],
    })
    rate_map = compute_smoothed_target_encoding(train, "AIRLINE", "is_delayed", m=50.0)
    global_mean = train["is_delayed"].mean()

    assert abs(rate_map["B"] - global_mean) < abs(rate_map["B"] - 0.0)
    assert rate_map["A"] > rate_map["B"]


def test_apply_target_encoding_handles_unseen_category():
    rate_map = pd.Series({"ORD": 0.3, "LAX": 0.2})
    df = pd.DataFrame({"ORIGIN": ["ORD", "SFO"]})
    out = apply_target_encoding(df, rate_map, "ORIGIN", "origin_delay_rate", global_mean=0.25)
    assert out["origin_delay_rate"].iloc[0] == 0.3
    assert out["origin_delay_rate"].iloc[1] == 0.25


def test_validate_dataframe_raises_on_missing_column(sample_df):
    broken = sample_df.drop(columns=["DISTANCE"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(broken)


def test_validate_dataframe_raises_on_empty_df():
    with pytest.raises(ValueError, match="empty"):
        validate_dataframe(pd.DataFrame())


def test_validate_dataframe_raises_on_invalid_date(sample_df):
    broken = sample_df.copy()
    broken.loc[0, "FL_DATE"] = "not-a-date"
    with pytest.raises(ValueError, match="invalid FL_DATE"):
        validate_dataframe(broken)


def test_validate_dataframe_passes_on_good_data(sample_df):
    validate_dataframe(sample_df)