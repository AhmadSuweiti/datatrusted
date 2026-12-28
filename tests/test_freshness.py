from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from datatrusted import check_freshness

NOW = datetime(2026, 12, 28, 9, tzinfo=timezone.utc)
MAX_AGE = timedelta(minutes=30)


def check(value, **kwargs):
    return check_freshness(value, **{"as_of": NOW, "max_age": MAX_AGE, **kwargs})


@pytest.mark.parametrize("value", [
    NOW, NOW - MAX_AGE, NOW - timedelta(seconds=1),
    NOW.astimezone(timezone(timedelta(hours=3))),
    pd.Timestamp(NOW),
])
def test_valid_inclusive_window(value):
    assert check(value).to_dict() == {"passed": True, "issues": []}


@pytest.mark.parametrize(("value", "code"), [
    (None, "freshness_timestamp_missing"),
    ("2026-12-28T09:00:00Z", "freshness_timestamp_invalid"),
    (NOW.replace(tzinfo=None), "freshness_timestamp_invalid"),
    (pd.NaT, "freshness_timestamp_invalid"),
    (NOW + timedelta(microseconds=1), "freshness_timestamp_future"),
    (NOW - MAX_AGE - timedelta(microseconds=1), "freshness_timestamp_stale"),
])
def test_bad_observations_fail_without_echoing_timestamps(value, code):
    assert check(value).to_dict() == {"passed": False, "issues": [{"code": code}]}


@pytest.mark.parametrize("kwargs", [
    {"as_of": None}, {"as_of": NOW.replace(tzinfo=None)}, {"as_of": pd.NaT},
    {"max_age": 30}, {"max_age": timedelta(seconds=-1)},
])
def test_bad_reference_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        check(NOW, **kwargs)


def test_dst_fold_is_compared_as_an_instant():
    zone = ZoneInfo("America/New_York")
    first = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=0)
    second = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=1)
    assert not check(first, as_of=second, max_age=timedelta(minutes=59)).passed
    assert check(first, as_of=second, max_age=timedelta(hours=1)).passed


def test_zero_age_means_same_instant():
    assert check(NOW, max_age=timedelta(0)).passed
    assert not check(NOW - timedelta(microseconds=1), max_age=timedelta(0)).passed
