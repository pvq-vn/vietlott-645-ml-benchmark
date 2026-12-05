"""Unit tests for Phase 1 data validation, deduplication, and binary label encoding."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import K_DRAWN, N_NUMBERS
from src.data.preprocess import clean_and_audit, encode_binary_labels, validate_record


def test_validate_record_accepts_valid_draw() -> None:
    rec = {"id": "00198", "date": "2017-10-25", "result": [38, 12, 25, 17, 34, 23]}
    ok, reason, norm = validate_record(rec)
    assert ok is True
    assert reason is None
    assert norm is not None
    assert norm["draw_id"] == "00198"
    assert norm["draw_num"] == 198
    assert [norm[f"n{i}"] for i in range(1, 7)] == [12, 17, 23, 25, 34, 38]


@pytest.mark.parametrize(
    "bad_record",
    [
        {"id": "00001", "date": "2020-01-01", "result": [1, 2, 3, 4, 5]},  # too few balls
        {"id": "00002", "date": "2020-01-01", "result": [1, 2, 3, 4, 5, 46]},  # out of range
        {"id": "00003", "date": "2020-01-01", "result": [1, 2, 3, 4, 5, 5]},  # duplicate ball
        {"id": "00004", "date": "not-a-date", "result": [1, 2, 3, 4, 5, 6]},  # bad date
        {"id": "", "date": "2020-01-01", "result": [1, 2, 3, 4, 5, 6]},  # missing id
    ],
)
def test_validate_record_rejects_invalid_records(bad_record: dict) -> None:
    ok, reason, norm = validate_record(bad_record)
    assert ok is False
    assert reason is not None
    assert norm is None


def test_clean_and_audit_deduplicates_sorts_and_encodes() -> None:
    records = [
        {"id": "00002", "date": "2020-01-03", "result": [2, 4, 6, 8, 10, 12], "process_time": "2020-01-03"},
        {"id": "00001", "date": "2020-01-01", "result": [1, 3, 5, 41, 43, 45], "process_time": "2020-01-01"},
        {"id": "00002", "date": "2020-01-03", "result": [2, 4, 6, 8, 10, 14], "process_time": "2020-01-04"},
        {"id": "00003", "date": "2020-01-05", "result": [1, 2, 3, 4, 5, 99]},  # invalid
    ]
    df, labels, audit = clean_and_audit(records)
    assert len(df) == 2
    assert audit["invalid_record_count"] == 1
    assert audit["duplicate_draw_ids_removed"] == 1
    assert list(df["draw_num"]) == [1, 2]
    assert int(df.iloc[1]["n6"]) == 14  # kept latest process_time
    assert labels.shape == (2, N_NUMBERS)
    assert np.all(labels.sum(axis=1) == K_DRAWN)
    assert labels[0, 0] == 1 and labels[0, 44] == 1
    assert df.iloc[0]["even_count"] == 0
    assert df.iloc[0]["low_count"] == 3
    assert df.iloc[1]["even_count"] == 6
    assert df.iloc[1]["low_count"] == 6


def test_encode_binary_labels_matches_balls() -> None:
    records = [
        {"id": "00010", "date": "2021-01-01", "result": [1, 10, 20, 30, 40, 45]},
    ]
    df, labels, _ = clean_and_audit(records)
    encoded = encode_binary_labels(df)
    assert np.array_equal(encoded, labels)
    ones = np.where(encoded[0] == 1)[0] + 1
    assert list(ones) == [1, 10, 20, 30, 40, 45]
