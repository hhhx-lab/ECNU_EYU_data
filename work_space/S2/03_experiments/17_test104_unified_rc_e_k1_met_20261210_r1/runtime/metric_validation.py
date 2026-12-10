"""Small input guards used by the official MET result validator."""

from __future__ import annotations

from collections.abc import Sequence


def has_exact_unique_subject_ids(subject_ids: Sequence[str], expected_count: int) -> bool:
    return (
        expected_count >= 0
        and len(subject_ids) == expected_count
        and all(isinstance(subject_id, str) and subject_id.strip() for subject_id in subject_ids)
        and len(set(subject_ids)) == expected_count
    )
