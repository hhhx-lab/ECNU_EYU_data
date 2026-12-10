"""Parse nnU-Net scalar and region label definitions into discrete IDs."""

from __future__ import annotations


def allowed_discrete_labels(label_map: object) -> set[int]:
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("dataset labels must be a non-empty object")

    allowed: set[int] = set()
    for name, definition in label_map.items():
        if not isinstance(name, str) or not name:
            raise ValueError("dataset label names must be non-empty strings")
        if type(definition) is int:
            values = (definition,)
        elif isinstance(definition, list) and definition:
            values = definition
        else:
            raise ValueError(f"invalid label definition for {name!r}")

        for value in values:
            if type(value) is not int or value < 0:
                raise ValueError(f"label IDs for {name!r} must be non-negative integers")
            allowed.add(value)

    if 0 not in allowed:
        raise ValueError("dataset label map does not define background label 0")
    return allowed
