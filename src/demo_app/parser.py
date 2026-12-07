"""Tiny parsing functions for the demo test suite."""


def parse_pair(value: str) -> list[str]:
    if not isinstance(value, str):
        raise TypeError("value must be a string")
    return [part.strip() for part in value.split(",")]


def parse_key_value(value: str) -> tuple[str, str]:
    parts = parse_pair(value)
    if len(parts) != 2 or not all(parts):
        raise ValueError("expected two non-empty comma-separated values")
    return parts[0], parts[1]
