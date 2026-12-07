"""Tiny formatting functions for the demo test suite."""


def remove_surrounding_quotes(value: str) -> str:
    return value.strip().strip('"').strip("'")


def normalise_spaces(value: str) -> str:
    return " ".join(value.split())
