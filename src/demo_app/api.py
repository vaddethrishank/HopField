"""A small integration function connecting parser and formatter."""
from .formatter import normalise_spaces, remove_surrounding_quotes
from .parser import parse_key_value


def process_payload(payload: str) -> dict[str, str]:
    key, value = parse_key_value(payload)
    return {
        "key": normalise_spaces(remove_surrounding_quotes(key)),
        "value": normalise_spaces(remove_surrounding_quotes(value)),
    }
