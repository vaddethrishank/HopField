"""A small record-validation stand-in for a database layer."""


def is_valid_record(record: dict) -> bool:
    return isinstance(record, dict) and bool(record.get("id")) and bool(record.get("name"))
