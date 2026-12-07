"""Runnable, passing demo tests whose node IDs are listed in data/demo/tests.csv."""
from demo_app.api import process_payload
from demo_app.auth import authenticate
from demo_app.database import is_valid_record
from demo_app.formatter import normalise_spaces, remove_surrounding_quotes
from demo_app.parser import parse_key_value, parse_pair


def test_parser_smoke():
    assert parse_pair("alpha,beta") == ["alpha", "beta"]


def test_parser_edge_case():
    assert parse_key_value(" name , value ") == ("name", "value")


def test_formatter_quotes():
    assert remove_surrounding_quotes('"hello"') == "hello"


def test_formatter_spaces():
    assert normalise_spaces("hello    world") == "hello world"


def test_database_validation():
    assert is_valid_record({"id": 1, "name": "example"})
    assert not is_valid_record({"id": 1})


def test_authentication():
    assert authenticate("student", "demo-password")
    assert not authenticate("student", "wrong")


def test_api_integration():
    assert process_payload(' name , "value here" ') == {
        "key": "name", "value": "value here"
    }


def test_full_workflow():
    parsed = process_payload(' customer , "Ada Lovelace" ')
    record = {"id": 10, "name": parsed["value"]}
    assert is_valid_record(record)
