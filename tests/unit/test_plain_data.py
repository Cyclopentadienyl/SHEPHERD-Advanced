"""
The strict parse of a small JSON record, and the duplicate-key rule it shares.
==============================================================================
`src.config.plain_data.strict_json` (2026-12-01, the package format,
`docs/working/packages/SPEC.md` A.4 step 4): a package's record comes from a drive
nobody here wrote, so its bytes are parsed strictly, and every refusal says where and
why, never the value. `refuse_duplicate_keys` moved here unchanged from the cohort
registry, which reads its case sources with it, so both readers share one rule.

Module: tests/unit/test_plain_data.py
"""
from __future__ import annotations

import json

import pytest

from src.config import plain_data
from src.config.plain_data import DuplicateKey, NotPlainData, refuse_duplicate_keys, strict_json

NAME = "the package record"


def _refused(data: bytes, **bounds) -> NotPlainData:
    with pytest.raises(NotPlainData) as caught:
        strict_json(data, NAME, **bounds)
    return caught.value


def test_a_record_is_its_parsed_value():
    record = {"format": "shepherd-package/1", "files": [{"path": "a", "size": 1}],
              "model": None, "dirty": False, "name": "démo 病"}
    assert strict_json(json.dumps(record).encode(), NAME) == record
    assert strict_json(json.dumps(record, ensure_ascii=False).encode("utf-8"), NAME) == record


def test_bytes_that_are_not_utf_8_are_refused_never_replaced():
    refused = _refused(b'{"name": "d\xffmo"}')
    assert str(refused) == f"{NAME} is not UTF-8: byte 11 does not decode"


def test_a_byte_order_mark_is_refused():
    refused = _refused(b'\xef\xbb\xbf{"name": "demo"}')
    assert str(refused).startswith(f"{NAME} is not JSON: Unexpected UTF-8 BOM")


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_refused(token):
    refused = _refused(f'{{"size": {token}}}'.encode())
    assert str(refused) == f"{NAME} holds {token}, not a finite number"


def test_a_number_too_large_for_a_float_is_refused_naming_its_place():
    refused = _refused(b'{"files": [{"size": 1e999}]}')
    assert refused.steps == ("files", 0, "size") and refused.why == "is not a finite number"


@pytest.mark.parametrize("data", [b'{"a": 1, "a": 2}', b'{"b": [{"a": 1, "a": 1}]}'])
def test_a_key_stated_twice_is_refusal_of_its_own_kind(data):
    """Not `NotPlainData`: the file is plain data that says two things, and a caller words
    it apart ("its record states a key twice") by its type, `DuplicateKey`, never by
    `ValueError` alone, which the parser raises for other things too."""
    with pytest.raises(DuplicateKey) as caught:
        strict_json(data, NAME)
    assert not isinstance(caught.value, NotPlainData)
    assert str(caught.value) == "a JSON object states the key 'a' twice"


@pytest.mark.parametrize("digits", [4_301, 5_001])
def test_a_whole_number_too_long_to_read_is_not_plain_data_and_not_a_key_twice(digits):
    """2026-12-01 (review PK-P1-R1): past the interpreter's 4,300 digits the parser raises
    a plain `ValueError` of its own, which was let through and worded by the package
    record's reader as a key stated twice. It is refused here as what it is, never
    echoed."""
    refused = _refused(b'{"files": [{"size": 1' + b"0" * (digits - 1) + b"}]}")
    assert not isinstance(refused, DuplicateKey)
    assert str(refused) == f"{NAME} holds a number too long to read"
    assert "0000" not in str(refused)


def test_a_whole_number_of_4_300_digits_is_read():
    assert strict_json(b"[1" + b"0" * 4_299 + b"]", NAME) == [10 ** 4_299]


def test_any_other_error_of_the_parser_is_not_plain_data(monkeypatch):
    """A caller words a refusal by its type, so no other `ValueError` leaves the parse."""
    def parser_error(*args, **kwargs):
        raise ValueError("a parser error with no type of its own")

    monkeypatch.setattr(plain_data.json, "loads", parser_error)
    refused = _refused(b"{}")
    assert not isinstance(refused, DuplicateKey)
    assert str(refused) == f"{NAME} is not JSON this reader reads"


def test_a_lone_surrogate_is_refused_naming_its_field_never_echoed():
    refused = _refused(b'{"workspace": {"name": "de\\ud800mo"}}')
    assert str(refused) == (f"{NAME}.workspace.name is not text: character 2 is a lone "
                            "surrogate")
    assert "\ud800" not in str(refused) and "\\ud800" not in str(refused)


@pytest.mark.parametrize("levels", [9, 1_000, 10_000])
def test_nesting_too_deep_is_refused_and_no_recursion_error_escapes(levels):
    refused = _refused(b"[" * levels + b"]" * levels)
    assert refused.why == "nests deeper than 8 levels"


def test_the_bounds_are_the_callers():
    assert strict_json(b"[" * 8 + b"]" * 8, NAME) == [[[[[[[[]]]]]]]]
    assert _refused(b"[" * 4 + b"]" * 4, depth=3).why == "nests deeper than 3 levels"
    assert strict_json(b"[1, 2, 3]", NAME, values=4) == [1, 2, 3]
    assert _refused(b"[1, 2, 3, 4]", values=4).why == "holds more than 4 values"


def test_text_that_is_not_json_is_refused_without_its_value():
    refused = _refused(b'{"name": secret}')
    assert str(refused) == f"{NAME} is not JSON: Expecting value at line 1, column 10"


def test_the_cohort_registry_reads_with_the_one_duplicate_key_rule():
    """Moved unchanged (2026-12-01): one function, no copy left behind."""
    from src.evaluation import cohort_registry

    assert cohort_registry.refuse_duplicate_keys is refuse_duplicate_keys
    assert not hasattr(cohort_registry, "_refuse_duplicate_keys")
    assert refuse_duplicate_keys([("a", 1), ("b", 2)]) == {"a": 1, "b": 2}
    assert plain_data.__all__.count("strict_json") == 1
