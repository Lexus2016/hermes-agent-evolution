"""Tests for pre-execution schema validation in the tool_call dispatch path (#1039)."""
from __future__ import annotations

import json
import os
import sys
from unittest.mock import patch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.deferral import validate_deferred_call_args


def _schema(properties: dict, required: list | None = None) -> dict:
    return {
        "name": "dummy",
        "description": "test tool",
        "parameters": {"type": "object", "properties": properties, "required": required or []},
    }


def _validate(name: str, args: dict, schema: dict | None):
    with patch("tools.registry.registry.get_schema", return_value=schema):
        return validate_deferred_call_args(name, args)


class TestValidateDeferredCallArgs:
    def test_valid_args(self):
        assert _validate("search", {"q": "hello"}, _schema({"q": {"type": "string"}}, ["q"])) is None

    def test_missing_required(self):
        err = _validate("search", {}, _schema({"q": {"type": "string"}}, ["q"]))
        assert err is not None and "q" in err

    def test_wrong_type_string_for_int(self):
        # Coercion converts numeric string "42" -> 42; non-numeric string fails validation.
        err = _validate("calc", {"n": "not-an-int"}, _schema({"n": {"type": "integer"}}, ["n"]))
        assert err is not None and "integer" in err

    def test_wrong_type_int_for_string(self):
        err = _validate("search", {"q": 123}, _schema({"q": {"type": "string"}}, ["q"]))
        assert err is not None and "string" in err

    def test_bool_rejected_for_integer(self):
        err = _validate("calc", {"n": True}, _schema({"n": {"type": "integer"}}, ["n"]))
        assert err is not None and "integer" in err

    def test_bool_accepted_for_boolean(self):
        assert _validate("t", {"flag": True}, _schema({"flag": {"type": "boolean"}}, [])) is None

    def test_number_and_array_object_types(self):
        s = _schema({"x": {"type": "number"}}, ["x"])
        assert _validate("f", {"x": 1}, s) is None
        assert _validate("f", {"x": 1.5}, s) is None
        err = _validate("b", {"items": ["no"]}, _schema({"items": {"type": "array", "items": {"type": "integer"}}}, ["items"]))
        assert err is not None and "integer" in err
        err = _validate("c", {"opts": 42}, _schema({"opts": {"type": "object"}}, ["opts"]))
        assert err is not None and "object" in err

    def test_optional_union_and_no_schema(self):
        s = _schema({"q": {"type": "string"}, "l": {"type": ["integer", "null"]}}, ["q"])
        assert _validate("s", {"q": "hi", "l": None}, s) is None
        su = _schema({"v": {"type": ["string", "integer"]}}, ["v"])
        assert _validate("u", {"v": "text"}, su) is None
        err = _validate("u", {"v": True}, su)
        assert err is not None and "valid" in err
        assert _validate("any", {"x": 1}, None) is None


class TestModelToolsDispatch:
    def test_wrong_type_returns_error_json(self, monkeypatch):
        from model_tools import handle_function_call
        from tools import deferral as ts
        from tools.registry import registry

        tn = "__test_dummy_for_schema_validation"
        schema = {
            "name": tn,
            "description": "test",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        }

        class _E:
            def __init__(self):
                self.name, self.schema, self.check_fn = tn, schema, (lambda *a, **k: True)
                self.toolset, self.emoji, self.max_result_size_chars = "test", "", None
                self.handler = lambda *a, **k: ""
                self.dynamic_schema_overrides = None
                self.compat_args = frozenset()
                self.self_checked_args = frozenset()

        monkeypatch.setattr(registry, "get_entry", lambda n, scope=None: _E() if n == tn else None)
        monkeypatch.setattr(registry, "get_schema", lambda n: schema if n == tn else None)
        monkeypatch.setattr(ts, "is_deferrable_tool_name", lambda n, config=None: n == tn)
        monkeypatch.setattr(ts, "scoped_deferrable_names", lambda td: frozenset({tn}))
        result = handle_function_call(
            function_name="tool_call",
            function_args={"name": tn, "arguments": json.dumps({"n": "not an int"})},
        )
        parsed = json.loads(result)
        assert "error" in parsed
        assert "arguments.n" in parsed["error"] or "Parameter 'n'" in parsed["error"]
