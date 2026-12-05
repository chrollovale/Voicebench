#!/usr/bin/env python3
"""Generate Python and Rust contract types from the checked-in JSON Schemas.

The generator builds shared structural types from the object/enum/ref subset used
by Voicebench. Numeric/string constraints and JSON Schema conditionals stay in
the schema and are enforced by request validation or the Rust output gate.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "schemas"
SCHEMAS = sorted(SCHEMA_DIR.glob("*.schema.json"))
PY_OUT = ROOT / "src" / "voicebench" / "contracts.py"
RS_OUT = ROOT / "app" / "src" / "generated_contracts.rs"


def pascal(value: str) -> str:
    parts = re.findall(r"[A-Za-z0-9]+", value)
    normalized = [part[:1].upper() + (part[1:].lower() if part.isupper() else part[1:]) for part in parts]
    return "".join(normalized) or "Contract"


def snake(value: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def rust_ident(value: str) -> str:
    return f"r#{value}" if value in {"type", "match", "ref", "loop", "move", "mod", "self", "Self"} else value


class Generator:
    def __init__(self, title: str, schema: dict[str, Any], schemas_by_id: dict[str, dict[str, Any]]) -> None:
        self.title = pascal(title)
        self.schema = schema
        self.schemas_by_id = schemas_by_id
        self.rust_defs: list[str] = []
        self.py_defs: list[str] = []
        self.emitted: set[str] = set()

    def ref_name(self, ref: str) -> str:
        if ref.startswith("#/$defs/"):
            return self.title + pascal(ref.rsplit("/", 1)[1])
        target = self.schemas_by_id.get(urljoin(self.schema.get("$id", ""), ref))
        if target is None:
            raise ValueError(f"Unsupported external schema reference: {ref}")
        return pascal(target["title"])

    def external_rust_type(self, ref: str) -> str:
        target = self.schemas_by_id.get(urljoin(self.schema.get("$id", ""), ref))
        if target is None:
            raise ValueError(f"Unsupported external schema reference: {ref}")
        title = pascal(target["title"])
        return f"super::{snake(target['title'])}::{title}"

    def rust_type(self, schema: dict[str, Any], name: str) -> str:
        if "$ref" in schema:
            ref = schema["$ref"]
            return self.ref_name(ref) if ref.startswith("#/") else self.external_rust_type(ref)
        types = schema.get("type")
        nullable = isinstance(types, list) and "null" in types
        if isinstance(types, list):
            non_null = [value for value in types if value != "null"]
            if len(non_null) != 1:
                raise ValueError(f"Unsupported union at {name}: {types}")
            schema = {**schema, "type": non_null[0]}
        if "enum" in schema:
            type_name = self.title + pascal(name)
            self.emit_enum(type_name, schema["enum"])
            return f"Option<{type_name}>" if nullable else type_name
        kind = schema.get("type")
        if kind == "object":
            if "properties" not in schema:
                return "serde_json::Value"
            type_name = self.title + pascal(name)
            self.emit_object(type_name, schema)
            return f"Option<{type_name}>" if nullable else type_name
        if kind == "array":
            item = self.rust_type(schema.get("items", {}), name + "Item")
            base = f"Vec<{item}>"
            return f"Option<{base}>" if nullable else base
        scalar = {"string": "String", "integer": "i64", "number": "f64", "boolean": "bool"}.get(kind)
        if scalar is None:
            if schema.get("const") is not None:
                scalar = {str: "String", bool: "bool", int: "i64", float: "f64"}.get(type(schema["const"]))
            if scalar is None:
                raise ValueError(f"Unsupported schema type at {name}: {schema}")
        return f"Option<{scalar}>" if nullable else scalar

    def py_type(self, schema: dict[str, Any], name: str) -> str:
        if "$ref" in schema:
            return self.ref_name(schema["$ref"])
        types = schema.get("type")
        nullable = isinstance(types, list) and "null" in types
        if isinstance(types, list):
            non_null = [value for value in types if value != "null"]
            if len(non_null) != 1:
                raise ValueError(f"Unsupported union at {name}: {types}")
            schema = {**schema, "type": non_null[0]}
        if "enum" in schema:
            base = f"Literal[{', '.join(repr(v) for v in schema['enum'])}]"
            return f"{base} | None" if nullable else base
        kind = schema.get("type")
        if kind == "object":
            if "properties" not in schema:
                return "dict[str, Any]"
            type_name = self.title + pascal(name)
            self.emit_object(type_name, schema)
            return f"{type_name} | None" if nullable else type_name
        if kind == "array":
            item = self.py_type(schema.get("items", {}), name + "Item")
            base = f"list[{item}]"
            return f"{base} | None" if nullable else base
        scalar = {"string": "str", "integer": "int", "number": "float", "boolean": "bool"}.get(kind)
        if scalar is None:
            if schema.get("const") is not None:
                scalar = {str: "str", bool: "bool", int: "int", float: "float"}.get(type(schema["const"]))
            if scalar is None:
                raise ValueError(f"Unsupported schema type at {name}: {schema}")
        return f"{scalar} | None" if nullable else scalar

    def emit_enum(self, name: str, values: list[Any]) -> None:
        if name in self.emitted:
            return
        if not values or any(not isinstance(value, str) for value in values):
            raise ValueError(f"Only non-empty string enums are supported: {name}")
        self.emitted.add(name)
        variants = []
        py_values = []
        seen: set[str] = set()
        for value in values:
            variant = pascal(value)
            if variant in seen:
                raise ValueError(f"Enum normalization collision in {name}: {variant}")
            seen.add(variant)
            variants.append(f'    #[serde(rename = {json.dumps(value)})]\n    {variant},')
            py_values.append(repr(value))
        self.rust_defs.append(
            f"#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]\n"
            f"pub enum {name} {{\n" + "\n".join(variants) + "\n}"
        )
        self.py_defs.append(f"{name} = Literal[{', '.join(py_values)}]")

    def emit_alias(self, name: str, schema: dict[str, Any]) -> None:
        if name in self.emitted:
            return
        self.emitted.add(name)
        self.rust_defs.append(f"pub type {name} = {self.rust_type(schema, name + 'Value')};")
        self.py_defs.append(f"{name} = {self.py_type(schema, name + 'Value')}")

    def emit_object(self, name: str, schema: dict[str, Any]) -> None:
        if name in self.emitted:
            return
        self.emitted.add(name)
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        rust_fields = []
        py_fields = []
        local_name = name[len(self.title):] if name.startswith(self.title) else name
        for field, field_schema in properties.items():
            field_name = local_name + pascal(field)
            rust_type = self.rust_type(field_schema, field_name)
            py_type = self.py_type(field_schema, field_name)
            nullable = isinstance(field_schema.get("type"), list) and "null" in field_schema.get("type", [])
            optional = field not in required
            if optional:
                if not nullable:
                    rust_type = f"Option<{rust_type}>"
                py_type = f"NotRequired[{py_type}]"
            serde_default = ", default" if optional or nullable else ""
            rust_fields.append(f'    #[serde(rename = {json.dumps(field)}{serde_default})]\n    pub {rust_ident(field)}: {rust_type},')
            py_fields.append(f"    {field}: {py_type}")
        self.rust_defs.append(
            f"#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]\n"
            f"#[serde(deny_unknown_fields)]\n"
            f"pub struct {name} {{\n" + "\n".join(rust_fields) + "\n}"
        )
        self.py_defs.append(f"class {name}(TypedDict):\n" + ("\n".join(py_fields) if py_fields else "    pass"))

    def generate(self) -> tuple[str, str]:
        for definition, definition_schema in self.schema.get("$defs", {}).items():
            name = self.title + pascal(definition)
            if "enum" in definition_schema:
                self.emit_enum(name, definition_schema["enum"])
            elif definition_schema.get("type") == "object":
                self.emit_object(name, definition_schema)
            else:
                self.emit_alias(name, definition_schema)
        root_name = self.title
        self.emit_object(root_name, self.schema)
        py = "\n\n".join(self.py_defs)
        rust = "\n\n".join(self.rust_defs)
        return py, rust


def validate_contract_versions(loaded: list[tuple[Path, dict[str, Any]]]) -> None:
    versions = {
        schema.get("properties", {}).get("schema_version", {}).get("const")
        for _, schema in loaded
    }
    if len(versions) != 1 or None in versions:
        raise ValueError(f"All Voicebench schemas must share one schema_version; found {versions}")
    api_versions = {
        schema.get("properties", {}).get("api_version", {}).get("const")
        for _, schema in loaded
        if "api_version" in schema.get("properties", {})
    }
    if len(api_versions) != 1 or None in api_versions:
        raise ValueError(f"Request and result schemas must share one api_version; found {api_versions}")


def render() -> tuple[str, str]:
    python_modules: list[str] = []
    rust_modules: list[str] = []
    loaded = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in SCHEMAS]
    validate_contract_versions(loaded)
    schemas_by_id = {schema["$id"]: schema for _, schema in loaded if "$id" in schema}
    for path, schema in loaded:
        generator = Generator(schema["title"], schema, schemas_by_id)
        py, rs = generator.generate()
        python_modules.append(py)
        rust_modules.append(f"pub mod {snake(schema['title'])} {{\n    use serde;\n    #[allow(unused_imports)]\n    use serde_json;\n" + "\n".join("    " + line if line else "" for line in rs.splitlines()) + "\n}")
    version_schema = json.loads((SCHEMA_DIR / "rewrite_request.schema.json").read_text(encoding="utf-8"))
    schema_version = version_schema["properties"]["schema_version"]["const"]
    api_version = version_schema["properties"]["api_version"]["const"]
    max_profile_chars = version_schema["properties"]["profile_text"]["maxLength"]
    max_source_chars = version_schema["properties"]["source_text"]["maxLength"]
    max_sample_chars = version_schema["properties"]["profile_text"]["x-maxSampleCharacters"]
    python = (
        "# Generated by scripts/generate_contract_types.py; do not edit.\n"
        "from __future__ import annotations\n\n"
        "from typing import Any, Literal, NotRequired, TypedDict\n\n\n"
        f"SCHEMA_VERSION = {schema_version!r}\nAPI_VERSION = {api_version!r}\n"
        f"MAX_PROFILE_CHARS = {max_profile_chars}\nMAX_SOURCE_CHARS = {max_source_chars}\n"
        f"MAX_PROFILE_SAMPLE_CHARS = {max_sample_chars}\n\n\n"
        + "\n\n\n".join(python_modules)
        + "\n"
    )
    rust = (
        "// Generated by scripts/generate_contract_types.py; do not edit.\n"
        "#![allow(dead_code)]\n\n"
        f"pub const SCHEMA_VERSION: &str = {json.dumps(schema_version)};\n"
        f"pub const API_VERSION: &str = {json.dumps(api_version)};\n\n"
        f"pub const MAX_PROFILE_CHARS: usize = {max_profile_chars};\n"
        f"pub const MAX_SOURCE_CHARS: usize = {max_source_chars};\n"
        f"pub const MAX_PROFILE_SAMPLE_CHARS: usize = {max_sample_chars};\n\n"
        + "\n\n".join(rust_modules)
        + "\n"
    )
    return python, rust


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if generated files are stale")
    args = parser.parse_args()
    python_contents, rust_contents = render()
    generated = [(PY_OUT, python_contents), (RS_OUT, rust_contents)]
    stale = []
    for path, contents in generated:
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != contents:
                stale.append(path.relative_to(ROOT).as_posix())
        else:
            path.write_text(contents, encoding="utf-8")
    if stale:
        print("Generated contract types are stale: " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
