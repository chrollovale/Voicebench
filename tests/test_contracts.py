from __future__ import annotations

import json
import copy
import subprocess
import unittest
from pathlib import Path
from urllib.parse import urljoin

from scripts.generate_contract_types import validate_contract_versions


ROOT = Path(__file__).resolve().parents[1]


class ContractSchemaTests(unittest.TestCase):
    def test_all_contract_schemas_parse_and_have_strict_top_level_shapes(self) -> None:
        paths = sorted((ROOT / "schemas").glob("*.schema.json"))
        self.assertGreaterEqual(len(paths), 8)
        for path in paths:
            with self.subTest(schema=path.name):
                schema = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(schema["type"], "object")
                self.assertFalse(schema["additionalProperties"])
                self.assertIn("schema_version", schema["required"])

    def test_generated_python_and_rust_types_match_the_schemas(self) -> None:
        result = subprocess.run(
            [str(ROOT / ".venv/bin/python"), "scripts/generate_contract_types.py", "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_local_trace_schema_excludes_writing_content_fields(self) -> None:
        schema = json.loads((ROOT / "schemas/run_trace.schema.json").read_text(encoding="utf-8"))
        self.assertFalse(schema["properties"]["contains_user_text"]["const"])
        self.assertNotIn("source_text", schema["properties"])
        self.assertNotIn("profile_text", schema["properties"])
        self.assertNotIn("output_text", schema["properties"])
        self.assertIn("rewrite_call_count", schema["required"])
        self.assertIn("verification_call_count", schema["required"])
        self.assertIn("verification_output_token_count", schema["required"])
        self.assertEqual(schema["properties"]["seed"]["type"], ["integer", "null"])

    def test_rewrite_result_reuses_the_standalone_verification_report_contract(self) -> None:
        result = json.loads((ROOT / "schemas/rewrite_result.schema.json").read_text(encoding="utf-8"))
        report = json.loads((ROOT / "schemas/verification_report.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(
            urljoin(result["$id"], result["properties"]["verification_report"]["$ref"]),
            report["$id"],
        )
        gate = report["allOf"][0]["then"]["properties"]
        required_ids = {
            condition["contains"]["properties"]["check_id"]["const"]
            for condition in gate["checks"]["allOf"]
        }
        self.assertEqual(required_ids, {"independent_meaning_verifier", "red_team_suite"})
        self.assertEqual(gate["checks"]["items"]["properties"]["status"]["const"], "passed")
        self.assertEqual(
            gate["issues"]["not"]["contains"]["properties"]["severity"]["const"],
            "critical",
        )

    def test_successful_result_contract_requires_all_run_and_verifier_metadata(self) -> None:
        result = json.loads((ROOT / "schemas/rewrite_result.schema.json").read_text(encoding="utf-8"))
        success_rule = result["allOf"][0]
        required = set(success_rule["then"]["required"])
        self.assertTrue({
            "run_id", "output", "output_status", "verification_report", "seed",
            "model_revision", "latency_seconds", "attestation_recorded",
        }.issubset(required))
        self.assertEqual(
            success_rule["else"]["required"],
            ["run_id", "error_code", "error_message"],
        )
        for index, status in enumerate(("VERIFIED", "FLAGGED", "UNVERIFIED"), start=1):
            condition = result["allOf"][index]
            self.assertEqual(condition["if"]["properties"]["output_status"]["const"], status)
            self.assertEqual(
                condition["then"]["properties"]["verification_report"]["properties"]["status"]["const"],
                status,
            )

    def test_contract_generator_rejects_schema_version_drift(self) -> None:
        loaded = [
            (path, json.loads(path.read_text(encoding="utf-8")))
            for path in sorted((ROOT / "schemas").glob("*.schema.json"))
        ]
        validate_contract_versions(loaded)
        mismatched = copy.deepcopy(loaded)
        schema = next(schema for path, schema in mismatched if path.name == "content_ledger.schema.json")
        schema["properties"]["schema_version"]["const"] = "2.0.0"
        with self.assertRaisesRegex(ValueError, "share one schema_version"):
            validate_contract_versions(mismatched)


if __name__ == "__main__":
    unittest.main()
