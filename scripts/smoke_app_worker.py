#!/usr/bin/env python3
"""Exercise the JSON-lines app worker with one local, fictional-voice rewrite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "bin" / "python"


def main() -> int:
    if not PYTHON.exists():
        raise SystemExit(f"Python environment not found: {PYTHON}")
    with tempfile.TemporaryDirectory(prefix="voicebench-smoke-") as support_dir:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT / "src")
        environment["VOICEBENCH_ROOT"] = str(ROOT)
        environment["VOICEBENCH_APP_SUPPORT"] = support_dir
        process = subprocess.Popen(
            [str(PYTHON), "-m", "voicebench.local_worker"],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        try:
            assert process.stdout is not None
            startup_events = []
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"Worker exited during startup: {startup_events}")
                event = json.loads(line)
                if event.get("type") == "ready":
                    ready = event
                    break
                startup_events.append(event)
                if event.get("type") == "worker_error":
                    raise RuntimeError(f"Worker failed during startup: {event.get('message')}")
            if ready.get("type") != "ready" or not ready.get("local_only") or ready.get("api_version") != "1.0.0":
                raise RuntimeError(f"Worker did not report local readiness: {ready}")

            request = {
                "schema_version": "1.0.0",
                "api_version": "1.0.0",
                "type": "rewrite",
                "request_id": 4001,
                "scope": "Fictional voice",
                "attested": True,
                "intensity": "Light",
                "minimal_edit": False,
                "profile_text": (
                    "The porch light clicked on before supper. I left the old chair by the window.\n"
                    "--- SAMPLE ---\n"
                    "Rain came through before noon, so we moved the books inside. The room was quiet again.\n"
                    "--- SAMPLE ---\n"
                    "I make a small list when the week gets busy. It helps me remember what matters."
                ),
                "source_text": "The garden opens at nine on Saturday. Visitors should bring water, and the gate closes at noon.",
            }
            assert process.stdin is not None
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()

            events = []
            response = None
            while response is None:
                event = json.loads(process.stdout.readline())
                events.append(event)
                if event.get("type") == "response":
                    response = event
            if not response.get("ok"):
                raise RuntimeError(f"Local rewrite failed: {response.get('error_message')}")
            if not response.get("output", "").strip():
                raise RuntimeError("Local rewrite returned an empty output.")
            if response.get("model_revision") != "8b403126fc14f14cfc99bb4cfa72ecbc129ea677":
                raise RuntimeError("Worker returned an unexpected model revision.")
            if response.get("api_version") != "1.0.0" or response.get("schema_version") != "1.0.0":
                raise RuntimeError("Worker returned an unsupported contract version.")
            report = response.get("verification_report")
            status = response.get("output_status")
            if not isinstance(report, dict) or status not in {"FLAGGED", "UNVERIFIED"}:
                raise RuntimeError("Worker returned a missing or falsely verified status.")
            if (
                report.get("status") != status
                or report.get("independent") is not ready.get("independent_verifier_ready", False)
                or report.get("red_team_gate_passed") is not False
            ):
                raise RuntimeError("Worker verification report does not truthfully describe its checks.")
            if response.get("verification_call_count", 0) < response.get("chunk_count", 0):
                raise RuntimeError("Worker did not run the same-model review for every generated section.")
            if response.get("model_call_count") != (
                response.get("rewrite_call_count", 0)
                + response.get("verification_call_count", 0)
            ):
                raise RuntimeError("Worker model call accounting is inconsistent.")
            nli_check = next(
                (check for check in report.get("checks", []) if check.get("check_id") == "independent_meaning_verifier"),
                None,
            )
            if not isinstance(nli_check, dict):
                raise RuntimeError("Worker omitted the independent-verifier status check.")
            if ready.get("independent_verifier_ready"):
                if nli_check.get("status") not in {"passed", "flagged"}:
                    raise RuntimeError("Worker reported an available NLI verifier without running it.")
                if "+nli_v1+" not in report.get("verifier_version", ""):
                    raise RuntimeError("Worker report does not identify the NLI verifier version.")
            elif nli_check.get("status") != "unavailable":
                raise RuntimeError("Worker did not disclose that its independent verifier is unavailable.")
            attestation_file = Path(support_dir) / "consent_attestations.jsonl"
            attestation = json.loads(attestation_file.read_text(encoding="utf-8").strip())
            if attestation.get("scope") != "Fictional voice" or attestation.get("proof_verified") is not False:
                raise RuntimeError("Consent attestation was not recorded with the expected disclosure.")
            trace_file = Path(support_dir) / "run_traces.jsonl"
            trace = json.loads(trace_file.read_text(encoding="utf-8").strip().splitlines()[-1])
            if trace.get("run_id") != response.get("run_id") or trace.get("seed") != response.get("seed"):
                raise RuntimeError("Reproducibility trace does not match the response.")
            for trace_key, response_key in (
                ("model_call_count", "model_call_count"),
                ("rewrite_call_count", "rewrite_call_count"),
                ("verification_call_count", "verification_call_count"),
                ("prompt_token_count", "prompt_token_total"),
                ("output_token_count", "output_token_count"),
                ("verification_output_token_count", "verification_output_token_count"),
            ):
                if trace.get(trace_key) != response.get(response_key):
                    raise RuntimeError(f"Reproducibility trace field {trace_key} does not match the response.")
            trace_text = trace_file.read_text(encoding="utf-8")
            if any(value in trace_text for value in [request["source_text"], "The porch light", response["output"]]):
                raise RuntimeError("Run trace contains user writing or generated output.")
            summary = {
                "status": "passed",
                "worker_ready": ready["type"],
                "startup_stages": [event.get("stage") for event in startup_events if event.get("type") == "worker_status"],
                "response_ok": response["ok"],
                "chunk_count": response["chunk_count"],
                "model_call_count": response["model_call_count"],
                "rewrite_call_count": response["rewrite_call_count"],
                "verification_call_count": response["verification_call_count"],
                "independent_verifier_ready": ready.get("independent_verifier_ready", False),
                "independent_verifier_status": nli_check.get("status"),
                "independent_verifier_details": nli_check.get("details"),
                "output_status": status,
                "meaning_issue_count": len(report.get("issues", [])),
                "targeted_repair": next(
                    (check for check in report.get("checks", []) if check.get("check_id") == "targeted_sentence_repair"),
                    None,
                ),
                "issues": [
                    {
                        "severity": issue.get("severity"),
                        "category": issue.get("category"),
                        "source_evidence": issue.get("source_evidence"),
                        "rewrite_evidence": issue.get("rewrite_evidence"),
                        "explanation": issue.get("explanation"),
                    }
                    for issue in report.get("issues", [])
                ],
                "synthetic_rewrite": response["output"],
                "output_token_count": response["output_token_count"],
                "latency_seconds": response["latency_seconds"],
                "cap_hit_count": response["cap_hit_count"],
                "progress_events": sum(event.get("type") == "progress" for event in events),
                "attestation_recorded": True,
                "trace_recorded": True,
                "trace_contains_user_text": trace["contains_user_text"],
                "retrieval_count": len(trace.get("retrieval_ids", [])),
                "retrieval_version_recorded": "rhetorical_role_retrieval_v1" in trace["prompt_versions"],
                "generated_text_saved": False,
            }
            print(json.dumps(summary, indent=2))
            return 0
        finally:
            if process.stdin:
                process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    sys.exit(main())
