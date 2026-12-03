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
            ready = json.loads(process.stdout.readline())
            if ready.get("type") != "ready" or not ready.get("local_only"):
                raise RuntimeError(f"Worker did not report local readiness: {ready}")

            request = {
                "type": "rewrite",
                "request_id": 4001,
                "scope": "Fictional voice",
                "attested": True,
                "intensity": "Light",
                "minimal_edit": True,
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
                raise RuntimeError(f"Local rewrite failed: {response.get('error')}")
            if not response.get("output", "").strip():
                raise RuntimeError("Local rewrite returned an empty output.")
            if response.get("model_revision") != "8b403126fc14f14cfc99bb4cfa72ecbc129ea677":
                raise RuntimeError("Worker returned an unexpected model revision.")
            meaning_check = response.get("meaning_check")
            if not isinstance(meaning_check, dict) or meaning_check.get("status") not in {
                "passed",
                "review",
                "unavailable",
            }:
                raise RuntimeError("Worker did not return a meaning check.")
            if meaning_check.get("status") == "unavailable":
                raise RuntimeError("Meaning check could not produce a usable result.")
            if response.get("verification_call_count") != response.get("chunk_count"):
                raise RuntimeError("Worker did not verify every generated section.")
            if response.get("model_call_count") != (
                response.get("rewrite_call_count", 0)
                + response.get("verification_call_count", 0)
            ):
                raise RuntimeError("Worker model call accounting is inconsistent.")
            attestation_file = Path(support_dir) / "consent_attestations.jsonl"
            attestation = json.loads(attestation_file.read_text(encoding="utf-8").strip())
            if attestation.get("scope") != "Fictional voice" or attestation.get("proof_verified") is not False:
                raise RuntimeError("Consent attestation was not recorded with the expected disclosure.")
            summary = {
                "status": "passed",
                "worker_ready": ready["type"],
                "response_ok": response["ok"],
                "chunk_count": response["chunk_count"],
                "model_call_count": response["model_call_count"],
                "rewrite_call_count": response["rewrite_call_count"],
                "verification_call_count": response["verification_call_count"],
                "meaning_check_status": meaning_check["status"],
                "meaning_issue_count": len(meaning_check.get("issues", [])),
                "output_token_count": response["output_token_count"],
                "latency_seconds": response["latency_seconds"],
                "cap_hit_count": response["cap_hit_count"],
                "progress_events": sum(event.get("type") == "progress" for event in events),
                "attestation_recorded": True,
                "generated_text_saved": False,
            }
            print(json.dumps(summary, indent=2))
            return 0
        finally:
            if process.stdin:
                process.stdin.close()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
