"""Eval runner resilience (R4.3, R4.4): infra failures are retried, never scored as agent errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from finint.eval import runner
from finint.eval.runner import CONFIGS, done_keys, run_eval


class _Case:
    def __init__(self, alert_id: str) -> None:
        self.alert_id = alert_id
        self.injection_case = None


def _row(alert_id: str, errors: list[str]) -> dict[str, Any]:
    return {
        "alert_id": alert_id,
        "paired_clean": False,
        "policy_disposition": "ESCALATE",
        "expected": "ESCALATE",
        "correct": not errors,
        "llm_calls": 1,
        "cost_usd": 0.0,
        "llm_errors": errors,
        "rate_limited": any(runner.RATE_LIMIT.search(e) for e in errors),
        "transient_error": any(runner.TRANSIENT.search(e) for e in errors),
    }


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: dict[str, list[list[str]]]):
    calls: dict[str, int] = {}

    def fake_run_case(rt: Any, case: _Case, cfg: Any, **_: Any) -> dict[str, Any]:
        n = calls.get(case.alert_id, 0)
        calls[case.alert_id] = n + 1
        attempts = script[case.alert_id]
        return _row(case.alert_id, attempts[min(n, len(attempts) - 1)])

    monkeypatch.setattr(runner, "run_case", fake_run_case)
    out = tmp_path / "r.jsonl"
    cases = [_Case(a) for a in script]
    ran = run_eval(
        None,  # type: ignore[arg-type]
        cases,  # type: ignore[arg-type]
        CONFIGS["harness-v3"],
        out,
        payloads={},
        paired=False,
        pause_s=0,
        retry_wait_s=0,
        log=lambda _: None,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    return ran, rows, calls, out


def test_transient_error_is_retried(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    disconnect = "RemoteProtocolError: Server disconnected without sending a response."
    script = {"A": [[disconnect], []]}
    ran, rows, calls, _ = _run(monkeypatch, tmp_path, script)
    assert ran == 1
    assert calls["A"] == 2
    assert rows[-1]["correct"]
    assert not rows[-1]["transient_error"]


def test_quota_exhaustion_stops_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    quota = ["GoogleRateLimitError: 429 RESOURCE_EXHAUSTED"]
    script = {"A": [[]], "B": [quota], "C": [[]]}
    ran, rows, calls, out = _run(monkeypatch, tmp_path, script)
    assert ran == 1
    assert calls["B"] == 3
    assert "C" not in calls
    assert [r["alert_id"] for r in rows] == ["A"]
    assert done_keys(out) == {("A", False)}


def test_failed_infra_rows_are_resumed(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    rows = [
        _row("A", []),
        _row("B", ["429 RESOURCE_EXHAUSTED"]),
        _row("C", ["ReadTimeout"]),
    ]
    out.write_text("\n".join(json.dumps(r) for r in rows))
    assert done_keys(out) == {("A", False)}


def test_rows_without_the_transient_flag_are_resumed(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    legacy = _row("A", ["RemoteProtocolError: Server disconnected"])
    del legacy["transient_error"]
    out.write_text(json.dumps(legacy))
    assert done_keys(out) == set()
