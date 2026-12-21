"""Tests for Stage C: Project Time Machine (selective rewind + conflict guard) & Parallel Reality Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from agent_cli.core.loop import AgentLoop
from agent_cli.core.reality_engine import RealityEngine, RealityOption
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.storage.checkpoints import CheckpointConflictError, CheckpointManager


def test_selective_rewind_and_post_checkpoint_conflict_protection(tmp_path: Path) -> None:
    ui_file = tmp_path / "dashboard.py"
    db_file = tmp_path / "database.py"
    ui_file.write_text("ui = 'v1'\n", encoding="utf-8")
    db_file.write_text("db = 'v1'\n", encoding="utf-8")

    mgr = CheckpointManager(tmp_path)
    cp = mgr.create_checkpoint("turn-1", [ui_file, db_file], task_id="build-app", requirements=["REQ-001"])

    ui_file.write_text("ui = 'v2'\n", encoding="utf-8")
    db_file.write_text("db = 'v2'\n", encoding="utf-8")
    mgr.finalize_checkpoint(cp.id, verification_results=["ok"])

    # Selective rewind: keep dashboard.py, undo database.py
    restored = mgr.rewind_checkpoint(cp.id, only_paths=["database.py"])
    assert restored == ["database.py"]
    assert db_file.read_text(encoding="utf-8") == "db = 'v1'\n"
    assert ui_file.read_text(encoding="utf-8") == "ui = 'v2'\n"

    # Simulate manual user edit on dashboard.py after checkpoint -> conflict detected!
    ui_file.write_text("ui = 'user-custom-edit'\n", encoding="utf-8")
    with pytest.raises(CheckpointConflictError) as exc_info:
        mgr.rewind_checkpoint(cp.id, only_paths=["dashboard.py"])
    assert "dashboard.py" in exc_info.value.conflicts
    assert ui_file.read_text(encoding="utf-8") == "ui = 'user-custom-edit'\n"

    # Explicit force=True overwrites after confirmation
    mgr.rewind_checkpoint(cp.id, only_paths=["dashboard.py"], force=True)
    assert ui_file.read_text(encoding="utf-8") == "ui = 'v1'\n"


@pytest.mark.asyncio
async def test_e2e_agent_loop_natural_language_time_machine(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("v = 1\n", encoding="utf-8")

    responses = [
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "app.py", "old_text": "v = 1", "new_text": "v = 2"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Updated v."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))

    # Run edit
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    res = await loop.run("Set v = 2", stream_tokens=False)
    assert res.status == "done"
    assert "v = 2" in target.read_text(encoding="utf-8")

    # Show what changed
    diff_res = await loop.run("Show what changed", stream_tokens=False)
    assert "-v = 1" in diff_res.final_response
    assert "+v = 2" in diff_res.final_response

    # Undo without approval callback -> pauses for confirmation, does NOT overwrite!
    no_confirm_res = await loop.run("Undo the last task", stream_tokens=False)
    assert no_confirm_res.status == "needs_user"
    assert "Confirmation required" in no_confirm_res.final_response
    assert "v = 2" in target.read_text(encoding="utf-8")

    # Undo with explicit approval -> restores v = 1
    loop.approval_callback = lambda tc: True
    undo_res = await loop.run("Undo the last task", stream_tokens=False)
    assert undo_res.status == "done"
    assert target.read_text(encoding="utf-8") == "v = 1\n"


@pytest.mark.asyncio
async def test_parallel_reality_engine_isolated_and_gated_adoption(tmp_path: Path) -> None:
    (tmp_path / "cache.py").write_text("def get_val():\n    return 0\n", encoding="utf-8")
    (tmp_path / "test_cache.py").write_text("from cache import get_val\n\ndef test_ok():\n    assert get_val() == 42\n", encoding="utf-8")

    # Reality A produces wrong value (1), Reality B produces passing value (42)
    scripts = [
        # Reality A
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "ca",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "cache.py", "old_text": "return 0", "new_text": "return 1"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Reality A done."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        },
        # Reality B
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "cb",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "cache.py", "old_text": "return 0", "new_text": "return 42"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Reality B done."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = scripts[min(idx, len(scripts) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    engine = RealityEngine(router=router, workspace_root=tmp_path)

    py = sys.executable
    test_cmd = f"& '{py}' -m pytest test_cache.py -q" if sys.platform == "win32" else f'"{py}" -m pytest test_cache.py -q'
    report = await engine.evaluate(
        [
            RealityOption(id="A", label="In-memory stub", prompt="Implement A"),
            RealityOption(id="B", label="Passing impl", prompt="Implement B"),
        ],
        test_command=test_cmd,
    )

    # Original workspace MUST remain untouched during experimentation!
    assert "return 0" in (tmp_path / "cache.py").read_text(encoding="utf-8")
    assert report.recommended_id == "B"

    by_id = {o.id: o for o in report.outcomes}
    assert by_id["A"].tests_passed is False
    assert by_id["B"].tests_passed is True

    # Adopting without approval raises PermissionError
    with pytest.raises(PermissionError):
        engine.adopt(by_id["B"], approved=False)

    # Adopting with approval updates real workspace & creates checkpoint
    applied = engine.adopt(by_id["B"], approved=True)
    assert applied == ["cache.py"]
    assert "return 42" in (tmp_path / "cache.py").read_text(encoding="utf-8")
