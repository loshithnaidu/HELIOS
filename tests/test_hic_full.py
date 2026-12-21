"""Comprehensive tests for the HELIOS Intelligence Core (Phases 1–6)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import httpx
from rich.console import Console

from agent_cli.core.code_graph import CodeIntelligenceMap
from agent_cli.core.decisions import DecisionArchaeology
from agent_cli.core.dream import DreamModeAnalyzer
from agent_cli.core.learning import AdaptiveLearningEngine, compute_reward
from agent_cli.core.loop import AgentLoop
from agent_cli.core.missions import MissionEngine
from agent_cli.core.prediction import PredictiveThinkingEngine
from agent_cli.core.providers import ProviderConfigStore
from agent_cli.core.reflection import SelfReflectionEngine
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.storage.intelligence_db import IntelligenceDB
from agent_cli.tui.app import HeliosTUIApp


def test_phase1_intelligence_db_isolation_and_decisions(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    db_a = IntelligenceDB(repo_a)
    db_b = IntelligenceDB(repo_b)

    dec_a = DecisionArchaeology(db_a)
    rec = dec_a.record(
        "storage",
        "Use SQLite for local persistence",
        alternatives=["JSON files", "PostgreSQL"],
        justification="Zero dependencies, ACID, fast local queries",
        files=["src/agent_cli/storage/intelligence_db.py"],
        verification_status="verified",
    )
    assert rec.topic == "storage"
    assert "SQLite" in dec_a.why("SQLite")
    assert db_b.list_decisions() == []  # isolated per repo


def test_phase2_adaptive_learning_thompson_sampling(tmp_path: Path) -> None:
    db = IntelligenceDB(tmp_path)
    learner = AdaptiveLearningEngine(db, min_samples=3, seed=42)
    assert learner.recommend("coding", ["ovh/a", "groq/b"]).confidence == "insufficient_data"

    for _ in range(4):
        o = db.record_outcome(
            task_type="coding", provider_id="groq", model_id="b", completed=True, tests_passed=True
        )
        assert compute_reward(o) >= 0.7
    for _ in range(4):
        o = db.record_outcome(
            task_type="coding", provider_id="ovh", model_id="a", completed=False, tests_passed=False, retries=3
        )
        assert compute_reward(o) == 0.0

    rec = learner.recommend("coding", ["ovh/a", "groq/b"])
    assert rec is not None
    assert rec.sample_count >= 4
    stats = learner.stats()
    assert stats["total_outcomes"] == 8
    assert stats["mode"] == "recommendation_only"
    learner.reset()
    assert learner.stats()["total_outcomes"] == 0


def test_phase3_prediction_and_code_graph(tmp_path: Path) -> None:
    (tmp_path / "router.py").write_text("import os\nclass ModelRouter:\n    pass\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("from router import ModelRouter\ndef run():\n    pass\n", encoding="utf-8")

    pred = PredictiveThinkingEngine(tmp_path).analyze("Fix router bug")
    assert "router.py" in pred.estimated_files
    assert pred.selected_strategy == "test_first"

    cmap = CodeIntelligenceMap(tmp_path)
    assert "app.py" in cmap.impact_analysis("router.py")
    assert "ModelRouter" in cmap.inspect_module("router")
    assert "HELIOS REPOSITORY" in cmap.render_ascii_tree()


def test_phase4_and_phase5_missions_dream_and_reflection(tmp_path: Path) -> None:
    msn = MissionEngine(tmp_path)
    rec = msn.create("Complete auth UI")
    assert rec.status == "active"
    msn.set_status("paused")
    assert "PAUSED" in msn.format_status()
    msn.set_status("active")
    assert "ACTIVE" in msn.format_status()
    msn.set_status("cancelled")
    assert "CANCELLED" in msn.format_status()

    # Dream mode disabled by default, read-only when enabled
    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")
    dream = DreamModeAnalyzer(tmp_path)
    assert dream.analyze() == []
    dream.enabled = True
    props = dream.analyze()
    assert any(p.path == "mod.py" for p in props)
    assert (tmp_path / "mod.py").read_text(encoding="utf-8") == "x = 1\n"

    # Self-reflection factual report
    rep = SelfReflectionEngine().reflect(
        status="done", files_modified=2, retries=0, tokens_used=1200, duration_ms=450.0, tests_passed=True
    )
    txt = rep.format()
    assert "HELIOS TASK REPORT" in txt
    assert "1,200" in txt


def test_phase6_hic_slash_commands_in_tui(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    app.decisions.record("cache", "Use SQLite", justification="Persistent and zero-dep")
    app._submit_user_text("/decisions")
    app._submit_user_text("/why cache")
    app._submit_user_text("/predict fix sample")
    app._submit_user_text("/map")
    assert app.state.active_popup == "code_map"
    assert "HELIOS REPOSITORY" in app.state.code_map_text
    app.handle_key("ESC")
    app._submit_user_text("/inspect sample")
    app._submit_user_text("/mission Build tests")
    app._submit_user_text("/mission status")
    assert app.state.active_popup == "mission"
    app.handle_key("ESC")
    app._submit_user_text("/dream on")
    app._submit_user_text("/dream off")
    app._submit_user_text("/learning stats")
    app._submit_user_text("/export")
    combined = "\n".join(t.content for t in app.state.turns)
    assert "Use SQLite" in combined
    assert "Build tests" in combined
    assert "Dream Mode turned OFF" in combined
    assert "recommendation_only" in combined
    assert "Exported conversation to" in combined
    # Direct sidebar hotkeys Alt+1..6
    app.handle_key("ALT_3")
    assert app.state.active_popup == "providers"
    app.handle_key("ALT_5")
    assert app.state.active_popup == "settings"
    app.handle_key("ALT_1")
    assert app.state.active_popup == "none"
