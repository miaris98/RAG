"""N39: every instruction for a language model is a file with a version, and each trace and run says which one it used."""

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest
from test_phase1_experiment import DOCUMENTS, clean_pipeline, question  # noqa: F401
from test_phase2_agent import READER, call, documents, model, reply, sessions, small_models  # noqa: F401

from app import prompts
from app.agent.graph import execute_rag_pipeline
from app.agent.tool_agent import run_agent
from app.evaluation import experiment, llm_judge
from app.evaluation.report import compare_runs
from app.models import QueryInput
from app.retrieval.prefix_cache import SharedPrefixPromptCache

APP = Path(prompts.__file__).resolve().parents[1]


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_moving_the_prompts_into_files_changed_no_character():
    """The fingerprints were taken before the move. The saved answers and grades were made with these texts."""
    build = SharedPrefixPromptCache().build_prompt
    full = build(["[Doc 1] {a} b", "[Doc 2] c"], "Why {x}?", "web {y}")
    assert (fingerprint(full["full_prompt"]), full["prefix_hash"]) == ("32a1a468dd682276", "e351cadc7a51a93b")
    assert fingerprint(build([], "Why?")["full_prompt"]) == "6bc389961f566c45"
    assert llm_judge.judge_hash() == "55d0f5821fb1fd52"


def test_a_released_version_never_changes():
    """Old runs name their version. If its text could change, nobody would know what they were made with."""
    for name, entry in prompts.versions().items():
        files = {path.name.split(".")[1]: path for path in prompts.FOLDER.glob(f"{name}.*.txt")}
        assert files.keys() == entry["fingerprints"].keys(), name
        assert entry["use"] in files, name
        for version, path in files.items():
            text = path.read_text(encoding="utf-8").removesuffix("\n")
            assert fingerprint(text)[:8] == entry["fingerprints"][version], (
                f"{path.name} was changed. Write the new text into a new version and leave this one as it was."
            )
    names = {path.name.split(".")[0] for path in prompts.FOLDER.glob("*.txt")}
    assert names == prompts.versions().keys()


def test_no_instruction_is_left_in_the_code():
    """Finds long texts that talk to a model. The descriptions of the tools stay next to the tools."""
    left = []
    talks = re.compile(r"\bYou (are|answer|grade|check|must|cannot|have not)\b|Return ONLY|Output ONLY|Rules:|INSTRUCTIONS")
    for path in APP.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        about = {id(n.body[0].value) for n in ast.walk(tree) if getattr(n, "body", None) and isinstance(n.body, list)
                 and isinstance(n.body[0], ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in about:
                if len(node.value) > 60 and talks.search(node.value) and not refuses_a_tool(path, node):
                    left.append((path.name, node.lineno, node.value[:60]))
    assert not left


def refuses_a_tool(path, node):
    """What a tool answers when it refuses is part of the tool, like its description."""
    line = path.read_text(encoding="utf-8").splitlines()[node.lineno - 2:node.lineno + 1]
    return any("ToolError" in part for part in line)


def test_another_version_can_be_chosen_without_a_change_in_the_code(tmp_path, monkeypatch):
    (tmp_path / "greeting.v1.txt").write_text("Hello {name}\n", encoding="utf-8")
    (tmp_path / "greeting.v2.txt").write_text("Good day {name}\n", encoding="utf-8")
    marks = {"v1": fingerprint("Hello {name}")[:8], "v2": fingerprint("Good day {name}")[:8]}
    index = {"greeting": {"use": "v1", "fingerprints": marks}}
    (tmp_path / "versions.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr(prompts, "FOLDER", tmp_path)
    prompts.versions.cache_clear()
    prompts._read.cache_clear()
    try:
        assert prompts.prompt("greeting").fill(name="{x}") == "Hello {x}"
        monkeypatch.setenv("PROMPT_VERSIONS", "greeting=v2")
        assert prompts.prompt("greeting").text == "Good day {name}"
        assert prompts.in_use() == {"greeting": f"v2-{marks['v2']}"}
        for wrong in ("greeting=v3", "greetings=v1", "greeting"):
            monkeypatch.setenv("PROMPT_VERSIONS", wrong)
            with pytest.raises(ValueError, match="PROMPT_VERSIONS"):
                prompts.prompt("greeting")
    finally:
        monkeypatch.undo()
        prompts.versions.cache_clear()
        prompts._read.cache_clear()


def test_the_trace_of_both_ways_names_the_prompts(model, documents):  # noqa: F811
    model(reply("35 days [Doc 1]."), reply("", call("search_documents", query="wiki backups")), reply("35 days [Doc 1]."))
    asked = QueryInput(text="How long are backups of the wiki kept?", user_roles=["public"], enable_semantic_cache=False)
    used = execute_rag_pipeline(asked.model_copy(update={"enable_web_search": False}))["trace"]["prompts"]
    assert used == {"pipeline_answer": prompts.in_use()["pipeline_answer"]}
    used = run_agent(asked.text, READER)["trace"]["prompts"]
    assert used.keys() == {"agent_rules", "agent_reminder", "agent_last_step", "tools"}
    assert used["agent_rules"] == prompts.in_use()["agent_rules"]


def test_a_changed_prompt_is_visible_in_the_report(clean_pipeline):  # noqa: F811
    version = {"name": "a", "description": "x", "env": {}, "ingest": {}, "query": {}}
    a, b = (experiment.run_version(version, [question(901)], DOCUMENTS, answers=False, log=lambda *_: None) for _ in "ab")
    assert a["environment"]["prompts"] == prompts.in_use()
    assert "The prompts differ" not in compare_runs(a, b)
    b["environment"]["prompts"] = {**prompts.in_use(), "agent_rules": "v2-12345678"}
    text = compare_runs(a, b)
    assert "The prompts differ" in text and "agent_rules" in text and "v2-12345678" in text and "judge_support" not in text
    del a["environment"]["prompts"]  # a run from before this change
    assert "did not record its prompts" in compare_runs(a, b)
