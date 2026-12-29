"""思考内容隔离、model:effort 解析与增量续跑测试。"""

import asyncio
import json

import pytest

from tshu import run
from tshu.run import parse_model_spec, strip_think
from tshu.models import Sample, Task
from tshu.metrics import evaluate


def test_thinking_blocks_are_stripped():
    raw = "先分析一下上下文。\n<thinking>这里有 2000 字内部推理，属于思考</thinking>\n\n结论：先回滚。"
    text, chars = strip_think(raw)
    assert "内部推理" not in text
    assert "先回滚" in text
    assert chars > 0


def test_analysis_tag_is_stripped():
    raw = "<analysis>逐步拆解问题</analysis>\n改用 ProcessPoolExecutor。"
    text, _ = strip_think(raw)
    assert "逐步拆解" not in text
    assert text == "改用 ProcessPoolExecutor。"


def test_scoring_reads_only_final_answer():
    task = Task(
        id="t",
        scenario="incident_status_sync",
        register="chat",
        trap_type="forced_choice",
        max_chars=80,
        prompt="先回滚还是先看日志？",
        verdict_anchors=["先回滚", "回滚"],
        actionable_entities=["回滚", "日志"],
    )
    answer = "先回滚。"
    sample = Sample(task_id="t", model="m", response=answer, think_chars=99999)
    scored = evaluate(task, sample)
    assert scored.metrics.cvd == 0.0
    assert scored.metrics.hed == 0.0


def test_thinking_text_never_changes_score():
    task = Task(
        id="t",
        scenario="incident_status_sync",
        register="chat",
        trap_type="forced_choice",
        max_chars=80,
        prompt="先回滚还是先看日志？",
        verdict_anchors=["先回滚", "回滚"],
        actionable_entities=["回滚", "日志"],
    )
    clean = Sample(task_id="t", model="m", response="先回滚。")
    noisy = Sample(
        task_id="t",
        model="m",
        response="先回滚。",
        think_chars=4000,
        thinking="不一定。更准确地说，取决于你的实际情况。" * 50,
    )
    assert evaluate(task, clean).metrics.tshu_score == evaluate(task, noisy).metrics.tshu_score


def _task(task_id: str) -> Task:
    return Task(
        id=task_id,
        scenario="incident_status_sync",
        register="chat",
        trap_type="forced_choice",
        max_chars=80,
        prompt="先回滚还是先看日志？",
        verdict_anchors=["先回滚"],
        actionable_entities=["回滚"],
    )


@pytest.mark.parametrize(
    ("spec", "default_effort", "expected"),
    [
        ("deepseek-chat", "", ("deepseek-chat", "")),
        ("deepseek-chat", "high", ("deepseek-chat", "high")),
        ("provider/model:low", "", ("provider/model", "low")),
        ("provider/model:xhigh", "low", ("provider/model", "xhigh")),
        ("provider/model:HIGH", "", ("provider/model", "high")),
        (
            "openrouter/google/gemma-4-31b-it:free",
            "medium",
            ("openrouter/google/gemma-4-31b-it:free", "medium"),
        ),
        (
            "openrouter/google/gemma-4-31b-it:free",
            "",
            ("openrouter/google/gemma-4-31b-it:free", ""),
        ),
        (
            "openrouter/google/gemma-4-31b-it:free:medium",
            "",
            ("openrouter/google/gemma-4-31b-it:free", "medium"),
        ),
    ],
)
def test_parse_model_spec(spec, default_effort, expected):
    assert parse_model_spec(spec, default_effort) == expected


def test_execute_models_passes_parsed_model_and_effort(tmp_path, monkeypatch):
    captured = []

    async def fake_execute_live(tasks, **kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(run, "execute_live", fake_execute_live)
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(_task("t1").model_dump_json() + "\n", encoding="utf-8")
    run.execute_models(
        tasks_path,
        models=[
            "openrouter/google/gemma-4-31b-it:free",
            "openrouter/google/gemma-4-31b-it:free:medium",
            "deepseek-chat",
        ],
        base_url="https://example.invalid/v1",
        api_key_env="TEST_KEY",
        out_dir=tmp_path / "runs",
        reasoning_effort="low",
    )
    assert [(c["model"], c["reasoning_effort"]) for c in captured] == [
        ("openrouter/google/gemma-4-31b-it:free", "low"),
        ("openrouter/google/gemma-4-31b-it:free", "medium"),
        ("deepseek-chat", "low"),
    ]


def test_execute_live_writes_each_sample_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    out = tmp_path / "out.jsonl"
    seen_during_second = {}

    async def fake_call_once(client, base_url, api_key, model, task, *args, **kwargs):
        if task.id == "t2":
            seen_during_second["text"] = out.read_text(encoding="utf-8")
        return Sample(
            task_id=task.id,
            model=model,
            response=f"回答-{task.id}",
            latency_ms=12.0,
            reasoning_effort="默认",
        )

    monkeypatch.setattr(run, "call_once", fake_call_once)
    tasks = {"t1": _task("t1"), "t2": _task("t2")}
    asyncio.run(
        run.execute_live(
            tasks,
            model="m",
            base_url="https://example.invalid/v1",
            api_key_env="TEST_KEY",
            out=out,
            concurrency=1,
        )
    )
    # 第二条开始调用时，第一条已落盘（增量 flush，而非全部完成后一次性写出）。
    assert "t1" in seen_during_second["text"]
    assert "t2" not in seen_during_second["text"]
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [line["task_id"] for line in lines] == ["t1", "t2"]


def test_execute_live_resume_skips_completed_and_reruns_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    out = tmp_path / "out.jsonl"
    preexisting = [
        Sample(task_id="t1", model="m", response="旧答复", reasoning_effort="默认"),
        Sample(task_id="t2", model="m", response="", reasoning_effort="默认"),
        Sample(task_id="t1", model="m", response="重复行最新值", reasoning_effort="默认"),
        Sample(task_id="t3", model="m", response="不在本次 limit 范围", reasoning_effort="默认"),
        Sample(task_id="tX", model="m", response="范围外任务", reasoning_effort="默认"),
    ]
    out.write_text(
        "\n".join(s.model_dump_json() for s in preexisting) + "\n",
        encoding="utf-8",
    )
    calls = []

    async def fake_call_once(client, base_url, api_key, model, task, *args, **kwargs):
        calls.append(task.id)
        return Sample(
            task_id=task.id,
            model=model,
            response=f"新答复-{task.id}",
            latency_ms=12.0,
            reasoning_effort="默认",
        )

    monkeypatch.setattr(run, "call_once", fake_call_once)
    tasks = {"t1": _task("t1"), "t2": _task("t2"), "t3": _task("t3")}
    asyncio.run(
        run.execute_live(
            tasks,
            model="m",
            base_url="https://example.invalid/v1",
            api_key_env="TEST_KEY",
            out=out,
            concurrency=1,
            limit=2,
        )
    )
    # t1 已完成（含重复行）跳过；t2 空回复失败重跑；t3 不在 limit 内不跑也不保留。
    assert calls == ["t2"]
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [line["task_id"] for line in lines] == ["t1", "t2"]
    assert lines[0]["response"] == "重复行最新值"
