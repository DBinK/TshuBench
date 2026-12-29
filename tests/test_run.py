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


def _existing_sample(task_id: str, **overrides) -> Sample:
    fields = {
        "task_id": task_id,
        "model": "m",
        "response": f"旧答复-{task_id}",
        "reasoning_effort": "默认",
        "temperature": 0.3,
        "max_tokens": 8192,
        "requested_max_tokens": 8192,
        "suite_hash": "suite-a",
    }
    fields.update(overrides)
    return Sample(**fields)


def _write_existing(out, samples) -> bytes:
    out.write_text("\n".join(s.model_dump_json() for s in samples) + "\n", encoding="utf-8")
    return out.read_bytes()


def _install_fake_call_once(monkeypatch, calls: list) -> None:
    async def fake_call_once(client, base_url, api_key, model, task, *args, **kwargs):
        calls.append(task.id)
        # args 依次为 temperature/max_tokens/reasoning_effort，与 call_once 前三个位置参数对齐。
        temperature, max_tokens, effort = (list(args) + [0.3, 8192, ""])[:3]
        return Sample(
            task_id=task.id,
            model=model,
            response=f"新答复-{task.id}",
            latency_ms=12.0,
            reasoning_effort=effort or "默认",
            temperature=temperature,
            max_tokens=max_tokens,
            requested_max_tokens=max_tokens,
            suite_hash=kwargs.get("suite_hash", ""),
        )

    monkeypatch.setattr(run, "call_once", fake_call_once)


def _run_live(tasks, out, **kwargs) -> None:
    defaults = {
        "model": "m",
        "base_url": "https://example.invalid/v1",
        "api_key_env": "TEST_KEY",
        "out": out,
        "concurrency": 1,
        "suite_hash": "suite-a",
    }
    defaults.update(kwargs)
    asyncio.run(run.execute_live(tasks, **defaults))


def _read_lines(out) -> list[dict]:
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_execute_live_resume_skips_completed_and_reruns_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    out = tmp_path / "out.jsonl"
    _write_existing(
        out,
        [
            _existing_sample("t1", response="旧答复"),
            _existing_sample("t2", response=""),
            _existing_sample("t1", response="重复行最新值"),
        ],
    )
    calls = []
    _install_fake_call_once(monkeypatch, calls)
    tasks = {"t1": _task("t1"), "t2": _task("t2")}
    _run_live(tasks, out)
    # t1 已完成（含重复行）跳过；t2 空回复失败重跑；归一化后无重复。
    assert calls == ["t2"]
    lines = _read_lines(out)
    assert [line["task_id"] for line in lines] == ["t1", "t2"]
    assert lines[0]["response"] == "重复行最新值"


def test_execute_live_conflict_preserves_file_and_never_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    calls = []
    _install_fake_call_once(monkeypatch, calls)
    tasks = {"t1": _task("t1"), "t2": _task("t2")}
    scenarios = [
        # (子目录名, 已有样本, 本次运行 kwargs)
        ("suite-hash", [_existing_sample("t1", suite_hash="suite-OTHER")], {}),
        ("suite-hash-empty-stored", [_existing_sample("t1", suite_hash="")], {}),
        ("suite-hash-empty-current", [_existing_sample("t1")], {"suite_hash": ""}),
        ("temperature", [_existing_sample("t1", temperature=0.7)], {}),
        ("requested-mismatch", [_existing_sample("t1", requested_max_tokens=4096)], {}),
        # 旧基础预算 8192（实际也落盘 8192）在新基础 4096 下：实际值 >= 新预算不等于兼容。
        ("requested-old-8192-vs-new-4096", [_existing_sample("t1")], {"max_tokens": 4096}),
        ("requested-legacy-unknown", [_existing_sample("t1", requested_max_tokens=0)], {}),
        ("model", [_existing_sample("t1", model="other-model")], {}),
        ("effort", [_existing_sample("t1", reasoning_effort="low")], {}),
        (
            "limit-shrink",
            [_existing_sample("t1"), _existing_sample("t2"), _existing_sample("t3")],
            {"limit": 2},
        ),
    ]
    for name, existing, run_kwargs in scenarios:
        out = tmp_path / name / "out.jsonl"
        out.parent.mkdir(parents=True)
        before = _write_existing(out, existing)
        run_tasks = {**tasks, "t3": _task("t3")} if name == "limit-shrink" else tasks
        with pytest.raises(SystemExit, match="未修改原文件"):
            _run_live(run_tasks, out, **run_kwargs)
        # 冲突时原文件逐字节不变，且从未发出任何采样调用。
        assert out.read_bytes() == before, name
    assert calls == []


def test_execute_live_resumes_escalated_budget_when_requested_matches(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    out = tmp_path / "out.jsonl"
    # 实际落盘预算是截断重试翻倍值（16384），基础预算 requested=8192 与本次一致 -> 可续跑；
    # 派生的实际值本身不参与校验，也不因与基础值不同而冲突。
    _write_existing(out, [_existing_sample("t1", max_tokens=16384, requested_max_tokens=8192)])
    calls = []
    _install_fake_call_once(monkeypatch, calls)
    tasks = {"t1": _task("t1"), "t2": _task("t2")}
    _run_live(tasks, out)
    assert calls == ["t2"]
    lines = _read_lines(out)
    assert [line["task_id"] for line in lines] == ["t1", "t2"]
    assert lines[0]["max_tokens"] == 16384
    assert lines[0]["requested_max_tokens"] == 8192


def test_load_samples_tolerates_legacy_and_new_requested_field(tmp_path):
    # 遗留文件缺少 requested_max_tokens -> 默认 0；新文件带该字段 -> 原样读回。
    # score/audit 均经 load_samples(GROUPED) 读 Sample，新字段不破坏旧文件读取。
    from tshu.score import load_samples_grouped

    legacy = _existing_sample("t1").model_dump()
    legacy.pop("requested_max_tokens")
    current = _existing_sample("t2", requested_max_tokens=4096).model_dump()
    out = tmp_path / "mixed.jsonl"
    out.write_text(
        json.dumps(legacy, ensure_ascii=False) + "\n" + json.dumps(current, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    grouped = load_samples_grouped([out])
    by_id = {s.task_id: s for samples in grouped.values() for s in samples}
    assert by_id["t1"].requested_max_tokens == 0
    assert by_id["t2"].requested_max_tokens == 4096
