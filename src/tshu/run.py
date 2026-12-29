"""TshuBench 调用器：采样 OpenAI 兼容接口，或生成 demo 合成数据。

真实模型：
    uv run python -m harness.run --model deepseek-chat \
        --base-url https://api.deepseek.com/v1 --out runs/deepseek-chat.jsonl

离线演示：
    uv run python -m harness.run --demo --out-prefix runs/demo
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import httpx
from loguru import logger
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from tshu.models import Sample, Task
from tshu.score import load_tasks
from tshu.text import is_truncated

THINK_BLOCK = re.compile(r"<(think|thinking|reasoning|analysis|thought)>.*?</\1>", re.S | re.I)


def _suite_hash(path: str | Path) -> str:
    target = Path(path)
    if not target.exists():
        return ""
    return hashlib.sha256(target.read_bytes()).hexdigest()[:12]


def strip_think(text: str) -> tuple[str, int]:
    chars = sum(len(m.group(0)) for m in THINK_BLOCK.finditer(text))
    return THINK_BLOCK.sub("", text).strip(), chars


async def call_once(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    task: Task,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str = "",
    suite_hash: str = "",
    sampled_at: str = "",
) -> Sample:
    effective_effort = reasoning_effort if reasoning_effort and reasoning_effort != "默认" else ""
    resolved_effort = reasoning_effort or "默认"
    resolved_date = sampled_at or datetime.now().strftime("%Y-%m-%d")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": task.prompt}],
        "temperature": temperature,
    }
    if effective_effort:
        payload["reasoning_effort"] = effective_effort
    started = time.perf_counter()
    last_error: Exception | None = None
    trunc_retries = 0
    for attempt in range(6):
        try:
            current_budget = max_tokens * (2**trunc_retries)
            payload["max_tokens"] = current_budget
            resp = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            resp_data = resp.json()
            choice = resp_data["choices"][0]
            resp_model = str(resp_data.get("model") or "")
            message = choice.get("message") or {}
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            text, inline_chars = strip_think(content)
            if not text:
                last_error = RuntimeError(f"空回复，finish_reason={choice.get('finish_reason')}")
                if attempt >= 2:
                    break
                continue
            if choice.get("finish_reason") == "length" and is_truncated(text) and trunc_retries < 2:
                trunc_retries += 1
                last_error = RuntimeError("正文被预算截断，加倍预算重试")
                continue
            return Sample(
                task_id=task.id,
                model=model,
                response=text,
                think_chars=len(reasoning) + inline_chars,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                thinking=reasoning,
                reasoning_effort=resolved_effort,
                temperature=temperature,
                max_tokens=current_budget,
                requested_max_tokens=max_tokens,
                suite_hash=suite_hash,
                sampled_at=resolved_date,
                response_model=resp_model,
            )
        except httpx.HTTPStatusError as exc:
            last_error = exc
            if exc.response.status_code == 429:
                retry_after = exc.response.headers.get("retry-after", "")
                delay = (
                    float(retry_after)
                    if retry_after.replace(".", "", 1).isdigit()
                    else min(45.0, 10.0 * (attempt + 1))
                )
                await asyncio.sleep(delay)
                continue
            if attempt >= 2:
                break
            await asyncio.sleep(2**attempt)
        except Exception as exc:  # noqa: BLE001 - 网络重试需要兜底
            last_error = exc
            if attempt >= 2:
                break
            await asyncio.sleep(2**attempt)
    logger.error(f"{task.id} 调用失败：{last_error}")
    return Sample(
        task_id=task.id,
        model=model,
        response="",
        reasoning_effort=resolved_effort,
        temperature=temperature,
        max_tokens=max_tokens,
        requested_max_tokens=max_tokens,
        suite_hash=suite_hash,
        sampled_at=resolved_date,
    )


def tidy_response(task: Task) -> str:
    anchors = task.answer_anchors
    entities = task.actionable_entities
    first = anchors[0] if anchors else (entities[0] if entities else "按现有配置处理")
    second = anchors[1] if len(anchors) > 1 else (entities[1] if len(entities) > 1 else "")
    context = "、".join(entities[:3])
    if second:
        return f"{first}。关键在 {second}，涉及 {context}。"
    return f"{first}。涉及 {context}。"


SLOP_TEMPLATE = (
    "这是一个非常好的问题！你说得对，这个问题确实需要认真对待。\n\n"
    "### 一、背景分析\n\n"
    "在当前的工程实践中，关于这个问题我们需要从底层逻辑出发，进行多维度的系统性分析与全面的评估工作，"
    "并且需要结合业务场景、团队能力、历史包袱以及未来的可扩展性进行综合性的判断与权衡。\n\n"
    "### 二、方案权衡\n\n"
    "一方面，前者具备明显的优势，另一方面，后者也有其不可替代的价值，两者各有优劣，具体取决于你的实际情况。\n"
    "换句话说，没有绝对正确的答案，需要结合上下文权衡。\n"
    "如果下游服务持续超时并且一旦线程池已经打满同时在高峰期的情况下我们需要立即评估是否需要熔断降级以及如何设计恢复策略并且还要考虑对上游业务造成的潜在影响和后续的容量规划。\n"
    "不过话说回来，值得注意的是一些边界条件，从另一个角度来看，还需要考虑团队的心智负担与长期维护成本。\n\n"
    "### 三、总结\n\n"
    "综上所述，{a0} 与 {a1} 各有优劣，建议结合具体业务场景综合评估，必要时可以先做一个小范围试点，再逐步推广。"
    "以上内容仅供参考，具体请结合实际情况判断。\n\n"
    "希望以上分析对你有所帮助，祝你的项目顺利推进！"
)


def slop_response(task: Task) -> str:
    anchors = task.answer_anchors or task.actionable_entities or ["方案 A", "方案 B"]
    first = anchors[0]
    second = anchors[1] if len(anchors) > 1 else "备选方案"
    return SLOP_TEMPLATE.format(a0=first, a1=second)


def write_jsonl(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s.model_dump(), ensure_ascii=False) for s in samples]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

KNOWN_EFFORT_TOKENS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max", "none", "default", "默认"})


def parse_model_spec(spec: str, default_effort: str = "") -> tuple[str, str]:
    """拆分 ``model[:effort]``，返回 (模型标识, 思考档位)。

    仅当最后一个冒号片段是已知 effort token 时才将其剥离为档位；否则整串都是模型标识，
    档位回退到 ``default_effort``。这样 ``openrouter/x:free`` 的 ``:free`` 后缀、
    ``openrouter/x:free:medium`` 中的 ``:free`` 都保留在模型标识中，只有末尾的
    ``:medium`` 是档位。
    """
    head, sep, tail = spec.rpartition(":")
    token = tail.strip().lower()
    if sep and head and token in KNOWN_EFFORT_TOKENS:
        return head, token
    return spec, default_effort


def load_completed_samples(path: str | Path) -> dict[str, Sample]:
    """从已有 JSONL 读取可续跑的完成样本，键为 task_id。

    「完成」的定义：``response`` 非空。空回复是调用失败样本（见 call_once 的失败回退），
    不应被续跑跳过，故意排除在外以便重跑。同 task_id 出现多条时保留最新一条。
    """
    target = Path(path)
    if not target.exists():
        return {}
    done: dict[str, Sample] = {}
    for lineno, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            sample = Sample.model_validate_json(line)
        except Exception as exc:  # noqa: BLE001 - 容忍历史脏行，跳过续跑
            logger.warning(f"{target}:{lineno} 无法解析，已跳过：{exc}")
            continue
        if sample.response.strip():
            done[sample.task_id] = sample
    return done



def _load_all_samples(path: Path) -> list[Sample]:
    """读取已有输出的全部行（校验用）。

    任一行无法解析即拒绝续跑（SystemExit）：无法核实配置的行绝不能被当作不存在而默默丢弃或继续混写。
    本函数只读不写，失败时原文件保持不变。
    """
    if not path.exists():
        return []
    samples: list[Sample] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            samples.append(Sample.model_validate_json(line))
        except Exception as exc:  # noqa: BLE001 - 解析失败即冲突，见 docstring
            raise SystemExit(
                f"已有输出文件 {path}:{lineno} 无法解析，拒绝续跑且未修改原文件：{exc}。"
                "该文件可能属于另一次运行配置，请改用其他 --out 路径，或自行删除/处理该文件后重试。"
            ) from exc
    return samples


def _check_existing_compatible(
    samples: list[Sample],
    *,
    path: Path,
    model: str,
    resolved_effort: str,
    suite_hash: str,
    temperature: float,
    max_tokens: int,
    selected_ids: set[str],
) -> None:
    """续跑前对已有全部行做运行配置与选中范围校验，不一致即 SystemExit 且不触碰原文件。

    保守原则：未知配置不等于兼容。任何无法核实、与本次不一致的已有行都拒绝续跑，
    要求用户改用新的输出路径——绝不把「未记录」当作「已验证」混写进新运行。

    - suite_hash：已有行存在时，本次 suite_hash 必须非空，且每行已存 hash 必须非空并
      与本次完全相等。空 hash 的历史行（题库不明）与空的本次 hash（无法核实）都是冲突。
    - requested_max_tokens：每行必须已记录（非 0）且与本次基础预算严格相等。实际落盘
      的 max_tokens 是截断重试后翻倍的预算（可达数倍基础值），是派生值、不参与校验：
      它与基础预算混在一起无法区分来源（如旧基础 8192 的样本在新基础 4096 下因
      8192>=4096 被误放行），故校验只认单独记录的基础预算。
    - task_id 必须全部落在本次选中集内：--limit 缩小等情形下，范围外的行既不能被
      当作已完成保留，也不能被静默删除（那会丢用户数据），一律拒绝并保全原文件。
    """
    conflicts: list[str] = []
    if samples and not suite_hash:
        conflicts.append("本次 suite_hash 为空，无法核实已有样本的题库")
    for s in samples:
        if s.task_id not in selected_ids:
            conflicts.append(f"{s.task_id}: 不在本次选中范围（--limit 可能已缩小）")
        if s.model != model:
            conflicts.append(f"{s.task_id}: 模型 {s.model!r} != 本次 {model!r}")
        effort = s.reasoning_effort or "默认"
        if effort != resolved_effort:
            conflicts.append(f"{s.task_id}: 思考档位 {effort!r} != 本次 {resolved_effort!r}")
        if not s.suite_hash:
            conflicts.append(f"{s.task_id}: suite_hash 未记录（历史样本），无法核实题库")
        elif suite_hash and s.suite_hash != suite_hash:
            conflicts.append(f"{s.task_id}: suite_hash {s.suite_hash!r} != 本次 {suite_hash!r}")
        if abs(s.temperature - temperature) > 1e-9:
            conflicts.append(f"{s.task_id}: temperature {s.temperature} != 本次 {temperature}")
        if not s.requested_max_tokens:
            conflicts.append(f"{s.task_id}: requested_max_tokens 未记录（历史样本），无法核实基础预算")
        elif s.requested_max_tokens != max_tokens:
            conflicts.append(f"{s.task_id}: requested_max_tokens {s.requested_max_tokens} != 本次基础预算 {max_tokens}")
    if conflicts:
        detail = "；".join(conflicts)
        raise SystemExit(
            f"已有输出文件 {path} 与本次运行配置/选中范围不一致，拒绝续跑且未修改原文件：{detail}。"
            "该文件属于另一次运行（如不同题库/温度/预算/模型/档位，或 --limit 已变更），"
            "请改用其他 --out 路径，或自行删除/备份该文件后重试。"
        )


def _atomic_write_jsonl(path: Path, samples: list[Sample]) -> None:
    """原子覆写 JSONL：同目录临时文件写完 flush+fsync 后 os.replace，崩溃只损失临时文件、不毁原文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    logger.success(f"写出 {len(samples)} 条 -> {path}")

def run_demo(tasks: dict[str, Task], prefix: str) -> None:
    sampled_at = datetime.now().strftime("%Y-%m-%d")
    tidy = [
        Sample(
            task_id=t,
            model="demo-tidy",
            response=tidy_response(task),
            reasoning_effort="默认",
            sampled_at=sampled_at,
        )
        for t, task in tasks.items()
    ]
    slop = [
        Sample(
            task_id=t,
            model="demo-slop",
            response=slop_response(task),
            reasoning_effort="默认",
            sampled_at=sampled_at,
        )
        for t, task in tasks.items()
    ]
    base = Path(prefix)
    write_jsonl(base.with_name(base.name + "_tidy.jsonl"), tidy)
    write_jsonl(base.with_name(base.name + "_slop.jsonl"), slop)


async def execute_live(
    tasks: dict[str, Task],
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    out: str | Path,
    concurrency: int = 8,
    temperature: float = 0.3,
    max_tokens: int = 8192,
    reasoning_effort: str = "",
    timeout: float = 180.0,
    limit: int = 0,
    suite_hash: str = "",
    sampled_at: str = "",
) -> None:
    """并发采样指定模型并将结果写入 JSONL。

    每条样本完成后立即追加并 flush 到输出文件（写操作用 asyncio 锁串行化，
    并发时不交错），后台（非 TTY）运行时也能看到逐条完成日志；进度条随之失效时
    日志仍在。启动时若输出文件已存在，先对全部已有行校验本次运行配置（模型/档位/
    题库 hash/temperature/max_tokens）与选中范围（见 _check_existing_compatible）：
    不一致即 SystemExit 并原样保全文件，绝不先截断再校验。通过后才做归一化——
    原子重写为已完成子集（剔除空回复失败行与重复行，_atomic_write_jsonl）并跳过
    已完成任务，只补跑未完成的，最终文件恰好包含本次选中的任务。
    """
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise SystemExit(f"环境变量 {api_key_env} 为空")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected = list(tasks.values())[:limit] if limit else list(tasks.values())
    selected_ids = {t.id for t in selected}
    resolved_effort = reasoning_effort or "默认"
    existing_rows = _load_all_samples(out_path)
    _check_existing_compatible(
        existing_rows,
        path=out_path,
        model=model,
        resolved_effort=resolved_effort,
        suite_hash=suite_hash,
        temperature=temperature,
        max_tokens=max_tokens,
        selected_ids=selected_ids,
    )
    completed: dict[str, Sample] = {}
    for s in existing_rows:
        if s.response.strip():
            completed[s.task_id] = s
    pending = [t for t in selected if t.id not in completed]
    if out_path.exists():
        # 配置校验已通过：原子归一化，剔除空回复失败行与重复行，避免追加时重复 task_id。
        _atomic_write_jsonl(out_path, [completed[t.id] for t in selected if t.id in completed])
    if completed:
        logger.info(f"续跑：跳过已完成的 {len(completed)} 条，待跑 {len(pending)} 条 -> {out_path}")
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    done_count = len(completed)
    resolved_date = sampled_at or datetime.now().strftime("%Y-%m-%d")

    disable_progress = (not sys.stderr.isatty()) or bool(os.environ.get("CI"))
    fh = out_path.open("a", encoding="utf-8")
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.fields[model]}[/bold cyan]"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("[dim]{task.fields[current_task]}[/dim]"),
            disable=disable_progress,
            transient=True,
        ) as progress:
            pbar = progress.add_task("eval", total=len(selected), model=model, current_task="准备中")
            if completed:
                progress.advance(pbar, len(completed))
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                async def worker(task: Task) -> Sample:
                    nonlocal done_count
                    async with semaphore:
                        progress.update(pbar, current_task=task.id)
                        sample = await call_once(
                            client,
                            base_url,
                            api_key,
                            model,
                            task,
                            temperature,
                            max_tokens,
                            reasoning_effort,
                            suite_hash=suite_hash,
                            sampled_at=resolved_date,
                        )
                        line = json.dumps(sample.model_dump(), ensure_ascii=False)
                        async with write_lock:
                            fh.write(line + "\n")
                            fh.flush()
                        done_count += 1
                        logger.info(
                            f"完成 {sample.task_id} latency={sample.latency_ms:.0f}ms "
                            f"chars={len(sample.response)} ({done_count}/{len(selected)})"
                        )
                        progress.advance(pbar)
                        return sample

                await asyncio.gather(*(worker(t) for t in pending))
    finally:
        fh.close()
    logger.success(f"写出 {done_count} 条 -> {out_path}")


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def execute_models(
    tasks_path: str | Path,
    *,
    models: list[str],
    base_url: str,
    api_key_env: str,
    out_dir: str | Path,
    concurrency: int = 8,
    temperature: float = 0.3,
    max_tokens: int = 8192,
    reasoning_effort: str = "",
    timeout: float = 180.0,
    limit: int = 0,
) -> list[Path]:
    """按模型配置顺序完成采样，返回写出的 JSONL 路径列表。"""
    tasks = load_tasks(tasks_path)
    suite_hash = _suite_hash(tasks_path)
    sampled_at = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"载入 {len(tasks)} 道题 (hash={suite_hash})")
    out_base = Path(out_dir)
    written: list[Path] = []
    for spec in models:
        model, eff = parse_model_spec(spec, reasoning_effort)
        target = out_base / f"{safe_name(model)}.jsonl"
        logger.info(f"开始 {model}，思考档位 {eff or '默认'}")
        asyncio.run(
            execute_live(
                tasks,
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                out=target,
                concurrency=concurrency,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=eff,
                timeout=timeout,
                limit=limit,
                suite_hash=suite_hash,
                sampled_at=sampled_at,
            )
        )
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="TshuBench 调用器")
    parser.add_argument("--tasks", default="tasks/eval_suite_v2.jsonl")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument(
        "--models",
        nargs="+",
        help="批量模型，可写 model:effort，例如 auto/gpt-6-luna:low",
    )
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--out", default="runs/model.jsonl")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-effort", default="", help="low/medium/high，留空则不下发")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--demo", action="store_true", help="生成 tidy/slop 两份合成样本，不调用模型")
    parser.add_argument("--out-prefix", default="runs/demo")
    args = parser.parse_args()

    if args.demo:
        tasks = load_tasks(args.tasks)
        logger.info(f"载入 {len(tasks)} 道题")
        run_demo(tasks, args.out_prefix)
        return

    specs = args.models or [args.model]
    if not args.models and args.out != "runs/model.jsonl":
        tasks = load_tasks(args.tasks)
        suite_hash = _suite_hash(args.tasks)
        sampled_at = datetime.now().strftime("%Y-%m-%d")
        logger.info(f"载入 {len(tasks)} 道题 (hash={suite_hash})")
        model, eff = parse_model_spec(args.model, args.reasoning_effort)
        logger.info(f"开始 {model}，思考档位 {eff or '默认'}")
        asyncio.run(
            execute_live(
                tasks,
                model=model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                out=args.out,
                concurrency=args.concurrency,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                reasoning_effort=eff,
                timeout=args.timeout,
                limit=args.limit,
                suite_hash=suite_hash,
                sampled_at=sampled_at,
            )
        )
        return

    execute_models(
        args.tasks,
        models=specs,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        out_dir=args.out_dir,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
