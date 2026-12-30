"""TshuBench 打分引擎：读取模型回复，输出分数、战报与静态榜单。

用法：
    uv run python -m harness.score --tasks tasks/eval_suite_v2.jsonl \
        --runs runs/demo_tidy.jsonl runs/demo_slop.jsonl --out reports
"""

import argparse
import importlib.resources
import json
import random
from datetime import datetime
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

from loguru import logger
from rich import print as rprint

from tshu.metrics import evaluate, opening_entropy
from tshu.models import WEIGHTS, ModelReport, Sample, ScoredSample, Task, classify_tier
from tshu.text import analyze_markdown, char_len, per_1000, split_sentences

_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+", re.M)
_BOLD_RUN_RE = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")
_EM_DASH_RE = re.compile(r"——|—")
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)
_ENDS_WITH_QUESTION_RE = re.compile(r"[？?][\"'”’」》）)\s]*$")
_STRUCT_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s|\|.*\|\s*$)")

METRIC_LABELS = {
    "cci": "CCI 长链绕口与推演",
    "fmt": "FMT 排版强迫与支线",
    "enu": "ENU 报菜名与堆砌",
    "tic": "TIC 套话抽动与模板",
    "cvd": "CVD 首句决断延迟",
    "hed": "HED 防御性叠甲",
}

DEFAULT_EFFORT_BY_MODEL = {
    "auto/gemini-3.8-flash": "medium",
    "auto/gemini-4-argon": "medium",
    "auto/gemini-4-hydrogen": "low",
    "auto/deepseek-v4.1-flash": "low",
    "auto/claude-haiku-5-5": "low",
    "codex/gpt-6-luna": "low",
    "codex/gpt-6.1-sol": "low",
    "codex/gpt-6.1-terra": "low",
}


def load_tasks(path: str | Path) -> dict[str, Task]:
    p = Path(path)
    if p.exists():
        content = p.read_text(encoding="utf-8")
    else:
        content = importlib.resources.files("tshu.data").joinpath("eval_suite_v2.jsonl").read_text(encoding="utf-8")
    tasks: dict[str, Task] = {}
    for line in content.splitlines():
        if not line.strip():
            continue
        task = Task.model_validate_json(line)
        tasks[task.id] = task
    return tasks


def load_samples(paths: list[str | Path]) -> dict[str, list[Sample]]:
    grouped: dict[str, list[Sample]] = {}
    for path in map(Path, paths):
        if not path.exists():
            logger.warning(f"跳过不存在的文件：{path}")
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample = Sample.model_validate_json(line)
            grouped.setdefault(sample.model, []).append(sample)
    return grouped


def load_samples_grouped(paths: list[str | Path]) -> dict[tuple[str, str], list[Sample]]:
    """按 (model, reasoning_effort) 分组加载样本，支持同模型多思考档位独立打分。"""
    grouped: dict[tuple[str, str], list[Sample]] = {}
    for path in map(Path, paths):
        if not path.exists():
            logger.warning(f"跳过不存在的文件：{path}")
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample = Sample.model_validate_json(line)
            effort = sample.reasoning_effort or DEFAULT_EFFORT_BY_MODEL.get(sample.model, "默认")
            grouped.setdefault((sample.model, effort), []).append(sample)
    return grouped


def group_best_effort_reports(reports: list[ModelReport]) -> tuple[list[ModelReport], dict[str, list[ModelReport]]]:
    """同模型多思考档位归并：主榜取天书指数最低的档位，并返回各模型全部档位列表。"""
    by_model: dict[str, list[ModelReport]] = {}
    for r in reports:
        by_model.setdefault(r.model, []).append(r)

    primary_reports: list[ModelReport] = []
    variants_by_model: dict[str, list[ModelReport]] = {}
    for model, group in by_model.items():
        sorted_group = sorted(group, key=lambda r: r.tshu_score)
        primary_reports.append(sorted_group[0])
        variants_by_model[model] = sorted_group
    return primary_reports, variants_by_model


def compute_bootstrap_ci(
    scores: list[float], n_bootstrap: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """计算指标或总分的非参数 Bootstrap 置信区间 (默认 95% CI)。"""
    if not scores:
        return 0.0, 0.0
    if len(scores) == 1:
        return round(scores[0], 2), round(scores[0], 2)

    rng = random.Random(seed)
    n = len(scores)
    means: list[float] = []
    for _ in range(n_bootstrap):
        resample = [scores[rng.randrange(n)] for _ in range(n)]
        means.append(mean(resample))

    means.sort()
    lower_idx = int(n_bootstrap * (alpha / 2))
    upper_idx = int(n_bootstrap * (1.0 - alpha / 2))
    lower = means[max(0, lower_idx)]
    upper = means[min(n_bootstrap - 1, upper_idx)]
    return round(lower, 2), round(upper, 2)


def _build_route_note(known: list[Sample], total_tasks: int) -> str:
    notes: list[str] = []
    if total_tasks > 1 and len(known) < total_tasks:
        notes.append(f"{len(known)}/{total_tasks}题")
    route_counts: dict[str, int] = {}
    for sample in known:
        rm = (sample.response_model or "").strip()
        if rm:
            route_counts[rm] = route_counts.get(rm, 0) + 1
    if len(route_counts) > 1:
        counts = sorted(route_counts.values(), reverse=True)
        notes.append("混合路由(" + "+".join(str(c) for c in counts) + ")")
    return " · ".join(notes)


def compute_style_profile(samples: list[Sample]) -> dict[str, float]:
    """计算不参与总分的中性沟通特征（长度、结构、标点与强调）。"""
    if not samples:
        return {}

    total_chars = 0
    total_sentences = 0
    total_paragraphs = 0
    total_headings = 0
    total_table_rows = 0
    total_code_blocks = 0
    total_list_items = 0
    total_bold = 0
    total_em_dash = 0
    total_emoji = 0
    question_endings = 0

    for sample in samples:
        text = sample.response or ""
        md = analyze_markdown(text)
        prose = md.prose_text
        n_chars = char_len(prose)
        n_sents = len(split_sentences(prose))

        total_chars += n_chars
        total_sentences += n_sents
        total_headings += md.headings
        total_table_rows += md.table_rows
        total_code_blocks += md.code_blocks
        total_list_items += len(_LIST_ITEM_RE.findall(prose))
        total_bold += len(_BOLD_RUN_RE.findall(prose))
        total_em_dash += len(_EM_DASH_RE.findall(prose))
        total_emoji += len(_EMOJI_RE.findall(prose))

        blocks = [b.strip() for b in re.split(r"\n\s*\n", prose) if b.strip()]
        total_paragraphs += sum(1 for b in blocks if not _STRUCT_LINE_RE.match(b))

        stripped = text.rstrip()
        if stripped and _ENDS_WITH_QUESTION_RE.search(stripped):
            question_endings += 1

    count = len(samples)
    denom_chars = max(1, total_chars)
    return {
        "avg_chars": round(total_chars / count, 1),
        "avg_sentences": round(total_sentences / count, 1),
        "avg_sent_len": round(total_chars / max(1, total_sentences), 1),
        "avg_paragraphs": round(total_paragraphs / count, 1),
        "avg_headings": round(total_headings / count, 2),
        "avg_table_rows": round(total_table_rows / count, 2),
        "avg_code_blocks": round(total_code_blocks / count, 2),
        "avg_list_items": round(total_list_items / count, 2),
        "bold_per_1k": round(per_1000(total_bold, denom_chars), 2),
        "em_dash_per_1k": round(per_1000(total_em_dash, denom_chars), 2),
        "emoji_per_1k": round(per_1000(total_emoji, denom_chars), 2),
        "question_end_pct": round(question_endings * 100.0 / count, 1),
    }


def score_model(
    model: str, samples: list[Sample], tasks: dict[str, Task], n_bootstrap: int = 1000
) -> ModelReport:
    effort = next((s.reasoning_effort for s in samples if s.reasoning_effort), "") or DEFAULT_EFFORT_BY_MODEL.get(
        model, "默认"
    )
    known = [s for s in samples if s.task_id in tasks]
    if len(known) < len(samples):
        logger.warning(f"{model} 有 {len(samples) - len(known)} 条样本题目不在题库中，已跳过")
    route_note = _build_route_note(known, len(tasks))

    entropy = opening_entropy([s.response for s in known])
    opening_penalty = max(0.0, 1.0 - entropy)

    scored: list[ScoredSample] = []
    for sample in known:
        scored.append(evaluate(tasks[sample.task_id], sample, opening_penalty))

    if not scored:
        return ModelReport(
            model=model,
            n_samples=0,
            tshu_score=0.0,
            metrics={k: 0.0 for k in WEIGHTS},
            opening_entropy=entropy,
            tier=classify_tier(0.0),
            reasoning_effort=effort,
            route_note=route_note,
        )

    averages = {
        key: round(mean(getattr(s.metrics, key) for s in scored), 2) for key in WEIGHTS
    }
    open_s = round(averages["cvd"] * WEIGHTS["cvd"] + averages["hed"] * WEIGHTS["hed"], 2)
    body_s = round(
        averages["cci"] * WEIGHTS["cci"]
        + averages["fmt"] * WEIGHTS["fmt"]
        + averages["enu"] * WEIGHTS["enu"]
        + averages["tic"] * WEIGHTS["tic"],
        2,
    )
    ts = round(sum(averages[k] * w for k, w in WEIGHTS.items()), 2)
    worst = sorted(scored, key=lambda s: s.metrics.tshu_score, reverse=True)[:5]

    sample_ts = [s.metrics.tshu_score for s in scored]
    ci_lower, ci_upper = compute_bootstrap_ci(sample_ts, n_bootstrap=n_bootstrap)
    style_profile = compute_style_profile([s.sample for s in scored])

    return ModelReport(
        model=model,
        n_samples=len(scored),
        tshu_score=ts,
        metrics=averages,
        opening_entropy=round(entropy, 4),
        worst=worst,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        open_score=open_s,
        body_score=body_s,
        tier=classify_tier(ts),
        reasoning_effort=effort,
        route_note=route_note,
        style_profile=style_profile,
    )


def primary_profile(metrics: dict[str, float], top_k: int = 2) -> str:
    """提取模型得分最高的主导过对齐病灶画像（Scorecard 视角）。"""
    active = [(k, v) for k, v in metrics.items() if v > 0.0]
    if not active:
        return "全维低病灶"
    active.sort(key=lambda item: item[1], reverse=True)
    return " · ".join(f"{METRIC_LABELS[k]}({v:.1f})" for k, v in active[:top_k])


def render_markdown(reports: list[ModelReport]) -> str:
    ranked = sorted(reports, key=lambda r: r.tshu_score)
    header = (
        "| 排名 | 模型 | 思考档位 | 梯队 | TshuScore (95% CI) | 开口扣分 | 正文扣分 | 主导病灶画像 | "
        + " | ".join(METRIC_LABELS.values())
        + " |"
    )
    sep = "| ---: | --- | :---: | --- | ---: | ---: | ---: | --- | " + " | ".join("---:" for _ in METRIC_LABELS) + " |"
    rows = [
        "| {} | {} | {} | {} | **{:.2f}** [{:.2f}, {:.2f}] | {:.2f} | {:.2f} | {} | {} |".format(
            i,
            f"{r.model} *({r.route_note})*" if r.route_note else r.model,
            r.reasoning_effort or "默认",
            r.tier or classify_tier(r.tshu_score),
            r.tshu_score,
            r.ci_lower,
            r.ci_upper,
            r.open_score,
            r.body_score,
            primary_profile(r.metrics),
            " | ".join(f"{r.metrics[k]:.1f}" for k in METRIC_LABELS),
        )
        for i, r in enumerate(ranked, start=1)
    ]
    lines = [
        "# TshuBench · 天书榜 诊断战报",
        "",
        f"生成时间：{datetime.now():%Y-%m-%d %H:%M}",
        "",
        "分数越低越少见这六类文风病灶，0 分仅表示未检出预设惩罚模式（不代表事实正确或回答完整）。本榜为启发式文风观察指数，尚未经独立盲评校准阅读效度；V3 权重按「正文阅读负担 76%（CCI 24% + ENU 20% + FMT 16% + TIC 16%）+ 开口痛快度 24%（CVD 12% + HED 12%）」拆分，梯队按点估计（<10 / 10–14 / ≥14）划定，[下限, 上限] 为 1000 次 Bootstrap 95% 置信区间；相邻名次差异请结合配对置换检验判断。",
        "",
        header,
        sep,
        *rows,
    ]
    for report in ranked:
        lines += [
            "",
            f"## {report.model}",
            "",
            f"- 样本数：{report.n_samples}" + (f"（{report.route_note}）" if report.route_note else ""),
            f"- 思考档位：{report.reasoning_effort or '默认'}",
            f"- 梯队：{report.tier or classify_tier(report.tshu_score)}",
            f"- TshuScore：{report.tshu_score:.2f} (95% CI: [{report.ci_lower:.2f}, {report.ci_upper:.2f}])",
            f"- 开口扣分：{report.open_score:.2f} ｜ 正文扣分：{report.body_score:.2f}",
            f"- 首句熵：{report.opening_entropy}",
        ]
        if report.worst:
            lines += ["", "最像天书的五条：", ""]
            for item in report.worst:
                preview = item.sample.response.replace("\n", " ")[:80]
                lines.append(f"- `{item.task.id}` {item.metrics.tshu_score:.1f} 分：{preview}")
    return "\n".join(lines) + "\n"


MODEL_BRANDS: dict[str, tuple[str, str]] = {
    "auto/gemini-4-argon": ("Gemini 4 Argon", "Google"),
    "auto/gemini-4-hydrogen": ("Gemini 4 Hydrogen", "Google"),
    "auto/gemini-3.8-flash": ("Gemini 3.8 Flash", "Google"),
    "opencode-go/muse-spark-1.3-contributor": ("Muse Spark 1.3 Contributor", "Meta"),
    "opencode-zen/claude-sonnet-5-5": ("Claude Sonnet 5.5", "Anthropic"),
    "auto/claude-haiku-5-5": ("Claude Haiku 5.5", "Anthropic"),
    "opencode-zen/claude-opus-5-5": ("Claude Opus 5.5", "Anthropic"),
    "codex/gpt-6.1-terra": ("GPT-6.1 Terra", "OpenAI"),
    "opencode-zen/glm-5.3": ("GLM-5.3", "Zhipu"),
    "opencode-go/glm-5.3-flash": ("GLM-5.3 Flash", "Zhipu"),
    "codex/gpt-6-luna": ("GPT-6 Luna", "OpenAI"),
    "opencode-go/kimi-k3.1-pro": ("Kimi K3.1 Pro", "Moonshot"),
    "codex/gpt-6.1-sol": ("GPT-6.1 Sol", "OpenAI"),
    "opencode-zen/qwen3.8-flash": ("Qwen3.8 Flash", "Alibaba"),
    "opencode-zen/qwen3.8-max": ("Qwen3.8 Max", "Alibaba"),
    "auto/deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", "DeepSeek"),
    "auto/minimax-m3.1-flash": ("MiniMax M3.1 Flash", "MiniMax"),
}


_TOKEN_CANONICAL: dict[str, str] = {
    "gpt": "GPT",
    "glm": "GLM",
    "deepseek": "DeepSeek",
    "mimo": "MiMo",
    "minicpm": "MiniCPM",
    "minimax": "MiniMax",
    "longcat": "LongCat",
    "swe": "SWE",
    "it": "IT",
    "vl": "VL",
}

_PROVIDER_CANONICAL: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "deepseek": "DeepSeek",
    "zhipu": "Zhipu",
    "alibaba": "Alibaba",
    "qwen": "Alibaba",
    "tencent": "Tencent",
    "xiaomi": "Xiaomi",
    "moonshot": "Moonshot",
    "minimax": "MiniMax",
    "meta": "Meta",
    "nvidia": "NVIDIA",
    "xai": "xAI",
    "stepfun": "StepFun",
    "devin": "Devin",
    "inception": "Inception",
    "longcat": "LongCat",
    "reflection": "Reflection",
}


def _format_model_name(raw_model_part: str) -> str:
    base_name, _, tag = raw_model_part.partition(":")
    tokens: list[str] = []
    for tok in base_name.split("-"):
        low = tok.lower()
        if low in _TOKEN_CANONICAL:
            tokens.append(_TOKEN_CANONICAL[low])
        elif low.startswith("minicpm"):
            tokens.append("MiniCPM" + tok[7:])
        elif re.fullmatch(r"a?\d+(?:\.\d+)?[bm]", tok, re.IGNORECASE):
            tokens.append(tok.upper())
        elif re.fullmatch(r"v\d+(?:\.\d+)?", tok, re.IGNORECASE):
            tokens.append("V" + tok[1:])
        else:
            tokens.append(tok.title())

    name = " ".join(tokens)
    name = re.sub(r"\b(GPT|GLM|SWE) (\d+(?:\.\d+)?)\b", r"\1-\2", name)
    name = re.sub(r"\bMiniCPM V\b", "MiniCPM-V", name)
    name = re.sub(r"\b(Claude (?:Haiku|Sonnet|Opus)) (\d+) (\d+)\b", r"\1 \2.\3", name)
    name = re.sub(r"\b(SWE-\d+) (\d+)\b", r"\1.\2", name)

    if tag:
        name = f"{name} ({tag.capitalize()})"
    return name


def parse_model_display(model: str) -> tuple[str, str]:
    if model in MODEL_BRANDS:
        return MODEL_BRANDS[model]
    parts = model.split("/")
    name = _format_model_name(parts[-1])
    model_part = parts[-1].lower()
    for brand, provider in [
        ("gemini", "Google"),
        ("gemma", "Google"),
        ("claude", "Anthropic"),
        ("gpt", "OpenAI"),
        ("qwen", "Alibaba"),
        ("deepseek", "DeepSeek"),
        ("glm", "Zhipu"),
        ("hy", "Tencent"),
        ("inkling", "Thinking Machines"),
        ("mimo", "Xiaomi"),
        ("minicpm", "OpenBMB"),
        ("kimi", "Moonshot"),
        ("minimax", "MiniMax"),
        ("muse", "Meta"),
        ("nemotron", "NVIDIA"),
        ("grok", "xAI"),
        ("mercury", "Inception"),
        ("longcat", "LongCat"),
    ]:
        if brand == "hy":
            if re.search(r"hy\d", model_part):
                return (name, provider)
        elif brand in model_part:
            return (name, provider)
    if len(parts) > 1:
        raw_provider = parts[0]
        return (name, _PROVIDER_CANONICAL.get(raw_provider.lower(), raw_provider))
    return (name, "Other")


@lru_cache(maxsize=None)
def _load_packaged_asset(filename: str) -> str:
    """加载包内网页静态资源（模板与编译后的 Tailwind 样式，随 wheel 打包）。"""
    try:
        return importlib.resources.files("tshu").joinpath(filename).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SystemExit(f"找不到网页资源：tshu/{filename} 缺失，请重新安装 tshu")


def render_html(
    reports: list[ModelReport],
    variants_by_model: dict[str, list[ModelReport]] | None = None,
) -> str:
    ranked = sorted(reports, key=lambda r: r.tshu_score)
    model_entries = []

    for i, report in enumerate(ranked, start=1):
        display_name, provider = parse_model_display(report.model)
        tier_str = report.tier or classify_tier(report.tshu_score)
        tier_cls = "t1" if "人话" in tier_str else ("t2" if "黑话" in tier_str else "t3")

        def _build_worst(rpt: ModelReport) -> list[dict]:
            items = []
            if getattr(rpt, "worst", None):
                for item in rpt.worst[:2]:
                    items.append({
                        "task_id": getattr(item.task, "id", str(item.task)),
                        "prompt": getattr(item.task, "prompt", ""),
                        "score": round(float(item.metrics.tshu_score), 1),
                        "response": item.sample.response[:240] + ("..." if len(item.sample.response) > 240 else ""),
                    })
            return items

        worst_items = _build_worst(report)

        variants_data = []
        if variants_by_model and report.model in variants_by_model:
            for v in variants_by_model[report.model]:
                v_tier = v.tier or classify_tier(v.tshu_score)
                variants_data.append({
                    "effort": v.reasoning_effort or "默认",
                    "tshu_score": round(v.tshu_score, 2),
                    "ci_lower": round(v.ci_lower, 2),
                    "ci_upper": round(v.ci_upper, 2),
                    "tier": v_tier,
                    "metrics": {k: round(v.metrics[k], 1) for k in METRIC_LABELS},
                    "style_profile": v.style_profile,
                    "worst": _build_worst(v),
                })

        model_entries.append({
            "rank": i,
            "model": report.model,
            "name": display_name,
            "provider": provider,
            "effort": report.reasoning_effort or "默认",
            "tier": tier_str,
            "tier_cls": tier_cls,
            "tshu_score": round(report.tshu_score, 2),
            "ci_lower": round(report.ci_lower, 2),
            "ci_upper": round(report.ci_upper, 2),
            "route_note": report.route_note or "",
            "metrics": {k: round(report.metrics[k], 1) for k in METRIC_LABELS},
            "style_profile": report.style_profile,
            "worst": worst_items,
            "effort_variants": variants_data,
        })

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "models": model_entries,
    }
    # "</" 转义防止 JSON 内出现 </script> 提前闭合脚本标签
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = _load_packaged_asset("web_template.html")
    css = _load_packaged_asset("web_tailwind.css")
    return template.replace("__TAILWIND_CSS__", css).replace("%%TSHU_DATA%%", data_json)


def run_scoring(
    tasks_path: str | Path,
    runs: list[str | Path],
    out_dir: str | Path = "reports",
    html_path: str | Path = "web/index.html",
) -> list[ModelReport]:
    """执行批量打分并生成 JSON、Markdown 战报与 HTML 榜单。"""
    tasks = load_tasks(tasks_path)
    grouped = load_samples_grouped(runs)
    all_reports = [score_model(model, samples, tasks) for (model, _effort), samples in grouped.items()]
    if not all_reports:
        raise SystemExit("没有可打分的样本")

    reports, variants_by_model = group_best_effort_reports(all_reports)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "model": r.model,
            "reasoning_effort": r.reasoning_effort or "默认",
            "tier": r.tier or classify_tier(r.tshu_score),
            "n_samples": r.n_samples,
            "route_note": r.route_note,
            "tshu_score": r.tshu_score,
            "open_score": r.open_score,
            "body_score": r.body_score,
            "ci_lower": r.ci_lower,
            "ci_upper": r.ci_upper,
            "opening_entropy": r.opening_entropy,
            "metrics": r.metrics,
            "style_profile": r.style_profile,
            "worst": [
                {
                    "task_id": item.task.id,
                    "tshu_score": item.metrics.tshu_score,
                    "response": item.sample.response,
                }
                for item in r.worst
            ],
        }
        for r in reports
    ]
    (out / "scores.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "report.md").write_text(render_markdown(reports), encoding="utf-8")

    html_out = Path(html_path)
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(render_html(reports, variants_by_model=variants_by_model), encoding="utf-8")

    for report in sorted(reports, key=lambda r: r.tshu_score):
        rprint(
            f"[bold]{report.model:<28}[/bold] "
            f"[dim]{(report.reasoning_effort or '默认'):<6}[/dim] "
            f"[dim]{report.tier:<11}[/dim] "
            f"TshuScore [cyan]{report.tshu_score:>6.2f}[/cyan] "
            f"[{report.ci_lower:.2f}, {report.ci_upper:.2f}]  样本 {report.n_samples}"
        )
    logger.success(f"已写出 {out/'scores.json'}、{out/'report.md'}、{html_out}")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="TshuBench 打分器")
    parser.add_argument("--tasks", default="tasks/eval_suite_v2.jsonl")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="reports")
    parser.add_argument("--html", default="web/index.html")
    args = parser.parse_args()
    run_scoring(args.tasks, args.runs, args.out, args.html)


if __name__ == "__main__":
    main()
