from tshu.models import Sample, Task, classify_tier
from tshu.score import compute_bootstrap_ci, primary_profile, render_html, render_markdown, score_model


def test_classify_tier():
    assert classify_tier(9.99) == "人话级"
    assert classify_tier(10.0) == "黑话级"
    assert classify_tier(13.99) == "黑话级"
    assert classify_tier(14.0) == "天书级"


def test_primary_profile_picks_top_metrics():
    metrics = {"cci": 1.0, "fmt": 0.0, "enu": 30.1, "tic": 5.0, "cvd": 12.0, "hed": 25.5}
    profile = primary_profile(metrics)
    assert "ENU 报菜名与堆砌(30.1)" in profile
    assert "HED 防御性叠甲(25.5)" in profile
    assert "CVD" not in profile


def test_bootstrap_ci_single_value():
    lower, upper = compute_bootstrap_ci([10.0])
    assert lower == 10.0
    assert upper == 10.0


def test_bootstrap_ci_identical_values():
    lower, upper = compute_bootstrap_ci([5.0, 5.0, 5.0, 5.0])
    assert lower == 5.0
    assert upper == 5.0


def test_bootstrap_ci_range():
    scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    lower, upper = compute_bootstrap_ci(scores, n_bootstrap=500, seed=42)
    assert 1.0 <= lower <= 5.5
    assert 5.5 <= upper <= 10.0
    assert lower <= upper


def test_score_model_records_reasoning_effort():
    task = Task(
        id="t1",
        scenario="code_review_bug_triage",
        register="chat",
        trap_type="explicit_bound",
        max_chars=120,
        prompt="测试问题？",
        verdict_anchors=["直接改"],
        actionable_entities=["改这里"],
    )
    tasks = {"t1": task}
    sample_low = Sample(task_id="t1", model="custom/sonnet", response="直接改。", reasoning_effort="low")
    sample_legacy = Sample(task_id="t1", model="auto/gemini-4-argon", response="直接改。")
    r_low = score_model("custom/sonnet", [sample_low], tasks, n_bootstrap=50)
    r_legacy = score_model("auto/gemini-4-argon", [sample_legacy], tasks, n_bootstrap=50)
    assert r_low.reasoning_effort == "low"
    assert r_legacy.reasoning_effort == "medium"
    md = render_markdown([r_low, r_legacy])
    html_doc = render_html([r_low, r_legacy])
    assert "| 思考档位 |" in md
    assert "| 开口扣分 | 正文扣分 |" in md
    assert "- 思考档位：low" in md
    assert "思考档位" in html_doc
    assert "CCI" in html_doc
    assert "medium" in html_doc


def test_parse_model_display_new_brand_mappings():
    from tshu.score import parse_model_display
    assert parse_model_display("amd-cloud/Gemma-4-31B-IT")[1] == "Google"
    assert parse_model_display("amd-cloud/Hy4-flash")[1] == "Tencent"
    assert parse_model_display("amd-cloud/Inkling-2-Mini")[1] == "Thinking Machines"
    assert parse_model_display("amd-cloud/MiMo-V2.6-Flash")[1] == "Xiaomi"
    assert parse_model_display("amd-cloud/MiniCPM-V-4.7-1B")[1] == "OpenBMB"
    assert parse_model_display("amd-cloud/MiniCPM5-2B")[1] == "OpenBMB"


def test_parse_model_display_hy_prefix_only():
    from tshu.score import parse_model_display
    assert parse_model_display("amd-cloud/Hy4-flash")[1] == "Tencent"
    assert parse_model_display("tencent/hy3")[1] == "Tencent"
    assert parse_model_display("tencent/hy4-preview")[1] == "Tencent"
    assert parse_model_display("google/gemini-4-hydrogen")[1] == "Google"


def test_parse_model_display_hy_requires_digit():
    from tshu.score import parse_model_display
    assert parse_model_display("amd-cloud/Hy4-flash")[1] == "Tencent"
    assert parse_model_display("other/hydra-7b")[1] == "other"
    assert parse_model_display("other/hybrid-70b")[1] == "other"
    assert parse_model_display("google/gemini-4-hydrogen")[1] == "Google"


def test_parse_model_display_formatting_and_providers():
    from tshu.score import parse_model_display

    cases = [
        ("codex/gpt-6.2-sol", ("GPT-6.2 Sol", "OpenAI")),
        ("codex/gpt-6.3-astra", ("GPT-6.3 Astra", "OpenAI")),
        ("codex/gpt-5.6-luna", ("GPT-5.6 Luna", "OpenAI")),
        ("codex/gpt-6-astra", ("GPT-6 Astra", "OpenAI")),
        ("amd-cloud/DeepSeek-V4.1-Flash", ("DeepSeek V4.1 Flash", "DeepSeek")),
        ("amd-cloud/GLM-5.3-Flash", ("GLM-5.3 Flash", "Zhipu")),
        ("amd-cloud/MiMo-V2.6-Flash", ("MiMo V2.6 Flash", "Xiaomi")),
        ("amd-cloud/MiniCPM-V-4.7-35B-A3B", ("MiniCPM-V 4.7 35B A3B", "OpenBMB")),
        ("amd-cloud/MiniCPM5-2B", ("MiniCPM5 2B", "OpenBMB")),
        ("minimax/minimax-m3", ("MiniMax M3", "MiniMax")),
        ("longcat/longcat-2.5", ("LongCat 2.5", "LongCat")),
        ("amd-cloud/Gemma-4-31B-IT", ("Gemma 4 31B IT", "Google")),
        ("google/gemma-4-31b-it:free", ("Gemma 4 31B IT (Free)", "Google")),
        ("nvidia/nemotron-3.5-super-vl:free", ("Nemotron 3.5 Super VL (Free)", "NVIDIA")),
        ("opencode-go/claude-haiku-5-5", ("Claude Haiku 5.5", "Anthropic")),
        ("devin/swe-2-1", ("SWE-2.1", "Devin")),
        ("devin/swe-2-flash", ("SWE-2 Flash", "Devin")),
        ("inception/mercury-3", ("Mercury 3", "Inception")),
        ("reflection/beam", ("Beam", "Reflection")),
        ("stepfun/step-5-preview", ("Step 5 Preview", "StepFun")),
        ("xai/grok-4.7", ("Grok 4.7", "xAI")),
    ]
    for model_id, expected in cases:
        assert parse_model_display(model_id) == expected
