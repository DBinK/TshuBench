---
name: tshubench-eval
description: TshuBench（天书榜）大模型评测与社区贡献指南。仅在用户显式要求执行天书榜评测、或通过提示词/斜杠命令调用时使用；不要从一般开发或代码对话上下文自动触发。
license: MIT
compatibility: 需要 uv/uvx 与 Python 3.10+
metadata:
  author: DBinK
  version: "0.2.0"
---

# TshuBench · 天书榜评测技能

## 什么是 TshuBench（天书榜）

**TshuBench（天书榜）** 是一个专门量化中文大模型工程回答中「不说人话」与结构膨胀的确定性 AST 评测基准（无 LLM 裁判，Zero-LLM）：
- **六维病灶**：长链推演（CCI）、排版膨胀（FMT）、报菜名（ENU）、套话模板（TIC）、决断推延（CVD）、防御叠甲（HED）。
- **评分机制**：共 36 道工程场景题，采用反向扣分制，分数越低越讲人话（0 分为未检出病灶）。
- **准入与排位**：仅收录在 [models.dev](https://models.dev) 可查到公开元数据的模型；同模型若有多个思考档位，主榜取天书指数最低的档位上榜，展开可看全档位对比。

## 执行流程

1. **确认目标模型与思考档位**
   - 确认用户要评测的模型 ID（须能在 `models.dev` 查到公开元数据）及思考档位（`minimal` / `low` / `medium` / `high` / `none`）。

2. **检查 API 凭证（缺失则主动询问）**
   - 检查环境变量中是否已存在对应的 API Key（如 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY`、`OPENROUTER_API_KEY` 等）与接口地址。
   - **重要**：如果环境变量中没有找到可用密钥，必须主动向用户询问 API Key 与 Base URL，拿到后再继续，不得直接报错退出。

3. **运行 36 题全量评测（逐模型单独调用）**
   - 每个模型单独跑一次、单独成文（36 题全量耗时长，不要把多个模型塞进同一次长调用后才统一处理）；仓库外已发布版本用 `uvx` 免安装执行（内置 36 题数据集），仓库目录（或 PR 分支 worktree，见下）内用 `uv run tshu run ...`。注意：已发布版 `tshu run` **没有** `--out <file>`，输出是 `--out-dir <dir>` 下的扁平文件 `safe_name(model).jsonl`：
     ```bash
     uvx --refresh --from git+https://github.com/DBinK/TshuBench tshu run \
       --model "<provider/model>" \
       --base-url "<base_url>" \
       --api-key-env "<ENV_VAR_NAME>" \
       --out-dir "/tmp/tshu_raw"
     ```
   - 非默认思考档位另传 `--reasoning-effort <effort>`（或在模型名后写 `model:effort`，解析限制见下方坑点）。
   - 跑完后把扁平输出**重命名/整理**到仓库约定路径 `runs/<provider>/<model_slug>_<effort>.jsonl`：全部小写，模型标识中的 `/` 与 `:` 改为 `-`，`<provider>` 取 models.dev 上的 provider 段，`<effort>` 用实际档位（如 `low`/`medium`/`high`/`default`）。例：`openrouter/google/gemma-4-31b-it:free` → `runs/openrouter/google-gemma-4-31b-it-free_<effort>.jsonl`。
   - **并发**：一般默认并发以目标接口的限流政策和用户要求为准；当用户要求串行、或实测出现共享池 429 时，将 `--concurrency` 设为 1。
   - **含冒号的模型 ID 坑点（已修复，仅在 PR 分支，尚未合并/发布）**：已发布版上游按第一个 `:` 切分 `model:effort`，会把 OpenRouter `:free` 变体（如 `openrouter/google/gemma-4-31b-it:free`，models.dev 上 provider 为 `openrouter`）的 `:free` 误当档位并实际请求被剥掉 `:free` 的错误模型。修复在 PR #12 分支 `fix/runner/free-suffix-incremental`（**尚未合并**）：在此场景下在该 PR 分支的 worktree 里用 `uv run tshu ...` 运行，不要用已发布版/uvx 跑这类 spec；也绝不能默默接受被剥掉 `:free` 的模型 ID 开始评测。
  - **已发布版写入行为**：采样在全部 36 题完成后才一次性写出输出，Rich 进度条在非 TTY（后台运行）下被禁用，后台跑时没有逐条进度，被杀掉的运行会丢失该模型的全部样本。逐条 append+flush、逐条完成日志与断点续跑只在 PR #12 分支（**尚未合并**）的 worktree 中可用；用已发布版/uvx 时不要指望中途落盘或续跑。
  - **PR 分支断点续跑用法**：在 PR 分支 worktree 里以相同模型、相同思考档位、相同 `--out-dir`（同一输出文件）和相同采样配置重跑同一条 `tshu run` 命令即可续跑——`response` 非空的行视为已完成并跳过，其余题继续跑并逐条 append。续跑前会校验已有行的完整运行配置（模型/档位、非空且一致的 suite_hash、temperature、单独记录的基础预算 `requested_max_tokens`；截断重试放大后的实际预算不参与判定）：题集、温度、基础预算任一不一致，或旧文件缺 suite_hash/基础预算（未知配置），或本次缩小 `--limit` 导致范围外已有行，都会直接报错并**原样保留原文件**，不会截断、混写或删除数据；遇到这种拒绝时改用新的输出路径/目录重跑，不要指望自动合并旧文件。

4. **本地完整性校验与试算**
   - 评分前先对整理后的 `runs/<provider>/<model_slug>_<effort>.jsonl` 做完整性核对：实际行数 = 36 且每条 `response` 非空（区分「空行/失败样本」与真完成），行数不足或存在空回复先重跑补齐，不要直接拿去打分。
   - 运行自检命令（在整理后的 `runs/` 文件上打分）：
     ```bash
     uvx --refresh --from git+https://github.com/DBinK/TshuBench tshu score \
       "runs/<provider>/<model_slug>_<effort>.jsonl" \
       --out /tmp/tshu_verify
     ```
   - 确认输出报告显示 `样本 36`，无缺题、无截断报错，且未修改既有数据。

5. **汇报结果与引导提交 PR**
   - 向用户汇报该模型的天书指数、95% 置信区间、所属梯队与六维扣分概况。
   - 引导用户向 `DBinK/TshuBench` 提交 Pull Request（仅新增 `runs/<provider>/<model_slug>_<effort>.jsonl`），CI 会自动校验并在 PR 评论区回复评测报告预览。
   - 若协助用户创建 PR，正文须按仓库 `.github/pull_request_template.md` 模板填写模型标识、推理档位、非默认采样参数、API 供应商/渠道（开源或本地部署需注明权重来源与量化精度）及自检清单。
