# P00 版本核对、环境检查与包内/待写代码边界记录

- **执行日期**：2026-12-17
- **参考提交（`nextplan/configs/plan.json` `base_sha`）**：`76afa3c538585e9767f74e45ac8b9bd20b5381ba`
- **本地工作区（`E:\Projects\InspectRAG`）当前提交**：`76afa3c538585e9767f74e45ac8b9bd20b5381ba`（`git status -sb`: `## main...origin/main`，与参考提交 **0 差异**，无未提交改动）
- **计算节点（Server `230`: `/storage-md0/renyuan/InspectRAG`）**：无 `.git` 目录，文件与 `76afa3c` 同步一致；离线分发包解压于独立隔离目录 `/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c`（本地副本置于 artifact scratch 目录，未混入仓库工作区）。
- **独立 v3 实验工作目录与进度副本**：`results/inspect_v3/` 与 `results/inspect_v3/progress.csv`（保留旧版 `results/evaluated_samples.jsonl`、`results/raw_traces/`、`results/tables/`、`results/figures/` 完整不动）。

---

## 1. 与 `76afa3c` 入口、题库与输出字段对照

| 模块 | `76afa3c` 仓库现状 | `nextplan`（v3）契约差异与兼容策略 |
| :--- | :--- | :--- |
| **主入口** | `src/run_all_experiments.py`（`--stage index_only \| pilot \| all`） | 保留旧入口不动；新建独立入口 `src/run_inspect_v3.py`（`--plan ... --stage audit\|index\|pilot\|freeze\|infer\|score\|report`，支持 `--offline --resume --limit --lang --seed`）及 `src/inspect_v3/` 包。 |
| **题库文件** | `datasets/benchmark/inspect_rag_bench_{zh,en}.jsonl`（`300 ZH + 150 EN = 450` 题，`v1.1`），`v1_0_original/` 留档，`v1_1_audit_changelog.jsonl` | 185 条 Tier-3 题面 `query_sha256` 与 `nextplan/seeds/bridge_review_queue.csv` 100% 匹配（`verify.py --repo` 已验证通过）。现有 450 题仅作历史回放与开发诊断（`development_diagnostic_only`），新增盲审脱敏 ID、来源簇划分及独立盲测隔离。 |
| **索引与证据粒度** | `src/indexing/bi_bridge_index.py` 按标题拼块（`10,510` 块），仅保留 chunk 级 `page` / `pages_spanned` / `model_scope` | 保留旧索引作基线；后续 P02–P03 新增原子级定位 `(document_sha256, doc_id, pdf_page, block_idx, table_id, row_key, col_key, char_span, span_sha256)` 与显式跨页续表/脚注保留。 |
| **预测轨迹与渲染日志** | `results/raw_traces/{zh,en}_<method>.jsonl`（含 `retrieved_chunks`, `actual_input_chunks`, `max_completion_tokens`, `finish_reason`, `code_version`） | 历史轨迹保持不动；新轨道（P02+）新增不可变前缀快照 `h2_frozen.jsonl`、实际可见原子渲染日志 `render_trace.jsonl`、分支计算日志 `branches.jsonl` 及冷/暖缓存延迟分离日志 `costs.csv`。 |
| **评测器** | `src/evaluation/evaluator.py`（`tea_rule == tea`，Judge 提示含具体数字示例引发 6,449/8,550 锚定） | 保留旧评测器兼容旧结果；v3 评分器移除所有示例数值，改用程序化结构指标（条款、依赖、单位、比较符、限值、证据重放、选择性风险覆盖与簇配对检验）。 |

---

## 2. 离线自测命令、退出码与产物路径

所有自测均在零 GPU、零模型调用条件下执行（Python `3.13.2`）：

| 测试项 | 实际执行命令 | 退出码 | 输出存证 |
| :--- | :--- | :---: | :--- |
| 分发包完整性 | `sha256sum -c SHA256SUMS.txt`（在解压根目录） | `0` | `results/inspect_v3/p00/sha256_check.txt` |
| 10 组工具+仓库对齐自测 | `/storage-md0/renyuan/.venvs/inspectrag/bin/python nextplan/tools/verify.py --repo /storage-md0/renyuan/InspectRAG` | `0` | `results/inspect_v3/p00/verify_output.txt` |
| 最小补证示例 | `/storage-md0/renyuan/.venvs/inspectrag/bin/python nextplan/tools/minimum_request.py --file nextplan/configs/unknown_phase_demo.json` | `0` | `results/inspect_v3/p00/minimum_request_demo.json` |
| 进度表初始化 | `/storage-md0/renyuan/.venvs/inspectrag/bin/python nextplan/tools/step.py --init /storage-md0/renyuan/InspectRAG/results/inspect_v3/progress.csv` | `0` | `results/inspect_v3/p00/step_init.txt` |

---

## 3. 环境与端点检查（零密钥记录）

- **本地 Windows 主机**：无完整 Python 环境（仅 Microsoft Store 占位符），用于 Git 管理与文档编辑；全部 Python 执行与全量语料访问在计算节点 `230` 完成。
- **Server `230` Python 环境**：`Python 3.13.2`（`/storage-md0/renyuan/.venvs/inspectrag/bin/python`），核心依赖齐全（`numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `networkx 3.7`, `rank-bm25 0.2.2`, `httpx 0.29.0`, `openai 3.69.1`, `PyYAML 6.0.5`, `matplotlib 3.11.2`, `seaborn 0.13.2`）。
- **GPU 与本地/远端端点状态**（未传密钥的只读探活，不记录任何 API Key）：
  - Server `230`：8× RTX 3090 24GB（GPU 0,2,3,4,5 空闲；GPU 6/7 运行 `bge-reranker-v2-m3` `:18083` HTTP `200` 与 `bge-m3` `:18084` HTTP `200`）。
  - Server `66`：`:19502/:19503/:19510/:19511` 可达（HTTP `401`，需授权头，当前未调用）。
  - Server `67`：`:19502/:19503` 已按规范停机释放（HTTP `000`），P00/P01 离线阶段无需拉起。

---

## 4. 包内已有工具 vs. 待编写生产代码边界

- **包内已有（仅用于契约验证/离线评分/规划辅助）**：`tools/{verify,step,make_pilot,check_pilot,minimum_request,paired,cost_report}.py`、`atr/preflight_atr.py`、`external/score_external.py`、`bridge/{cop_plan,score_bridge}.py`、`selective/selective.py`。
- **仓库待实现生产代码（`src/run_inspect_v3.py` & `src/inspect_v3/`）**：
  - P01：`audit_p01.py`（450 题统一审计、H2 185 题盲审材料与零模型诊断预筛、查重、来源簇隔离拆分器）与 `run_inspect_v3.py --stage audit`；
  - P02–P06：原子级抽取（`atoms.py`）、BM25/规则/互引简单基线与四级内容哈希缓存、H1 条件适用性与 ATR 适配、E3 外部手册转换与坐标保留、H2 不可变前缀快照与 CoP-inspired/打乱边对照、H3 白名单十进制分支求值与选择性风险校准；
  - P07–P08：冻结清单哈希校验、正式盲测推理、簇配对统计与全部论文表格。
