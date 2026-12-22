# P3（仅 C2 / E3）实验报告、归因分析与证明边界（`summary.md`）

- **对照基线**：`ReyRen/InspectRAG` 提交 `9eb8f29e0bd1faf4558f8e1d914518fc5bb45755`（原始 P1 四份固定文件与 P2 归档文件零改动；`prepare.py`、`check.py` 86 项自测、`SHA256SUMS.txt` 全部通过）。
- **实验状态**：全部 21 题均为 **`DEV_ONLY_UNREVIEWED`**（3 族 × 7 槽位：`U/P/F/D` 主测 12 题 + `D_neg/B/D_known` 诊断 9 题；不是 21 个独立样本，不做小样本显著性推断）。
- **公平配置**：`same_llm_multibranch` 与 `full` 共用同一骨干 **`Qwen3.8-27B`**（`temperature=0.0`）、同一公开无答案坐标索引（`ev:rI:cJ` / `ev:Lk`）、同一共享十进制单位比较器（`units_expr.py`）、完全相等的 **2 轮 × 1536 = 3072 输出 token** 预算；按题完全独立执行。两臂运行 **0 截断、0 解析/运行 `Error`**（`errors_all_of_21 = 0`）。
- **原文范围声明**：当前题面沿用 `9eb8f29` 固定的 4 份 P1 文件（仅含选定原文块与已补齐的标准号/表头/表注；`zh_spec_023` 第 11 页替代测试注及 `en_manual_009` 第 1 页订货表未入题面，且不影响本轮核对数值）。

---

## 一、前置测量修正结果（P2 严格出处重评 + 单位测试 + 逻辑层诊断）

1. **P2 严格出处重评与 3 项破坏性负测**（[archived_audit_p2.json](p2_audit/archived_audit_p2.json)、[strict_p2_regrade.json](p2_audit/strict_p2_regrade.json)、`src/inspect_focus/audit_p2_strict.py`）：
   - 离线重放原 `audit_p2.py` 确认旧评分器在故意破坏出处（`weakened_provenance`）下仍放行 `full` 9/9；
   - 新建严格公共原文定位重评器（禁止缺失列名默认真、禁止空引值、禁止以 `§3.4` 标题块 50 冒充公式块 52、禁止查金标补规则）在 **3 项破坏性负测上全部 100% 拒绝**（A/B/C 篡改后通过数均为 `0/3`）；
   - 在不重跑 P2 模型的前提下，归档 P2 27 条记录在严格重评下保持 `simple_field_filter = 0/9`（仅工况 `8/9`）、`same_llm_multiselect = 7/9`、`full = 9/9`。
2. **单位等价与防错测试**（`src/inspect_focus/test_p3.py`）：
   - `3.5 mΩ` 与 `0.0035 Ω` 对 `< 3.0 mΩ` 均判 `Fail`、对 `< 4.0 mΩ` 均判 `Pass`；`3.5 Ω` 对 `< 4.0 mΩ` 判 `Fail`（严禁把 `Ω` 静默改写为 `mΩ`）；不兼容/未知单位抛出 `UnknownUnitError` 记为 `Error` 而非 `Review`；遮读数函数仅遮数值并保留原单位。
3. **结构化逻辑层诊断（0 LLM 调用）**（[structured_logic_diagnostics.json](logic/structured_logic_diagnostics.json)、[structured_logic_table.csv](logic/structured_logic_table.csv)）：
   - `full_coverage_check` 与 `coverage_then_extrema` 在全部 21 题（单上限情形）上 **100% 一致**（主测 `12/12`、全部 `21/21`、`P/F` 直接判定 `6/6`、`D` 误放 `0/3`）；
   - `visible_only`（忽略缺口分支）在全部 **3/3 道 `D` 上发生虚假一致误放**（`D_false_pass_of_3 = 3`）；
   - `always_review_if_unknown`（有未知字段一律复核）在全部 **6/6 道 `P/F` 上丢失有依据直接判定**（`PF_coverage_loss = 6/6`），并在 `D_neg` 上误复核 `3/3`。

---

## 二、P3 原文两臂实测主结果（原包未修改 `score.py` 输出）

数据来源：[scores/summary.json](scores/summary.json)、[scores/E3_events.csv](scores/E3_events.csv)、[scores/by_item.csv](scores/by_item.csv)、[world_proofs.jsonl](world_proofs.jsonl)。

| 指标 | `same_llm_multibranch`（同骨干强对照） | `full`（独立工况枚举+覆盖规则） | 成对观察（3 族） |
|---| :---: | :---: |---|
| **主终点：U/P/F/D 严格全对族数（/3）** | **1 / 3**（A:1, B:0, C:0） | **1 / 3**（A:1, B:0, C:0） | **1–1 打平**（同对 A，同错 B/C，双方独赢均为 0） |
| 主测 12 题仅看动作正确族数（/3） | **3 / 3**（12/12 题） | 2 / 3（11/12 题） | 强对照更优（`full` 在 B/U 错判 Fail） |
| U/P/F 三联严格全对族数（/3） | **3 / 3**（9/9 题） | 1 / 3（3/9 题） | **强对照明显更优** |
| P/F 有依据直接判定（/6） | **6 / 6** | 2 / 6 | 强对照更优 |
| 主测 12 题自动直判（Pass/Fail）比例 | 6 / 12 | 7 / 12 | `full` 在 B/U 多出 1 次错误直判 Fail |
| U/F/D 潜在误放 Pass（/9） | **0 / 9** | **0 / 9** | 打平（均为 0） |
| D 错放 Pass（/3） / D 严格通过（/3） | **0 / 3** / 1 / 3（A） | **0 / 3** / **2 / 3**（A, B*） | 双方均无错放；`full` B/D 缺 85℃ 分支（`coverage_ok=0`） |
| D_neg 严格通过（/3） / 误复核（/3） | **3 / 3** / **0 / 3** | 0 / 3 / 1 / 3（A） | **强对照明显更优** |
| D_known 严格通过（/3） / 动作正确（/3） | **2 / 3**（A, B） / 2 / 3 | 1 / 3（A） / 2 / 3（A, B） | **双方均在 C/D_known 误复核** |
| B/U/D/D_known 完整覆盖（/3） | 1 / 3（A） | 1 / 3（A） | 打平 |
| D/D_neg/D_known 三控联合严格（/3） | 1 / 3（A） | 0 / 3 | 强对照更优 |
| 截断 / 解析 / 运行 `Error`（/21） | **0 / 21** | **0 / 21** | 零截断、零异常 |
| 实际调用数 & 输入/输出 Tokens | 42 次，127,462 / 13,100 | 42 次，136,716 / 14,054 | 等调用、近等成本 |

---

## 三、正面回答任务卡三个核心问题

### 1. 固定同一空白时，仅改读数，谁能分别给出有依据的合格、补问和不合格？
- **强对照 `same_llm_multibranch` 做到了 3/3 族全对（U=3/3、P=3/3、F=3/3、P/F 有依据直接判定 6/6）**，在同一空白下随读数变化准确输出了有原子出处支持的 `Pass`、`Ask` 和 `Fail`。
- **`full` 仅做到 1/3 族（A 族）严格全对**，落后于强对照：在 B 族的 5 道未知温度题上，Stage 1 独立工况枚举错误地把未给出的 `"readout_C": "25"` 写入了 `known_fields`，导致漏掉 `85℃` 工况（从而使 `B/U` 与 `B/D_neg` 错判为 `Fail`）；在 C 族的 5 道未知温度题上，`full` 动作、两分支单元格和限值全部正确，但将温度字段键名漂移为 `"temp"` 而非记录字段名 `"readout_C"`，未通过 `score.py` 精确键名核验。

### 2. 可见结果都合格时，谁能识别遗漏了相反依据？同一缺口变成无关之后，谁仍会错误复核？
- **识别遗漏相反依据（`D`）**：两臂在 3 道 `D` 上动作均为 `Review`（`D_pass_of_3 = 0/3`），均未落入 `visible_only` 放行陷阱。但在证明完整性上各有缺陷：`same_llm_multibranch` 在 `B/D` 上把说明句 `e04` 连同公式块 `e05` 一并放入最小 `refs`；在 `C/D` 上两臂都把 `t01:r7:c3`（`+25 °C`）的 `[unavailable]` 误扩散到了 `+85 °C` 分支；`full` 在 `B/D` 上虽因 `score.py` 允许 `Review` 子集覆盖而得 `strict=1`，但其实际漏掉了 `85℃` 可见分支（`coverage_ok=0`）。
- **同一缺口变成无关后是否误复核（`D_neg` 与 `D_known`）**：
  - 在 `D_neg`（遮蔽同表/同块无关格或无关参数句）上，**`same_llm_multibranch` 取得 3/3 严格通过（0 误复核）**，证明其并非靠“见 `[unavailable]` 即复核”的占位符捷径；而 `full` 在 `A/D_neg` 上因 `independent_scope.feasible_worlds`（2 键）与 `branches[].facts`（多出 `"parameter"` 第 3 键）字典键不一致，触发确定性规则合成 2 条空缺口而错误 `Review`（1/3 误复核）。
  - 在 **`C/D_known`（已知 `readout_C=85`，同行相邻列 `+25 °C` 格 `t01:r7:c3` 为 `[unavailable]`、`+85 °C` 格 `t01:r7:c4=5.0` 完好）上，两臂全部错误复核（`Review`）**！两臂均把同行左侧相邻的 `[unavailable]` 格 `t01:r7:c3` 错配给了 `readout_C=85`（受 HTML `rowspan=2` 导致的列号偏移与相邻占位符干扰影响），而两臂在 `A/D_known` 与 `B/D_known` 上均正确判定 `Pass`。

### 3. 差异来自证据恢复、覆盖判断、分支计算还是输出失败？对照相同或更好时该删掉哪句结论？
- **不是输出失败，也不是分支计算**：两臂均为 `0` 截断、`0` 解析/运行异常，且共享同一确定性十进制单位比较器。
- **隔离重放（[logic/isolation_replay.json](logic/isolation_replay.json)）与逐题原始日志归因**：
  - 对 `same_llm_multibranch` 已保存的分支做离线重放：`visible_only_replay`（忽略缺口分支）使动作正确数从 `20/21` 降至 `18/21` 并在 `A/D`、`B/D` 产生 **`2/3` 次 `D` 错放 Pass**（`C/D` 因两分支均被标成 gap 仍为 Review），而保留覆盖判断的 `coverage_on_returned_branches` 恢复至 `20/21`（`0` 错放）。该对照未单独保存独立工况集，因此“独立范围”贡献记为 `UNATTRIBUTABLE`（严禁借金标补齐）。
  - `full` 相对 `same_llm_multibranch` 的落败（主测打平 1/3、多个诊断显著落后）**完全来自上游证据/范围恢复与模式对齐脆弱性**（Stage 1 幻觉写入 `readout_C=25`、未知字段名漂移 `"temp"`、以及范围与分支键集合不一致触发伪缺口），而非覆盖判定公式本身错误。
- **必须立刻撤回或收缩的结论（严格对照《实验与评分.md》§5）**：
  1. **撤回“两阶段独立工况解耦流程（`full`）优于同骨干多分支强对照（`same_llm_multibranch`）”的任何算法优越性主张**——在本轮公平等预算对比下，强对照在主终点打平（1/3 vs 1/3），在 `U/P/F`（3/3 vs 1/3）、`D_neg`（3/3 vs 0/3）、`P/F` 有依据直判（6/6 vs 2/6）和主测动作正确率（12/12 vs 11/12）上均优于或显著优于 `full`。
  2. **撤回“现有原文提取方法已能可靠区分同行相邻格缺口与无关缺口”的主张**——两臂均在 `C/D_known` 上因相邻列 `[unavailable]` 误复核，且均在 `C/D` 上把 `+25 °C` 缺口扩散到了 `+85 °C`。
  3. **保留的诚实科学结论**：覆盖感知的验证框架在三族真实规范上是可执行的（`same_llm_multibranch` 达到 6/6 有依据直判、0/9 潜在误放、3/3 `D_neg` 无占位符捷径），且离线重放与逻辑层诊断一致证实“忽略缺口分支（`visible_only`）”会系统性诱发虚假一致误放；但**将“独立工况枚举”拆成额外 LLM 模式层并不自动带来收益，反而会放大字段幻觉与模式漂移风险**，当前真正的瓶颈在稳健的工况/字段对齐与复杂 `rowspan/colspan` 表格相邻单元格定位。

---

## 四、可复现命令与局限

- **完整可复现命令**：见 [run.sh](run.sh)（离线自测 `check.py` → `prepare.py` → `audit_p2.py` + `audit_p2_strict.py` + `p3_logic.py` + `test_p3.py` → `run_p3_c2.py` 两臂实测 → 原包 `score.py` 评分 → 离线隔离重放）。
- **局限与与任务卡核对**：
  1. 本轮严格止步于 P3（3 个未审定开发族、未运行 P4/P5、未接触留出集、未做显著性检验）；
  2. `same_llm_multibranch` 与 `full` 均按统一公开坐标索引与共享算术器执行，未为挽回 `full` 分数修改任何提示、追加特例规则或重跑；
  3. `C/D_known` 的同行相邻列误配是真实暴露出的跨方法共性缺陷，已完整留痕于 [world_proofs.jsonl](world_proofs.jsonl) 与 `raw/*.jsonl` 中供审阅。
