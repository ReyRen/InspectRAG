# P3 复核勘误与纠正后离线重放（`p3_errata/errata.md`）

- **审计基线**：`e3979c7a43108efa76a0bbdfe67fd669982b6cf4`（`results/inspect_focus/p3/` 原始预测、日志与冻结评分 **全部原字节保留，零改动**，零模型调用）。
- **独立校验**：已于仓库外 `/storage-md0/renyuan/inspectrag_e3979c7_review` 运行 `InspectRAG_e3979c7/tools/run.py`，确认全部 42 条预测与原 `scores/{by_item.csv,E3_events.csv,summary.json}` 逐字节一致。

---

## 一、纠正后的二轮未处理轨迹重放（`P3_corrected_replay.json`）

原 `run_p3_c2.py` 的离线回放误从已合并范围的 `final_proof.branches` 读入，掩盖了第一次范围合并引发的变化。现已修正 `run_isolation_replay` 直接读取未处理的二轮 `call2_arithmetic_traces`（普通分支读 `computed_state`，原始缺口读 `state`，仅对已保存 `audited_independent_scope` 的臂重放范围核查），复算结果与独立审查包完全一致：

| 臂 | 21 题动作正确：`visible_only` → `returned_with_raw_gaps` → `scope` → `actual` | 主测 12 题动作正确 | `returned → actual` 唯一变化 | `D` 错放 Pass（`visible` / `actual`） |
|---| :---: | :---: | :---: | :---: |
| `same_llm_multibranch`（强对照） | **18 → 20 → 不可归因 → 20** | **10 → 12 → 12** | 无（`[]`） | 2/3 → 0/3 |
| `full`（完整法） | **17 → 18 → 17 → 17** | **10 → 11 → 11 → 11** | **`A/D_neg`**（`Ask → Review`） | 1/3 → 0/3 |

- **`A/D_neg` 唯一动作变化核实**：在未合并的二轮 traces 中，`full` 返回的 2 条完整分支原本得出正确 `Ask`（18/21），但因分支 `facts` 多出 `"parameter"` 键与 `feasible_worlds`（仅 `shape/phase`）全字典不匹配，范围合并额外插入 2 条空 `gap` 并将正确 `Ask` 翻转为错误 `Review`（17/21）。主测 12 题在合并前后均为 `11/12`，未见净收益。

---

## 二、四项必须写明的分析口径勘误与披露

1. **`B/D` 的“复核理由充足”与“工况全覆盖”分开报告**：冻结 `score.py` 允许 `Review` 仅列出全部缺口分支而不列其余可见分支，故 `full` 在 `B/D` 上虽漏掉 `85℃` 仍得 `strict=1`（`coverage_ok=0`），而 `same_llm_multibranch` 给出完整两分支但因多引说明句 `e04` 得 `strict=0`（`coverage_ok=0`）。按事后诊断指标 **`D` 严格通过且工况覆盖完整**，两臂实为 **1/3 vs 1/3 打平**（均仅 `A/D`）。严禁为提高分数删去 `B/D` 正确分支或把 `temp` 别名回填冻结预测。
2. **C 族失败归因勘误**：原 `p3/summary.md` 将 C 族 5 题笼统归为 `temp` 键名问题不够精确——实际仅 **`C/U`、`C/P`、`C/F`、`C/D_neg` 四题**为 `temp` 字段名漂移；**`C/D`** 与 **`C/D_known`** 两臂均发生了真实的 `t01:r7:c3`（`+25 °C`）与 `t01:r7:c4`（`+85 °C`）列错绑。
3. **提示公式重合披露**：`run_p3_c2.py` 的共享格式说明中示例公式 `max(0.01*0.10*35,0.5)*10` 恰好与 B 族 85℃ 的完整数值表达式一致。两臂均看到同一示例，因此 **B 族不得用于主张盲推公式能力**；后续任何独立规范实验必须改用无关示例。
4. **开发性质与 P3 收尾**：本轮仅含 3 个未独立审定开发族；P3 方法比较到此正式结束——**保留 `same_llm_multibranch` 作为现阶段原文参照，保留 `full` 作为真实负结果**，暂停围绕 P3 新增提示、表格专用解析器或模型扩容。
