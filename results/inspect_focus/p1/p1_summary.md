# P1 阶段完成汇报与证明边界说明（`p1_summary.md`，已含条件修正）

- **阶段范围**：按 `tasks/P1.md` 与 P1 条件审核要求，完成 A/B/C 三开发族原文受控造题（零条款号泄漏、统一补齐表头与脚注）、六类干预 + `D_neg` + 合格 `Q`、公开输入直算审计与两类错误回归测试、全量候选来源登记与盲审队列（`0` 次模型调用）。
- **审定状态**：全部样例均为 **`DEV_ONLY_UNREVIEWED`**；`zh_spec_010` 中 `B4` 跨条款回指严格标记为 **`DEV_HYPOTHESIS_UNREVIEWED`**。

## 一、P1 交付文件清单（`results/inspect_focus/p1/`）

| 文件 | 角色与隔离边界 | 记录数 |
|---|---|---:|
| `public/dev_abc_core.jsonl` | 公开开发输入（仅 `{id, query, evidence}`，零条款号泄漏，补齐表头与脚注） | 21 |
| `public/dev_abc_controls.jsonl` | 公开配套对照（3 条等量无关遮蔽 `D_neg` + 3 条多字段 `Q` 敏感性对照） | 6 |
| `private/dev_abc_core_expected.jsonl` | 私有预期、工况-单元格映射、独立神谕验算与 `B4` 假设标记 | 21 |
| `private/dev_abc_controls_expected.jsonl` | 私有对照预期 | 6 |
| `private/family_diff_audit.json` & `family_diff_report.md` | 基于公开输入直算的干预、哈希隔离、零残留与零泄漏审计报告 | 3 族全通过 |
| `source_registry.csv` | 全量 66 份规范类文档 + 外部未见来源占位行（对齐 `templates/source_registry.csv`） | 67 |
| `review_queue_abc.csv` | 人工盲审队列（对齐 `templates/review.csv`，签名与裁决列全部留空） | 27 |
| `source_split_plan.json` | 连通分量来源簇与三层历史暴露隔离方案 | 1 |

## 二、66 份规范类文档历史暴露与来源簇清点

- **已知开发（`known_dev`）**：**11** 份；另有 **17** 份与已知开发共享来源簇（归入 `dev_cluster_pool_only`）。
- **明确排除（`excluded`）**：**14** 份（含错名论文 `en_spec_001`、仅 1 页封面 `zh_spec_007`、单页外形图及指南/幻灯片）。
- **同来源新条款候选（`candidate_same_source_new_clause`）**：**24** 份文档，合并为 **19** 个与已知开发零重叠的独立来源簇（仅可用于同来源新判据验证）。
- **完全未见来源（`completely_unseen_source`）**：当前仓库有效规范文档为 **`0` 份**。
