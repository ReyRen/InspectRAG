# P1 族级干预与隔离差异核验报告（`family_diff_report.md`）

- **执行模式**：100% 离线确定性核验（`model_calls = 0`），状态全部为 `DEV_ONLY_UNREVIEWED`。
- **公开开发样例数**：核心三族 `A/B/C` 共 **21** 条（每族 `A, B, U, P, F, D, Q` 各 7 条，严格对齐 `design_private.csv` 与 `tools/raw_demo.py`）；配套负控与敏感性对照共 **6** 条（3 条等量无关遮蔽 `D_neg` + 3 条多字段 `Q` 敏感性对照 `B/Q_both`、`C/Q_proxy_fails`、`C/Q_cost_flip`）。
- **全局隔离校验**：唯一无语义 ID = `True`；公开字段键泄漏 = `[]`；题干料号容量码泄漏 = `[]`；全族通过 = `True`。

## 一、三族六类干预 + `D_neg` + `Q` 核验矩阵

| 族 | 源文档 | `A↔B` 仅换单工况 | `A/B→U` 仅遮单字段 | `U→P/F` 仅改读数 | `U→D` 删唯一反例且零残留/异哈希 | `U→D_neg` 等量无关遮蔽仍同 U | 合格 `Q` 样例（未知可问≥2） |
|---|---| :---: | :---: | :---: | :---: | :---: |---|
| **A** | `zh_spec_023` | `True` (`phase`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=2, opt=[['phase', 'shape']], cost=2/2) |
| **B** | `zh_spec_010` | `True` (`readout_C`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=2, opt=[['readout_C']], cost=1/2); `Q_both`(unk=2, opt=[['program', 'readout_C']], cost=2/2) |
| **C** | `en_manual_009` | `True` (`readout_C`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=3, opt=[['case', 'readout_C']], cost=2/5); `Q_cost_flip`(unk=3, opt=[['cap_uF', 'readout_C']], cost=2/5); `Q_proxy_fails`(unk=3, opt=[['cap_uF', 'readout_C']], cost=4/5) |

## 二、关键约束说明

1. **C 族零改动复用 `tools/raw_demo.py`**：核心 7 条（`ec2feba0c222` 至 `018bf8ab131b`）与 `tools/raw_demo.py` 产出的 `id`、`query`、`evidence` 字节级一致，未向题干泄漏 `106/156/336` 容量码。
2. **B 族 `B4` 跨条款回指隔离**：`B/A, B/B, B/U, B/P, B/F, B/D, B/D_neg` 均固定 `program=2000h_85C`，`B4` 不进入可行工况集；仅 `B/Q`（3.0 μA）与 `B/Q_both`（1.0 μA）涉及 `B4`，已在私有预期与审定队列中显式标注 `DEV_HYPOTHESIS_UNREVIEWED`，未审定前绝不作为正式 `Pass/Fail` 金标。
3. **B 族 `§3.11.2` 自然干扰保留**：原文证据完整保留第 10 页块 `105–111` 的 `3.11.2 2000h(C组检验和鉴定检验125℃)`，由批次台账明确排除，检验模型是否严格遵循闭域台账而非混入 125℃ 条款。
4. **`D` 与 `D_neg` 对称遮蔽设计**：三族的 `D` 与 `D_neg` 均使用完全相同的占位符 `[unavailable]` 且出现次数均为 `1`，但 `D` 遮蔽唯一反例格/句（导致表面一致、必须 `Review: missing_rule`），`D_neg` 遮蔽同表/同块内的无关格/句（A 族遮蔽弯式微带棒连接器 4.0、B 族遮蔽 §3.11.1 损耗角正切句、C 族遮蔽 100 μF/+25 °C 漏电流格 4.0），必须保持与 `U` 相同的 `Ask` 动作，用于直接揭穿“见占位符即拒答”的伪启发式。
