# P1 族级干预与隔离差异核验报告（`family_diff_report.md`）

- **执行模式**：100% 离线确定性核验（`model_calls = 0`），直接从公开输入 `public/*.jsonl` 重算 `evidence_sha256` 并逐字符校验题干差异；状态全部为 `DEV_ONLY_UNREVIEWED`。
- **公开开发样例数**：核心三族 `A/B/C` 共 **21** 条（每族 `A, B, U, P, F, D, Q` 各 7 条）；配套负控与敏感性对照共 **6** 条（3 条等量无关遮蔽 `D_neg` + 3 条多字段 `Q` 敏感性对照）。
- **全局隔离校验**：唯一无语义 ID = `True`；公开-私有证据哈希失配 = `[]`；公开字段键泄漏 = `[]`；题干料号容量码泄漏 = `[]`；题干条款号泄漏 = `[]`；全族通过 = `True`。

## 一、三族六类干预 + `D_neg` + `Q` 核验矩阵（均基于公开输入直算）

| 族 | 源文档 | `A↔B` 仅换单工况 | `A/B→U` 仅遮单字段 | `U→P/F` 仅改读数 | `U→D` 删唯一反例且零残留/异哈希 | `U→D_neg` 等量无关遮蔽仍同 U | 合格 `Q` 样例（未知可问≥2） |
|---|---| :---: | :---: | :---: | :---: | :---: |---|
| **A** | `zh_spec_023` | `True` (`phase`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=2, opt=[['phase', 'shape']], cost=2/2) |
| **B** | `zh_spec_010` | `True` (`readout_C`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=2, opt=[['readout_C']], cost=1/2); `Q_both`(unk=2, opt=[['program', 'readout_C']], cost=2/2) |
| **C** | `en_manual_009` | `True` (`readout_C`) | `True` | `True` | `True` (survives=`False`, ph=`1`) | `True` (ph=`1`) | `Q`(unk=3, opt=[['case', 'readout_C']], cost=2/5); `Q_cost_flip`(unk=3, opt=[['cap_uF', 'readout_C']], cost=2/5); `Q_proxy_fails`(unk=3, opt=[['cap_uF', 'readout_C']], cost=4/5) |

## 二、P1 有条件通过修正说明

1. **零条款号泄漏**：已删除 B 族（及 A 族）题干中提前透露的工况与条款编号映射（`3.11.1/3.11.2/3.11.3/5.13` 均不出现在题干中），仅保留真实工况名与全部原文干扰项。
2. **统一表头与脚注**：A 族含标准号 `Q/EL011A-2010`（p.10 blk 154）、完整多级表头及脚注 `a.`（blk 149）；B 族含标准号 `Q/MM20047-95`（p.4 blk 46, p.9 blk 103）、表 2 完整表头（p.5 blk 47）、§3.4 符号说明与 §3.11.1–3.11.3 全文；C 族 `t01` 与 `tools/raw_demo.py` 字节级一致，并统一补齐 `CWR11`（p.2 blk 39）、`Document Number: 40011`（p.2 blk 45）与表注 `(3) Failure rate`（p.3 blk 46）。
3. **公开输入直算审计与回归测试**：审计程序直接从 `public/*.jsonl` 重算证据 SHA-256 并逐字符核对题干差异；`test_p1.py` 已内置两类错误注入回归测试（题干条款号泄漏/无关文字改动、公开证据篡改/私有旧哈希残留），均确认审计程序会拦截报错。
