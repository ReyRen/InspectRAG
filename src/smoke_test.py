"""End-to-end live integration smoke test verifying all 10 RAG methods, 18 metrics, and table/figure exporters."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from src.baselines.sota_baselines import (
    DOSRAGBaseline,
    DirectLLMBaseline,
    HippoRAG2Baseline,
    HopRAGBaseline,
    HybridRerankBaseline,
    HyperGraphRAGBaseline,
    LevelRAGBaseline,
    SearchO1Baseline,
    StructRAGBaseline,
    build_shared_chunk_graph_annotations,
)
from src.common.llm_clients import UnifiedModelHub
from src.evaluation.evaluator import (
    compute_deterministic_sample_metrics,
    export_publication_tables_and_figures,
    judge_single_prediction,
)
from src.indexing.bi_bridge_index import (
    BiBridgeCoupledIndex,
    CorpusChunk,
    UnifiedChunkStore,
    map_text_to_bridge_tags,
)
from src.method.bi_bridge_rag import BiBridgeRAG


async def run_smoke() -> None:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="inspectrag_smoke_"))
    hub = UnifiedModelHub(cfg, tmp / "cache")

    c1 = CorpusChunk(
        "en_spec_001__c00000", "en_spec_001", "en", "normative_datasheet",
        "Vishay_CWR11_MIL-PRF-55365.pdf", 4, [4], "CWR11 Electrical Specs", "s1", True, False,
        "[Vishay CWR11 | Page 4] CWR11 35V 10uF MIL-PRF-55365 solid tantalum capacitor: max DC leakage current DCL at 25C is 3.5 uA, max ESR is 1.2 Ohm, max DF is 6%.",
        "[Vishay CWR11 | Page 4] CWR11 35V 10uF max DCL 3.5 uA",
        map_text_to_bridge_tags("CWR11 MIL-PRF-55365 solid tantalum DCL ESR"),
    )
    c2 = CorpusChunk(
        "en_mech_001__c00001", "en_mech_001", "en", "mechanistic_knowledge",
        "NASA_Tantalum_Reliability.pdf", 7, [7], "Thermal Cycling & Surge", "s2", False, False,
        "[NASA Tantalum | Page 7] In MnO2 solid tantalum capacitors, temperature cycling induces mechanical stress due to CTE mismatch, increasing DC leakage current and coupling strongly with applied voltage derating ratio and surge current.",
        "[NASA Tantalum | Page 7] MnO2 solid tantalum temperature cycling CTE mismatch DCL voltage derating",
        map_text_to_bridge_tags("solid tantalum temperature cycling dc leakage voltage derating surge current"),
    )
    c3 = CorpusChunk(
        "en_spec_001__c00002", "en_spec_001", "en", "normative_datasheet",
        "Vishay_CWR11_MIL-PRF-55365.pdf", 12, [12], "CWR11 Derating Curve", "s3", False, True,
        "[Vishay CWR11 | Page 12] [Figure/Curve Structured Data]: Voltage derating curve requires 50% voltage derating above 85C (max 17.5V at 125C for 35V rated CWR11).",
        "[Vishay CWR11 | Page 12] [Image]",
        map_text_to_bridge_tags("CWR11 solid tantalum derating rated voltage"),
    )
    chunks = [c1, c2, c3]
    embs = await hub.embed_texts([c.text for c in chunks])
    store = UnifiedChunkStore("en", chunks, embs, embs)
    bi = BiBridgeCoupledIndex(store)
    await bi.build(hub, tmp / "bi.pkl")
    ann = await build_shared_chunk_graph_annotations(store, hub, tmp / "ann.json")
    hop = HopRAGBaseline(store, hub)
    await hop.build_index(ann, tmp / "hop.pkl")
    hip = HippoRAG2Baseline(store, hub)
    await hip.build_index(ann, tmp / "hip.pkl")
    hyp = HyperGraphRAGBaseline(store, hub)
    await hyp.build_index(ann, tmp / "hyp.pkl")

    q = "Post-temperature-cycling test of CWR11 35V 10uF measured DCL = 5.8 uA at 25C. Is it compliant, why does DCL degrade, and what coupled derating limit applies?"
    sample = {
        "sample_id": "smoke_001",
        "lang": "en",
        "tier": "Tier-3",
        "component_family": "solid_tantalum_capacitor",
        "part_number": "CWR11",
        "query": q,
        "gold_compliance_label": "Fail",
        "gold_threshold_value": "3.5 uA",
        "gold_coupled_params": ["voltage derating ratio (50% above 85C)", "surge current"],
        "gold_norm_docs": ["en_spec_001"],
        "gold_norm_pages": [["en_spec_001", 4], ["en_spec_001", 12]],
        "gold_mech_docs": ["en_mech_001"],
        "gold_mech_pages": [["en_mech_001", 7]],
        "atomic_keypoints": [
            "DCL 5.8 uA exceeds 3.5 uA limit (Fail)",
            "CTE mismatch micro-cracks in MnO2/Ta2O5 during thermal cycling",
            "50% voltage derating above 85C (max 17.5V at 125C)",
        ],
    }

    rows = []
    methods = [
        DirectLLMBaseline(store, hub),
        HybridRerankBaseline(store, hub),
        DOSRAGBaseline(store, hub),
        StructRAGBaseline(store, hub),
        hop,
        hip,
        hyp,
        SearchO1Baseline(store, hub),
        LevelRAGBaseline(store, hub),
        BiBridgeRAG(store, bi, hub),
    ]
    for m in methods:
        tr = (await m.answer("smoke_001", q)).to_dict()
        det = compute_deterministic_sample_metrics(sample, tr, store)
        ev = await judge_single_prediction(sample, tr, det, store, hub)
        rows.append(ev)
        print(f"SMOKE OK | {m.method_name:18s} | CJA={ev['cja']} | JointHit={ev['joint_bridge_hit_10']} | AKR={ev['akr']:.1f}")

    export_publication_tables_and_figures(pd.DataFrame(rows), tmp / "out")
    print("TABLES & FIGURES EXPORTED:", sorted(p.name for p in (tmp / "out" / "tables").iterdir()))
    await hub.close()


if __name__ == "__main__":
    asyncio.run(run_smoke())
