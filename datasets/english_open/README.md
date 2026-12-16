# EN-InspectRAG: Open English Electronic Component Reliability & Verification Corpus

This directory provides a 3-layer English benchmark corpus (**51 verified unique PDFs, 1,865 total pages**) aligned one-to-one with the Chinese industrial dataset (`datasets/original`, 47 PDFs) for **Cross-Granularity Iterative RAG in Electronic Component Reliability Verification**.

All PDFs have been verified for integrity, page count, and SHA256 uniqueness (see `dataset_manifest.json`).

---

## 1. Three-Layer Corpus Architecture

| Layer Directory | Counterpart in `datasets/original` | Files | Total Pages | Role in Iterative RAG |
| :--- | :--- | :---: | :---: | :--- |
| `datasheets/` | `产品手册/` (13 files) | **20** | **349** | Component-level electrical/mechanical parameter tables, tolerance codes, ordering rules, and power/voltage derating curves |
| `specifications/` | `详细规范/` (26 files) | **8** | **772** | Space/Military screening flows (Group A/B/C), test methods (`MIL-STD-202G`, `MIL-STD-1580` DPA), and mandatory derating limits (`NASA EEE-INST-002`, `ECSS-Q-ST-30-11C`) |
| `reliability_knowledge/` | `pdf1/` (8 files) | **23** | **744** | Failure-rate coupling models (`MIL-HDBK-217F`), Physics-of-Failure (PoF), accelerated life testing (ALT), failure mechanisms, and NASA GSFC historical DPA failure statistics |
| **Total** | **47 Chinese PDFs** | **51** | **1,865** | Full cross-layer Normative ⇄ Mechanistic verification corpus |

---

## 2. Component-Family Alignment Matrix (Chinese ⇄ English)

| Component Family | Chinese Corpus (`datasets/original`) | English Datasheets (`datasheets/`) | English Specs (`specifications/`) | English Failure Physics & Reliability (`reliability_knowledge/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Solid & Wet Tantalum Capacitors** | 振华新云 `CAK`, `CA45`, `CAK45`, `CAK35` (`GJB 63A`, `Q/MM20058`) | Vishay `CWR11` (`MIL-PRF-55365`), `150D` & `M39003-03` (`MIL-PRF-39003`), `CLR79/81` & `CLR65/69` (`MIL-PRF-39006`) | `NASA EEE-INST-002` (Sec. C1), `ECSS-Q-ST-30-11C`, `MIL-STD-202G`, `MIL-STD-1580` | `MIL-HDBK-217F`, NASA `IRPS2022` MnO2/Polymer Wear-Out, Temp Cycling (`MIL-PRF-55365`), Surge Current Inductance, Useful Life, Wet Tantalum Design |
| **MLCC Ceramic Capacitors** | 火炬电子 / 成都宏科 `CC41`, `CT41G`, `CT4L`, `C SC` | Vishay `CDR` (`MIL-PRF-55681`), `MIL-PRF-123` Space MLCC, `VJ Hi-Rel` C0G/X7R | `NASA EEE-INST-002` (Sec. C1), `ECSS-Q-ST-30-11C`, `MIL-STD-202G`, `MIL-STD-1580` | `MIL-HDBK-217F`, NASA MLCC Flex & Cracking (50p), Cracked MLCC Insulation Resistance & Leakage, PME vs. BME Reliability, Breakdown Voltage QA |
| **Precision Film & Wirewound Resistors** | 四川永星 / 北京七一八 `RJ14`, `RJ24`, `RIG5`, `RY99`, `RXG` | Vishay `ERC` (`RNC/RNR`, `MIL-PRF-55182`), `M55342` (`MIL-PRF-55342`), `PTF`, `RWR` (`MIL-PRF-39007`), TT `PFC` | `NASA EEE-INST-002` (Sec. R2), `ECSS-Q-ST-30-11C`, `MIL-STD-202G` | `MIL-HDBK-217F`, NASA Pulsed-Power IR Defect Screening, Thin-Film FIT Rate vs. `MIL-PRF-55342`, `SPCD2024` Space Resistor Evaluation |
| **Circular & RF Coaxial Connectors** | `GJB599A 系列III`, 西安艾力特 `SMA-KFD535`, `SMA-KHD19` | Glenair `MIL-DTL-38999 Series III & IV` (74p), SV Microwave `MIL-PRF-39012` SMA, Cinch Johnson RF/SMA (49p) | `NASA Spacecraft Electrical Connector Selection Spec`, `NASA EEE-INST-002` (Sec. C2), `MIL-STD-202G` | `MIL-HDBK-217F`, NASA Space Connector Contact Reliability & Fretting Qualification, NASA GSFC DPA Historical Failure Statistics |
| **Diodes, Optocouplers & Packaging** | `(G)2CZ32C`, 苏半光耦/LED, 卫光科技 | Vishay High-Rel Rectifier/TVS Guide (43p), `VO617A` High-Rel Optocoupler, Optocoupler Parameter Guide & `AN71` | `NASA EEE-INST-002`, `ECSS-Q-ST-30-11C`, `MIL-STD-1580` | NASA Optocoupler CTR Degradation & Proton Damage, TI Arrhenius/Black's Equation Derating & Lifetime Guides, NASA Fracture Mechanics & ALT |

---

## 3. Example Cross-Layer Ping-Pong RAG Scenarios for Evaluation

1. **Tantalum Capacitor Post-Test Surge & DCL Anomaly (`CWR11` / `MIL-PRF-55365`)**
   - **Hop 1 (Datasheet & Spec)**: Verify post-thermal-cycling DC Leakage (DCL) and ESR limits for a `CWR11` 35V 10µF capacitor in `Vishay_CWR11_MIL-PRF-55365` and `NASA_EEE-INST-002` Section C1.
   - **Hop 2 (Mechanism Knowledge)**: Retrieve physical mechanisms of thermal-cycling DCL increase, $\mathrm{MnO_2}$ self-healing, and low-inductance surge breakdown from `NASA_Temperature_Cycling...MIL-PRF-55365.pdf` and `NASA_IRPS2022_Infant_Mortality...pdf`.
   - **Hop 3 (Spec/Datasheet Re-Probing)**: Guided by the voltage-temperature coupling identified in Hop 2 and `MIL-HDBK-217F`, re-probe `NASA_EEE-INST-002` / `ECSS-Q-ST-30-11C` and the `CWR11` datasheet to extract mandatory voltage derating ratios (e.g., 50%–60% rated voltage) and surge current test circuit resistance/inductance constraints.

2. **MLCC Insulation Resistance Drop After Board Flex / Damp Heat (`CDR` / `MIL-PRF-55681` / `MIL-PRF-123`)**
   - **Hop 1 (Datasheet & Spec)**: Check minimum Insulation Resistance (IR at +25°C and +125°C) and dissipation factor limits in `Vishay_CDR_MIL-PRF-55681_MLCC_Datasheet.pdf` and `MIL-STD-202G` Method 302/106.
   - **Hop 2 (Mechanism Knowledge)**: Retrieve micro-crack moisture ingress, absorption voltage behavior, and BME vs. PME TDDB failure physics from `NASA_Insulation_Resistance_and_Leakage_Currents_in_Ceramic_Capacitors_with_Cracks.pdf` and `NASA_Mechanical_Flex_and_Cracking_Testing_of_MLCCs.pdf`, plus historical DPA defect rates from `NASA_GSFC_EEE_Parts_DPA_and_Failure_Analysis_Historical_Statistics.pdf`.
   - **Hop 3 (Spec/Datasheet Re-Probing)**: Re-probe `Vishay_VJ_HiRel_Series` and `NASA_EEE-INST-002` for correlated Group A/C screening tests (ultrasonic C-SAM / thermal shock / voltage conditioning) and soldering thermal profile limits.

3. **Thin-Film Resistor Drift & Power/Temperature Stress Coupling (`M55342` / `ERC RNC/RNR`)**
   - **Hop 1 (Datasheet & Spec)**: Check post-life-test $\Delta R$ tolerance limits (e.g., $\pm(0.5\%R + 0.05\Omega)$ or `MIL-PRF-55342` Characteristic E/H limits) in `Vishay_M55342` / `Vishay_ERC`.
   - **Hop 2 (Mechanism Knowledge)**: Retrieve hotspot film degradation, pattern defect thermal behavior, and Arrhenius stress coupling ($\pi_T$, power stress) from `NASA_Pulsed_Power_Thermal_Screening...pdf`, `NASA_Thin_Film_Chip_Resistor_FIT_Rate_vs_MIL-PRF-55342...pdf`, and `MIL-HDBK-217F`.
   - **Hop 3 (Spec/Datasheet Re-Probing)**: Re-probe the datasheet derating curve (70°C rated threshold linearly derated to 0% at 150°C/155°C) and `ECSS-Q-ST-30-11C` maximum stress ratio tables.
