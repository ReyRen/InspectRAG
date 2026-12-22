"""InspectRAG P6: Minimal Information Demand, Field Substitutability & Reading-Visibility Controlled Suite.

Strict architectural boundaries:
- `structure.py`: evaluation/truth-side ONLY (NEVER imported by `predictor.py`).
- `predictor.py`: strictly blind single-round paired V/H extraction & deterministic post-reply engine.
- `prepare.py`, `freeze.py`, `replay.py`: design lock, dual-review freeze gate, and idempotent offline replay.
"""
