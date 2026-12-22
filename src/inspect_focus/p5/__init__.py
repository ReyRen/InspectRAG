"""InspectRAG P5: Controlled & Retrieval-Integrated Compliance Information-Demand Suite.

Clean separation between:
- Public predictor modules (`common.py`, `retrieval.py`, `predictor.py`): NEVER import `truth.py`
  or read private reference files.
- Truth-side / construction / evaluation modules (`truth.py`, `preflight.py`, `screener.py`, `replay.py`).
"""
