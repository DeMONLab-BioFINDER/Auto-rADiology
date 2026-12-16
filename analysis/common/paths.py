"""Fixed places, relative to this repository (no matter where a script sits in it).

On Berzelius: <proj>/Auto-rADiology (REPO), <proj>/data, <proj>/results (outside the repository, on purpose:
no data or results inside the code folder).
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROJ = REPO.parent
