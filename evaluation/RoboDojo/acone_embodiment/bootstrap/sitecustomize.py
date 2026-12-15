"""Auto-installs RoboDojo ARX-ACONE runtime hooks when this bootstrap folder is on ``PYTHONPATH``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_BOOTSTRAP_DIR = Path(__file__).resolve().parent
_SAGE_ROOT = _BOOTSTRAP_DIR.parents[3]
if str(_SAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAGE_ROOT))

if os.environ.get("ROBODOJO_ACONE_OVERLAY", "1") != "0":
    from evaluation.RoboDojo.acone_embodiment.overlay import install_robodojo_acone_hooks

    install_robodojo_acone_hooks()
