#!/usr/bin/env python3
"""peak arm: HETEROMERS. Each cell builds every receptor its genes allow,
multinomial abundance. Cyclic gene sets, g = 1..4. See _common.py.

    python -m tasks.peak.train_heteromers --dry_run
    python -m tasks.peak.train_heteromers [--worlds 3] [--copies 6]
"""
from tasks.peak._common import cli

if __name__ == "__main__":
    cli("heteromers", __doc__)
