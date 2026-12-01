#!/usr/bin/env python3
"""peak arm: HOMOMERS. Each cell holds only the homomers of its genes, so the
pool is the G homomers at every g. Same gene sets as the heteromer arm.

    python -m tasks.peak.train_homomers --dry_run
    python -m tasks.peak.train_homomers [--worlds 3] [--copies 6]
"""
from tasks.peak._common import cli

if __name__ == "__main__":
    cli("homomers", __doc__)
