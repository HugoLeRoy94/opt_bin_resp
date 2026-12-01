#!/usr/bin/env python3
"""peak arm: RECEPTORS. The heteromer pool at each g, every receptor read on its
own (receptor mode, no cells). Its MI is the best that pool can give, against
which the pool of a trained cell model is compared. Only pools of at most
MAX_RECEPTORS receptors, so g = 1 and 2 at G = 5.

    python -m tasks.peak.train_receptors --dry_run
    python -m tasks.peak.train_receptors [--worlds 3]
"""
from tasks.peak._common import cli

if __name__ == "__main__":
    cli("receptors", __doc__)
