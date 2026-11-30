#!/usr/bin/env python3
"""fig2 arm: ONE LIGAND PER SNIFF, heteromers, UNIFORM assembly.

The intervention on the mixing hypothesis. Identical to
train_single_ligand_heteromers in every respect but one: abundance is split
EQUALLY over the receptors a cell's genes allow, instead of by random assembly.

Why that is the right knob. Under random assembly every one of the g^k_sub
ordered words is equally likely, so a receptor's abundance follows how many
words collapse onto it. For two genes and k_sub = 5 that puts 62.5% of the
cell on the balanced 3:2 and 2:3 compositions, which are nearly identical to
each other in which pockets they present. The cell is therefore close to a
single clean detector despite holding eight receptor types. Uniform assembly
removes that concentration: all eight types get 1/8 each, including the two
pure homomers that sit at opposite extremes.

Combinatorial within-cell mixing, the abundance-weighted variance of the
receptors' pocket composition:

    genes/cell      2       3       4       5
    multinomial  0.150   0.178   0.188   0.192
    uniform      0.260   0.211   0.199   0.197

So the knob bites hardest at 2 genes per cell, +73%, which is where the maximum
sits. It barely moves past 4 genes, so this tests the RISE and the PEAK, not the
tail.

PREDICTION. If the maximum is a competition between cell-type diversity and
mixing, raising mixing should pull the peak left or flatten it away entirely.
If the peak stays where the multinomial arm puts it, around 1.7 genes per cell,
mixing is not what creates it.

Gene sets, seeds, worlds and budget are shared with the multinomial arm, so the
two curves differ in assembly and nothing else.

    python -m tasks.fig2.train_single_ligand_uniform_heteromers --dry_run
    python -m tasks.fig2.train_single_ligand_uniform_heteromers

Then measure and compare against fig2_single_ligand_heteromers:

    python -m tasks.fig2.test_counting --prefix fig2_single_ligand_uniform_
    python -m tasks.fig2.test_mixing   --prefix fig2_single_ligand_uniform_
"""
import argparse

from tasks.fig2._common import launch

N_GENES_LIST = (5,)
N_CELLS_LIST = (30,)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/fig2")
    p.add_argument("--dry_run", action="store_true",
                   help="print the design and the budget projection, run nothing")
    a = p.parse_args()
    launch("complete", "heteromers", a.data_root, a.dry_run,
           name="fig2_single_ligand_uniform_heteromers", single_ligand=True,
           stoichiometry="uniform",
           n_genes_list=N_GENES_LIST, n_cells_list=N_CELLS_LIST)
