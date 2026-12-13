"""Evaluate the frozen variant on independently sampled WikiText articles and keys."""
import os
import score_sweep
from pathlib import Path

score_sweep.ROOT = Path("experiments/fresh-evaluation")
score_sweep.MAIN = score_sweep.ROOT / "benchmark"
score_sweep.METHODS = ("canonical_guard", "automark", "textseal2", "textseal", "synthid",
                       "kgw", "unigram")
os.environ.setdefault("NDSW_EXPORT_SCORE_PATH", str(score_sweep.ROOT / "item-scores.json"))
score_sweep.main()
