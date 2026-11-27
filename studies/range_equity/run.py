"""Run a script with the range-equity patches installed (`range_equity.install`).

    python studies/range_equity/run.py [--widen-new] SCRIPT [ARGS...]

`--widen-new`: every network `poker-train` builds is widened (for `pi_distill.py`, whose learner
then resumes from a checkpoint padded by `range_equity.pad_checkpoint`). Without it the patches
only play and load widened checkpoints, and leave every other model as it is.
"""
import runpy
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent)]
import range_equity  # noqa: E402

args = sys.argv[1:]
widen_new = False
if args and args[0] == "--widen-new":
    widen_new, args = True, args[1:]
from pokerlab.rl import train  # noqa: E402

range_equity.install(train_module=train, widen_new=widen_new)
script = args[0]
sys.path.insert(0, str(Path(script).parent))
sys.argv = [script, *args[1:]]
runpy.run_path(script, run_name="__main__")
