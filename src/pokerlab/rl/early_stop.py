"""Stop a run once it has stopped improving against the frozen anchors.

The measurement is the one every snapshot already takes (`train.publish_snapshot`: the model of
the moment against the anchors, `--snapshot-benchmark-sessions` sessions), so stopping costs no
extra hands. The rule is **patience**: a run stops when `patience` snapshots in a row have not
beaten the best bb/100 any earlier snapshot of the run reached, and never before
`min_iterations`.

Why patience and not a slope: at a plateau two consecutive snapshots of 1,000 sessions differ by
~2 bb/100 (sd), while a run still learning late gains ~1 bb/100 every few hundred iterations, so a
fitted slope over a few points is mostly noise. A new best, on the other hand, keeps arriving as
long as the trend is up. Simulated on the 16 from-scratch runs of October that trained 2,000
iterations (stop at the snapshot that triggers, compared with the same run at 1,800-1,900):
patience 3 loses 1.8 bb/100 and saves 41% of the iterations, 4 loses 1.4 and saves 35%, **5 loses
0.7 and saves 21%**, 6 loses 0.4 and saves 11%; none of the 20 version-5 runs of November (still
learning at 1,000) would have stopped.

**The oracle's iterations are added to the minimum** (`effective_min_iterations`): while the
oracle feeds the learner part of the true cards, it plays worse at the table (`studies/belief_ppo`
E10), and the snapshots of that stretch say little about where the run is going.

Pure Python, no torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def effective_min_iterations(
    min_iterations: int, oracle_share: float = 0.0, oracle_iterations: int = 0
) -> int:
    """The first iteration a run may stop at: `min_iterations`, or the end of the oracle when
    that comes later. An oracle held all run (`oracle_iterations <= 0`) adds nothing: there is
    no end to wait for."""
    if oracle_share > 0 and oracle_iterations > 0:
        return max(int(min_iterations), int(oracle_iterations))
    return int(min_iterations)


@dataclass
class EarlyStop:
    """The patience rule over a run's snapshot readings (`observe` each one, in order).

    `patience` 0 never stops. `triggered` is set by the reading that stops the run, and stays.
    """

    patience: int = 0
    min_iterations: int = 0
    best: float = -math.inf
    best_iteration: int = 0
    since_best: int = 0
    triggered: bool = False

    def observe(self, iteration: int, value: float) -> bool:
        """Record the reading at `iteration`; True when the run should stop here."""
        if value > self.best:
            self.best, self.best_iteration, self.since_best = float(value), int(iteration), 0
        else:
            self.since_best += 1
        if self.patience > 0 and iteration >= self.min_iterations and self.since_best >= self.patience:
            self.triggered = True
        return self.triggered

    def summary(self) -> dict[str, float | int | bool]:
        """What the published model records of it."""
        return {
            "patience": self.patience,
            "min_iterations": self.min_iterations,
            "stopped": self.triggered,
            "best_bb100": self.best if math.isfinite(self.best) else None,
            "best_iteration": self.best_iteration,
        }
