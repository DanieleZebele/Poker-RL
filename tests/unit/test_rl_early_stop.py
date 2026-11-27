"""The patience rule that ends a run once it stops improving against the anchors."""

from __future__ import annotations

import sys

from pokerlab.rl.early_stop import EarlyStop, effective_min_iterations


def readings(stop: EarlyStop, values: list[float], every: int = 100) -> int | None:
    """Feed one reading per snapshot; the iteration the run stops at, or None."""
    for index, value in enumerate(values, start=1):
        if stop.observe(index * every, value):
            return index * every
    return None


def test_a_run_stops_after_patience_readings_without_a_new_best():
    stop = EarlyStop(patience=3)
    assert readings(stop, [1, 5, 4, 5, 3, 9]) == 500  # 5 at i200, then 4, 5 (not above), 3
    assert stop.best == 5 and stop.best_iteration == 200 and stop.triggered


def test_a_new_best_restarts_the_count():
    stop = EarlyStop(patience=2)
    assert readings(stop, [1, 0, 2, 1, 3, 2, 1]) == 700


def test_a_run_still_improving_never_stops():
    assert readings(EarlyStop(patience=2), [1, 2, 3, 4, 5, 6, 7, 8]) is None


def test_never_before_the_minimum():
    stop = EarlyStop(patience=2, min_iterations=800)
    assert readings(stop, [9, 1, 1, 1, 1, 1, 1, 1, 1]) == 800


def test_patience_zero_never_stops():
    assert readings(EarlyStop(patience=0), [5, 1, 1, 1, 1, 1]) is None


def test_the_oracle_pushes_the_minimum_to_its_end():
    assert effective_min_iterations(800, 0.5, 500) == 800
    assert effective_min_iterations(800, 0.5, 1100) == 1100
    assert effective_min_iterations(800, 0.0, 1100) == 800  # no oracle
    assert effective_min_iterations(800, 0.5, 0) == 800  # held all run: nothing to wait for


def test_what_a_published_model_records_of_it():
    stop = EarlyStop(patience=1, min_iterations=0)
    assert stop.summary()["best_bb100"] is None
    readings(stop, [3, 2])
    assert stop.summary() == {
        "patience": 1, "min_iterations": 0, "stopped": True, "best_bb100": 3.0, "best_iteration": 100,
    }


def test_the_rule_imports_no_torch():
    import subprocess

    code = "import sys, pokerlab.rl.early_stop; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
