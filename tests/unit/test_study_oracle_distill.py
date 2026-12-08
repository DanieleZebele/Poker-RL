"""`studies/oracle_distill`: the KL weight's schedule, the forward KL with masked bins, the teacher's
probabilities lined up with the batch's rows, and the paired report of the oracle's worth."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from oracle_distill import (
    Settings,
    _wrapped_build_batch,
    beta_at,
    format_value,
    forward_kl,
)

from pokerlab.rl.policy import MASK_FILL
from pokerlab.rl.ppo import build_batch


def test_beta_falls_linearly_to_zero_or_is_held():
    falling = Settings(teacher=None, beta=0.0, beta_iterations=100)
    assert beta_at(falling, 1) == 0.0
    falling = Settings(teacher="t.pt", beta=1.0, beta_iterations=100)
    assert beta_at(falling, 1) == 1.0
    assert beta_at(falling, 51) == pytest.approx(0.5)
    assert beta_at(falling, 101) == 0.0
    assert beta_at(falling, 500) == 0.0
    held = Settings(teacher="t.pt", beta=2.0)
    assert beta_at(held, 1) == beta_at(held, 1000) == 2.0


def test_a_kl_to_the_teacher_needs_a_teacher():
    with pytest.raises(ValueError):
        Settings(beta=1.0)


def test_the_teacher_is_fed_the_oracle_mixed_or_tilted_only():
    assert Settings(teacher="t.pt", teacher_share=0.5, teacher_mode="tilt").teacher_mode == "tilt"
    with pytest.raises(ValueError):
        Settings(teacher="t.pt", teacher_share=0.5, teacher_mode="swap")


def test_the_forward_kl_ignores_masked_bins_and_is_zero_on_the_teacher():
    mask = torch.tensor([[True, True, False, True]])
    logits = torch.tensor([[0.3, -1.0, 5.0, 0.7]]).masked_fill(~mask, MASK_FILL)
    teacher = torch.softmax(logits, dim=-1)
    assert teacher[0, 2] == 0.0
    assert float(forward_kl(teacher, logits)) == pytest.approx(0.0, abs=1e-6)
    other = torch.tensor([[2.0, 0.0, -3.0, 0.0]]).masked_fill(~mask, MASK_FILL)
    value = float(forward_kl(teacher, other))
    assert math.isfinite(value) and value > 0  # no NaN from the masked bin


def _trajectory(rows):
    decisions = []
    for features, probs in rows:
        decisions.append(SimpleNamespace(
            features=features, legal_mask=[True, True], action_index=0, log_prob=-0.7,
            critic_extra=[0.5], teacher_probs=probs,
        ))
    return SimpleNamespace(decisions=decisions, advantages=[0.1] * len(rows), returns=[0.2] * len(rows))


def test_the_teacher_rows_follow_the_batch_rows(monkeypatch):
    import oracle_distill

    monkeypatch.setattr(oracle_distill, "STATE", SimpleNamespace(teacher_fn=object()))
    trajectories = [_trajectory([([1.0], [1.0, 0.0]), ([2.0], [0.25, 0.75])]), _trajectory([([3.0], [0.5, 0.5])])]
    batch = _wrapped_build_batch(build_batch)(trajectories)
    assert batch.features[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert batch.teacher_probs.tolist() == [[1.0, 0.0], [0.25, 0.75], [0.5, 0.5]]


def test_the_value_report_pairs_every_share_with_the_first():
    results = [{"bb": {"0.0": 1.0, "1.0": 3.0}}, {"bb": {"0.0": -1.0, "1.0": 1.0}}]
    text = format_value(results, [0.0, 1.0], hands=100)
    assert text.startswith("quota 0: +0.0")
    assert "quota 1: +2.0" in text
    assert "(vs 0: +2.0 +- 0.0)" in text


def test_a_placebo_needs_an_oracle_to_replace():
    with pytest.raises(ValueError):
        Settings(teacher="t.pt", teacher_share=0.0, teacher_placebo=True)


def test_the_placebo_hands_are_random_cards_nobody_visible_holds_and_last_the_hand():
    import random

    from oracle_distill import placebo_holes

    true = {0: (0, 1), 1: (2, 3), 2: (4, 5)}
    seen = {0, 1, 10, 11, 12}  # my cards and a flop
    fake = placebo_holes(true, 0, seen, None, random.Random(1))
    assert fake[0] == (0, 1)
    cards = [c for seat in (1, 2) for c in fake[seat]]
    assert len(set(cards)) == 4 and not set(cards) & seen
    # the next decision of the same hand keeps them, unless the board takes one of their cards
    turn = next(c for c in range(52) if c not in seen and c not in cards)
    assert placebo_holes(true, 0, seen | {turn}, fake, random.Random(2)) == fake
    hit = fake[1][0]
    again = placebo_holes(true, 0, seen | {hit}, fake, random.Random(2))
    assert again[2] == fake[2] and hit not in again[1] and not set(again[1]) & (seen | {hit} | set(again[2]))
    # over many hands the fake cards do not follow the true ones
    rng = random.Random(3)
    same = sum(placebo_holes(true, 0, seen, None, rng)[1] == (2, 3) for _ in range(2000))
    assert same < 20
