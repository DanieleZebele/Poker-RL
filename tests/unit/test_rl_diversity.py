"""Which models the pruning by diversity removes (`rl/diversity.py`)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from pokerlab.rl import diversity
from pokerlab.rl.diversity import distance_matrix, redundant_models


def _signature(probabilities):
    """A signature from per-probe action probabilities `(probes, bins)`."""
    return np.sqrt(np.asarray(probabilities, dtype=np.float32))


def _policy(rng, lean: float, probes: int = 50, bins: int = 11):
    logits = rng.normal(size=(probes, bins)) * 0.3
    logits[:, 0] += lean
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def test_the_distance_is_zero_for_one_policy_and_one_for_policies_that_never_agree():
    a = _signature([[1.0, 0.0], [0.0, 1.0]])
    b = _signature([[0.0, 1.0], [1.0, 0.0]])
    d = distance_matrix([a, a.copy(), b])
    assert d[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert d[0, 2] == pytest.approx(1.0)


def _family(rng):
    base, other = _policy(rng, 0.0), _policy(rng, 3.0)
    near = base * 0.98 + 0.02 / base.shape[1]
    labels = ["top", "copy_hi", "copy_lo", "different"]
    signatures = [_signature(base), _signature(near), _signature(near * 0.999 + 0.001 / base.shape[1]),
                  _signature(other)]
    ratings = {"top": 2000.0, "copy_hi": 1500.0, "copy_lo": 1450.0, "different": 1300.0}
    return labels, signatures, ratings


def test_the_near_copies_go_first_the_lower_rated_of_two_and_the_protected_never():
    labels, signatures, ratings = _family(np.random.default_rng(0))
    removable = {"copy_hi", "copy_lo", "different"}
    assert redundant_models(labels, signatures, removable=removable, count=1, ratings=ratings) == ["copy_lo"]
    order = redundant_models(labels, signatures, removable=removable, count=3, ratings=ratings)
    assert order[:2] == ["copy_lo", "copy_hi"] and order[2] == "different"
    assert redundant_models(labels, signatures, removable=set(), count=3, ratings=ratings) == []


def test_too_many_numbers_read_every_model_on_one_fixed_subset_of_the_probes():
    assert diversity.probe_subset(models=10, probes=100, bins=11, limit=10**6) is None
    subset = diversity.probe_subset(models=100, probes=1000, bins=11, limit=110_000)
    assert len(subset) == 100 and list(subset) == sorted(set(subset))
    again = diversity.probe_subset(models=100, probes=1000, bins=11, limit=110_000)
    assert list(subset) == list(again)  # the same subset every time


def test_a_subset_of_the_probes_keeps_the_choice():
    labels, signatures, ratings = _family(np.random.default_rng(1))
    removable = {"copy_hi", "copy_lo", "different"}
    exact = redundant_models(labels, signatures, removable=removable, count=2, ratings=ratings)
    subset = diversity.probe_subset(models=4, probes=50, bins=11, limit=4 * 11 * 25)
    cut = [signature[subset] for signature in signatures]
    assert redundant_models(labels, cut, removable=removable, count=2, ratings=ratings) == exact


# ---- computing signatures -----------------------------------------------------------------


def _probe_list(hands: int = 4):
    """Decisions of a few four-handed hands of random players, past the preflop too."""
    import random

    from support import make_random_legal_bot

    from pokerlab.engine.config import GameConfig
    from pokerlab.engine.table import Table
    from pokerlab.players.base import Player

    kept = []

    class Keep(Player):
        def __init__(self, seat):
            super().__init__(f"p{seat}", f"p{seat}")
            self.bot = make_random_legal_bot(f"p{seat}", rng=random.Random(seat))

        def act(self, observation, legal):
            kept.append((observation, list(legal)))
            return self.bot.act(observation, legal)

    table = Table(GameConfig(4, 10_000, 50, 100), [Keep(seat) for seat in range(4)], rng=random.Random(3))
    for _ in range(hands):
        table.stacks = [10_000] * 4
        table.play_hand()
    return kept


def test_a_version_5_signature_is_the_same_with_the_beliefs_kept_and_they_are_kept_per_belief_network():
    """The beliefs come from the belief network and the encoder alone: a model that shares them
    (another policy) reads them from the cache, and gets what it would compute itself; a model on
    another belief network has a key of its own."""
    torch = pytest.importorskip("torch")
    import copy

    from support import tiny_belief_model

    probes = _probe_list()
    torch.manual_seed(0)
    model = tiny_belief_model(hidden=16, num_layers=1)
    sibling = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in sibling.trunk.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    stranger = tiny_belief_model(hidden=16, num_layers=1)

    def signature(m, cache=None):
        return diversity.model_signature(m, probes, big_blind=100, starting_stack=10_000, beliefs_cache=cache)

    cache: dict = {}
    assert np.allclose(signature(model, cache), signature(model), atol=1e-6)
    assert len(cache) == 1 and len(next(iter(cache.values()))) == len(probes)
    assert np.allclose(signature(sibling, cache), signature(sibling), atol=1e-6)
    assert len(cache) == 1  # the same belief network: nothing computed again
    assert not np.allclose(signature(sibling), signature(model), atol=1e-3)  # another policy all the same
    assert diversity.beliefs_key(stranger) != diversity.beliefs_key(model)
    assert np.allclose(signature(stranger, cache), signature(stranger), atol=1e-6)
    assert len(cache) == 2
    assert diversity.beliefs_key(object()) is None


def _store(tmp_path, labels):
    torch = pytest.importorskip("torch")
    from support import tiny_model

    from pokerlab.rl.ppo import save_checkpoint

    paths = []
    for seed, label in enumerate(labels):
        path = tmp_path / "models" / f"{label}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        save_checkpoint(path, tiny_model(hidden=8, num_layers=1))
        paths.append((label, path))
    probes = tmp_path / "probes.pkl"
    diversity.save_probes(_probe_list(), probes)
    return paths, probes


def test_the_backfill_skips_what_another_process_signed_meanwhile_and_stops_at_its_limits(tmp_path):
    candidates, probes = _store(tmp_path, ["a", "b", "c", "d"])
    directory = tmp_path / "signatures"
    written = []

    def sign_b_too(label):
        # Another machine signs b while this one is busy with a: it must not be computed twice.
        written.append(label)
        if label == "a":
            diversity.save_signature(directory, "b", np.zeros((3, 11), dtype=np.float32))

    count = diversity.backfill_signatures(directory, probes, candidates, big_blind=100,
                                          starting_stack=10_000, limit=2, on_written=sign_b_too)
    assert count == 2 and written == ["a", "c"]  # b was skipped, and the limit counts what was tried
    assert np.load(directory / "b.npy").shape == (3, 11)  # b untouched
    assert not list(directory.glob(".*partial*"))

    ticks = iter([0.0, 100.0])  # the start, then a first check already past the deadline
    assert diversity.backfill_signatures(directory, probes, candidates, big_blind=100, starting_stack=10_000,
                                         limit=None, seconds=50.0, clock=lambda: next(ticks)) == 0


def test_the_backfill_command_signs_every_model_of_the_store(tmp_path, capsys):
    _candidates, probes = _store(tmp_path, ["x", "y", "z"])
    global_dir = tmp_path / "global"
    assert diversity.main(["--root", str(tmp_path), "--global-dir", str(global_dir),
                           "--probes", str(probes), "--seed", "1"]) == 0
    directory = diversity.signature_dir(global_dir, probes)
    assert sorted(p.stem for p in directory.glob("*.npy")) == ["x", "y", "z"]
    out = capsys.readouterr().out
    assert "3 senza firma" in out and "fatto, 3 calcolate" in out
    assert diversity.main(["--root", str(tmp_path), "--global-dir", str(global_dir),
                           "--probes", str(tmp_path / "missing.pkl")]) == 0
