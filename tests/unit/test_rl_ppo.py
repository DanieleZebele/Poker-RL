from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from support import fixed_mix, tiny_model, tiny_parts

from pokerlab.engine.config import GameConfig
from pokerlab.engine.table import Table
from pokerlab.players.rl_agent import DecisionRecord
from pokerlab.rl.action_space import ACTION_DIM
from pokerlab.rl.features import CARDS_DIM, FEATURE_VERSION, OBS_DIM, SUPPORTED_VERSIONS
from pokerlab.rl.global_store import read_sidecar
from pokerlab.rl.policy import EQUITY_SLOTS, PokerActorCritic
from pokerlab.rl.pool_registry import (
    DEFAULT_K_SCHEDULE,
    DEFAULT_RATING,
    PoolMember,
    PoolRegistry,
    k_for_games,
    pairwise_elo_delta,
)
from pokerlab.rl.ppo import (
    IncompatibleCheckpointError,
    PPOConfig,
    TrainingBatch,
    build_batch,
    build_model_from_checkpoint,
    check_compatible,
    entropy_coefficient_at,
    learning_rate_at,
    load_checkpoint,
    ppo_update,
    save_checkpoint,
)
from pokerlab.rl.rollout import HandTrajectory
from pokerlab.rl.train import (
    SelfPlayTrainer,
    TrainConfig,
    entropy_settings,
    parent_shape_mismatch,
    registry_opponents,
)


@pytest.fixture
def model() -> PokerActorCritic:
    torch.manual_seed(0)
    return tiny_model(hidden=64, num_layers=2)


def synthetic_trajectory(length: int, offset: float) -> HandTrajectory:
    decisions = [
        DecisionRecord(
            player_id="p0",
            seat=0,
            features=[offset + i] * OBS_DIM,
            legal_mask=[True] * ACTION_DIM,
            action_index=i % ACTION_DIM,
            log_prob=-float(i),
            value=0.0,
            critic_extra=[0.0] * EQUITY_SLOTS,
        )
        for i in range(length)
    ]
    trajectory = HandTrajectory(seat=0, player_id="p0", decisions=decisions, reward=1.0)
    trajectory.advantages = [offset + 100 + i for i in range(length)]
    trajectory.returns = [offset + 200 + i for i in range(length)]
    return trajectory


def constant_batch(model: PokerActorCritic, advantage: float, size: int = 32) -> TrainingBatch:
    torch.manual_seed(1)
    features = torch.randn(size, OBS_DIM)
    masks = torch.ones(size, ACTION_DIM, dtype=torch.bool)
    actions = torch.zeros(size, dtype=torch.int64)
    with torch.no_grad():
        logits, _ = model(features, masks)
        old_log_probs = torch.distributions.Categorical(logits=logits).log_prob(actions)
    return TrainingBatch(
        features=features,
        masks=masks,
        actions=actions,
        old_log_probs=old_log_probs,
        advantages=torch.full((size,), advantage),
        returns=torch.zeros(size),
        critic_extra=torch.rand(size, EQUITY_SLOTS),
    )


def probability_of_bin_zero(model: PokerActorCritic, batch: TrainingBatch) -> float:
    with torch.no_grad():
        logits, _ = model(batch.features, batch.masks)
        return float(torch.softmax(logits, dim=-1)[:, 0].mean())


def test_build_batch_keeps_decisions_advantages_and_returns_aligned():
    trajectories = [synthetic_trajectory(3, 0.0), synthetic_trajectory(2, 50.0)]
    batch = build_batch(trajectories)

    assert len(batch) == 5
    assert batch.features.shape == (5, OBS_DIM)
    assert batch.masks.shape == (5, ACTION_DIM)
    assert batch.actions.tolist() == [0, 1, 2, 0, 1]
    # Row i must pair the i-th decision with the i-th advantage of the same hand.
    assert batch.advantages.tolist() == [100.0, 101.0, 102.0, 150.0, 151.0]
    assert batch.returns.tolist() == [200.0, 201.0, 202.0, 250.0, 251.0]


def test_update_returns_finite_diagnostics(model):
    batch = constant_batch(model, advantage=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    stats = ppo_update(model, optimizer, batch, PPOConfig(epochs=2, minibatch_size=16))

    assert set(stats) == {
        "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_steps",
        "adv_mean", "adv_std", "grad_norm_policy", "grad_norm_policy_sd", "grad_clipped_policy",
        "grad_norm_critic", "grad_norm_critic_sd",
    }
    for name, value in stats.items():
        assert math.isfinite(value), f"{name} was not finite"
    assert stats["approx_kl"] >= 0.0
    assert 0.0 <= stats["clip_fraction"] <= 1.0
    # Raw (pre-normalisation) advantage statistics: a constant batch of 1.0.
    assert stats["adv_mean"] == pytest.approx(1.0)
    assert stats["adv_std"] == pytest.approx(0.0, abs=1e-6)
    # Two epochs of two minibatches: four steps, each a norm before the cut.
    assert stats["grad_steps"] == 4
    assert stats["grad_norm_policy_sd"] >= 0.0 and 0.0 <= stats["grad_clipped_policy"] <= 1.0


def test_the_policy_is_cut_against_its_threshold_and_the_critic_only_measured(model):
    """A threshold no norm can reach cuts nothing and one every norm exceeds cuts every step;
    the policy's norm reported is the one before the cut. The critic has no clip: its norm is
    reported, and does not depend on the policy's threshold."""
    batch = constant_batch(model, advantage=1.0)
    batch.returns = torch.full_like(batch.returns, 5.0)
    start = copy.deepcopy(model.state_dict())

    def update(policy: float) -> dict[str, float]:
        model.load_state_dict(start)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
        torch.manual_seed(0)   # the same minibatches in both runs
        # Advantage normalisation would zero a constant advantage, and with it the policy's gradient.
        config = PPOConfig(epochs=1, minibatch_size=8, policy_max_grad_norm=policy, normalize_advantages=False)
        return ppo_update(model, optimizer, batch, config)

    loose, tight = update(1e9), update(1e-9)
    assert loose["grad_clipped_policy"] == 0.0 and tight["grad_clipped_policy"] == 1.0
    assert tight["grad_norm_policy"] > 1e-6
    assert loose["grad_norm_critic"] > 0 and tight["grad_norm_critic"] == pytest.approx(loose["grad_norm_critic"])
    assert "grad_clipped_critic" not in loose


def test_the_two_halves_cover_every_trainable_weight_once(model):
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    halves = [id(p) for p in model.policy_parameters()] + [id(p) for p in model.critic_parameters()]
    assert sorted(halves) == sorted(trainable)


def test_a_positive_advantage_makes_the_taken_action_more_likely(model):
    """The gradient-direction check: PPO must push probability toward actions
    that beat the critic's expectation."""
    batch = constant_batch(model, advantage=1.0)
    before = probability_of_bin_zero(model, batch)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Advantage normalisation would zero a constant advantage (std == 0), and
    # the value/entropy terms would muddy an isolated policy-direction check.
    config = PPOConfig(
        epochs=4,
        minibatch_size=32,
        normalize_advantages=False,
        value_coefficient=0.0,
        entropy_coefficient=0.0,
    )
    ppo_update(model, optimizer, batch, config)
    assert probability_of_bin_zero(model, batch) > before


def test_a_negative_advantage_makes_the_taken_action_less_likely(model):
    batch = constant_batch(model, advantage=-1.0)
    before = probability_of_bin_zero(model, batch)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    config = PPOConfig(
        epochs=4,
        minibatch_size=32,
        normalize_advantages=False,
        value_coefficient=0.0,
        entropy_coefficient=0.0,
    )
    ppo_update(model, optimizer, batch, config)
    assert probability_of_bin_zero(model, batch) < before


def test_masked_actions_stay_impossible_after_an_update(model):
    batch = constant_batch(model, advantage=1.0)
    batch.masks[:, 3:] = False
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    ppo_update(model, optimizer, batch, PPOConfig(epochs=3, minibatch_size=16))

    with torch.no_grad():
        logits, _ = model(batch.features, batch.masks)
        probabilities = torch.softmax(logits, dim=-1)
    assert torch.all(probabilities[:, 3:] == 0.0)


def test_checkpoint_round_trips_weights_and_optimizer_state(model, tmp_path):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ppo_update(model, optimizer, constant_batch(model, 1.0), PPOConfig(epochs=1))
    path = tmp_path / "nested" / "agent.pt"
    save_checkpoint(path, model, optimizer, iteration=7, metadata={"note": "test"})

    restored = tiny_model(hidden=64, num_layers=2)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    checkpoint = load_checkpoint(path, restored, restored_optimizer)

    assert checkpoint["iteration"] == 7
    assert checkpoint["metadata"]["note"] == "test"
    for original, loaded in zip(model.parameters(), restored.parameters()):
        assert torch.equal(original, loaded)


def test_a_checkpoint_from_a_different_encoding_is_rejected(model, tmp_path):
    """OBS_DIM changing must fail loudly, not load a silently wrong network."""
    path = tmp_path / "stale.pt"
    save_checkpoint(path, model)
    stale = torch.load(path, weights_only=True)
    stale["obs_dim"] = OBS_DIM + 1
    torch.save(stale, path)

    with pytest.raises(ValueError, match="the encoding changed"):
        load_checkpoint(path, tiny_model(hidden=64, num_layers=2))


def test_a_checkpoint_from_a_stale_feature_version_is_rejected(model, tmp_path):
    """OBS_DIM alone cannot catch this: the position fix reordered what a slot
    means while keeping the vector exactly the same length."""
    path = tmp_path / "old.pt"
    save_checkpoint(path, model)
    stale = torch.load(path, weights_only=True)
    stale["feature_version"] = max(SUPPORTED_VERSIONS) + 1  # a version this build does not serve
    torch.save(stale, path)

    with pytest.raises(IncompatibleCheckpointError, match="different"):
        load_checkpoint(path, tiny_model(hidden=64, num_layers=2))


def test_a_model_is_rebuilt_at_the_shape_it_was_trained_with(tmp_path):
    original = tiny_model(hidden=48, num_layers=1)
    path = tmp_path / "odd_shape.pt"
    save_checkpoint(path, original)

    rebuilt, checkpoint = build_model_from_checkpoint(path)
    assert (rebuilt.hidden, rebuilt.num_layers) == (48, 1)
    assert checkpoint["feature_version"] == FEATURE_VERSION
    assert not any(p.requires_grad for p in rebuilt.parameters())
    for before, after in zip(original.parameters(), rebuilt.parameters()):
        assert torch.equal(before, after)


def test_a_stale_or_unreadable_checkpoint_is_skipped_not_fatal(tmp_path):
    """The store is shared and long-lived; one bad file must not stop training."""
    game = fixed_mix(3)
    save_checkpoint(tmp_path / "good.pt", tiny_model(hidden=32, num_layers=1))
    (tmp_path / "garbage.pt").write_text("not a checkpoint at all")

    stale_path = tmp_path / "stale.pt"
    save_checkpoint(stale_path, tiny_model(hidden=32, num_layers=1))
    stale = torch.load(stale_path, weights_only=True)
    stale["feature_version"] = max(SUPPORTED_VERSIONS) + 1  # a version this build does not serve
    torch.save(stale, stale_path)

    registry = PoolRegistry(directory=tmp_path)
    for label in ("good", "garbage", "stale"):
        registry.members[label] = PoolMember(label=label, ref=f"{label}.pt")

    skipped: list[str] = []
    opponents = registry_opponents(
        registry, game, count=3, on_skip=lambda p, why: skipped.append(p.name)
    )

    assert {o.label for o in opponents} == {"good"}
    assert sorted(skipped) == ["garbage.pt", "stale.pt"]


def test_drawn_opponents_join_the_trainer_pool(tmp_path):
    game = fixed_mix(3)
    save_checkpoint(tmp_path / "veteran.pt", tiny_model(hidden=32, num_layers=1))
    registry = PoolRegistry(directory=tmp_path)
    registry.members["veteran"] = PoolMember(label="veteran", ref="veteran.pt")

    config = TrainConfig(hands_per_iteration=10)
    baseline = SelfPlayTrainer(game, config, **tiny_parts(hidden=32, num_layers=1))
    with_pool = SelfPlayTrainer(
        game,
        config,
        **tiny_parts(hidden=32, num_layers=1),
        extra_opponents=registry_opponents(registry, game, count=1),
    )
    assert len(with_pool._pool) == len(baseline._pool) + 1


def test_a_training_iteration_runs_end_to_end_and_updates_the_weights():
    game = fixed_mix(3)
    trainer = SelfPlayTrainer(
        game,
        TrainConfig(hands_per_iteration=20),
        PPOConfig(epochs=2, minibatch_size=64),
        rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
    )
    before = [p.detach().clone() for p in trainer.model.parameters()]
    stats = trainer.train_iteration()

    assert stats["iteration"] == 1.0
    assert stats["decisions"] > 0
    assert math.isfinite(stats["reward_bb"])
    assert any(
        not torch.equal(old, new) for old, new in zip(before, trainer.model.parameters())
    )


# ---- the ranked pool -----------------------------------------------------


def small_game():
    return fixed_mix(3)


def registry_with_models(tmp_path, count: int, *, max_models: int = 20) -> PoolRegistry:
    registry = PoolRegistry(directory=tmp_path, max_models=max_models)
    for i in range(count):
        save_checkpoint(tmp_path / f"agent-{i}.pt", tiny_model(hidden=32, num_layers=1))
        registry.members[f"agent-{i}"] = PoolMember(
            label=f"agent-{i}", ref=f"agent-{i}.pt"
        )
    return registry


def test_registry_opponents_seat_the_best_models_first(tmp_path):
    registry = registry_with_models(tmp_path, 3)
    registry.members["agent-2"].rating = 1900.0
    registry.members["agent-0"].rating = 1100.0

    opponents = registry_opponents(registry, small_game(), count=3)

    assert [o.label for o in opponents][:1] == ["agent-2"]
    assert "agent-0" in {o.label for o in opponents}


def test_registry_opponents_pad_a_short_pool_up_to_the_requested_count(tmp_path):
    """The point of the request: a table always gets a full field, made up
    by re-seating models when the pool is short of the requested count."""
    registry = registry_with_models(tmp_path, 2)
    opponents = registry_opponents(registry, small_game(), count=20)
    assert len(opponents) == 20


def test_registry_opponents_reuse_one_load_for_a_duplicated_member(tmp_path):
    """A duplicate is the same model seated twice, not a second copy of the
    weights."""
    registry = registry_with_models(tmp_path, 1)
    opponents = registry_opponents(registry, small_game(), count=12)
    by_label = [o for o in opponents if o.label == "agent-0"]
    assert len(by_label) > 1
    assert all(o is by_label[0] for o in by_label)


def test_registry_opponents_is_empty_with_no_models(tmp_path):
    """There is nothing to fall back to: an empty registry seats nothing."""
    registry = PoolRegistry(directory=tmp_path)
    assert registry_opponents(registry, small_game(), count=6) == []


def test_a_broken_checkpoint_in_the_pool_is_skipped_not_fatal(tmp_path):
    registry = registry_with_models(tmp_path, 1)
    (tmp_path / "garbage.pt").write_text("not a checkpoint")
    registry.members["garbage"] = PoolMember(label="garbage", ref="garbage.pt")

    skipped: list[str] = []
    opponents = registry_opponents(
        registry, small_game(), count=3, on_skip=lambda p, why: skipped.append(p.name)
    )

    assert skipped == ["garbage.pt"]
    assert opponents


def test_evaluating_against_the_pool_returns_a_finite_win_rate(tmp_path):
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    assert math.isfinite(trainer.evaluate_against_pool(4, hands=10, seed=3))


def test_evaluating_against_the_pool_rates_every_participant(tmp_path):
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    trainer.evaluate_against_pool(6, hands=10, seed=5)

    assert sum(m.games for m in registry.members.values()) > 0
    assert any(m.rating != DEFAULT_RATING for m in registry.members.values())


def test_the_learner_rating_moves_with_its_results(tmp_path):
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    before = trainer.learner_rating
    trainer.evaluate_against_pool(6, hands=10, seed=11)
    assert trainer.learner_rating != before


def test_the_learner_is_rated_through_the_burn_in_schedule(tmp_path):
    """The rating a run reports has to be able to reach the pool it is playing.

    At the flat K it could not: a session moves a rating by at most `K * 0.5`, so
    at 8 the ten sessions of a first evaluation were worth 40 points against
    pools averaging ~1580, and every one of 17 live workers sat between 1469 and
    1534 whatever its bb/100. The learner is not a registry member, so it counts
    its own rated sessions and reads its K off `DEFAULT_K_SCHEDULE` like anyone
    else -- fast while the rating is unknown, settling as the sessions accrue.
    """
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    assert trainer.learner_games == 0

    trainer.evaluate_against_pool(6, hands=10, seed=5)

    # One rated session per block, counted across evaluations rather than per
    # evaluation: the rating accumulates, so the K that shapes it has to fall as
    # the run goes on instead of re-burning at every reading.
    assert trainer.learner_games == 6
    trainer.evaluate_against_pool(4, hands=10, seed=7)
    assert trainer.learner_games == 10


def test_the_learner_burn_in_expires_within_a_run(tmp_path):
    """A burn-in that never ends is just a jumpy rating. The learner leaves the
    schedule's top tier once it has played `DEFAULT_K_SCHEDULE`'s first threshold
    of rated sessions, so a run's later readings settle rather than chasing the
    last one."""
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    burn_in_games = DEFAULT_K_SCHEDULE[1][0]

    trainer.evaluate_against_pool(burn_in_games, hands=10, seed=13)

    assert trainer.learner_games == burn_in_games
    assert k_for_games(trainer.learner_games) < DEFAULT_K_SCHEDULE[0][1]


def test_the_learner_can_actually_reach_the_rating_of_the_pool_it_beats(tmp_path):
    """The failure this whole change is about: a learner that wins every single
    pairwise comparison against a field rated 80 points above it must be able to
    close that gap inside one run. At the flat K of 8 it could not -- ten
    sessions were worth at most 40 points, so the reported rating stayed near the
    1500 baseline and said nothing about the model."""
    registry = PoolRegistry(directory=tmp_path, k_schedule=DEFAULT_K_SCHEDULE)
    pool_rating = DEFAULT_RATING + 80.0
    for i in range(5):
        registry.members[f"m{i}"] = PoolMember(
            label=f"m{i}", ref=f"m{i}.pt", rating=pool_rating, frozen=True
        )

    rating = DEFAULT_RATING
    for game_index in range(10):
        results = {"learner": 100.0} | {f"m{i}": -20.0 for i in range(5)}
        ratings = {"learner": rating} | {f"m{i}": pool_rating for i in range(5)}
        deltas = registry.record_session_with_ratings(
            results, ratings, k_factors={"learner": k_for_games(game_index)}
        )
        rating += deltas["learner"]

    assert rating > pool_rating
    # Same ten sessions at the flat K of 8 the rating used to be run with: nowhere near.
    flat_k = 8.0
    flat = DEFAULT_RATING
    for _ in range(10):
        results = {"learner": 100.0} | {f"m{i}": -20.0 for i in range(5)}
        ratings = {"learner": flat} | {f"m{i}": pool_rating for i in range(5)}
        flat += pairwise_elo_delta(results, ratings, k_factors=dict.fromkeys(results, flat_k))["learner"]
    assert flat < pool_rating


def test_evaluating_without_a_registry_is_a_clear_error():
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
    )
    with pytest.raises(ValueError, match="registry"):
        trainer.evaluate_against_pool(1, hands=10)


def test_archiving_saves_the_weights_with_the_learners_rating_beside_them(tmp_path):
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
    )
    trainer._learner_rating = 1712.0
    trainer.archive(tmp_path / "agent-new.pt", iteration=25)

    assert (tmp_path / "agent-new.pt").exists()
    assert read_sidecar(tmp_path / "agent-new.pt").rating == 1712.0


def test_archiving_touches_no_registry_and_moves_nothing(tmp_path):
    """The model is published once, at the end of the run: archiving must not edit any ranking or file, so a label never changes weights."""
    registry = registry_with_models(tmp_path, 2)
    before = {label: (m.rating, m.games) for label, m in registry.members.items()}
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    trainer.archive(tmp_path / "agent-new.pt", iteration=10)

    assert {label: (m.rating, m.games) for label, m in registry.members.items()} == before
    assert "agent-new" not in registry.members
    assert not (tmp_path / "registry.json").exists()
    assert not (tmp_path / "retired").exists()
    assert (tmp_path / "agent-0.pt").exists() and (tmp_path / "agent-1.pt").exists()


def test_re_archiving_the_same_path_overwrites_in_place(tmp_path):
    """`main()` writes the final archive, then rewrites it with the run's outcomes
    before publishing: the second call must replace both the weights and the
    recorded rating."""
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
    )
    path = tmp_path / "agent-run.pt"
    trainer._learner_rating = 1550.0
    trainer.archive(path, iteration=10)
    trainer._learner_rating = 1620.0
    trainer.archive(path, iteration=20)

    assert read_sidecar(path).rating == 1620.0
    assert [p.name for p in tmp_path.glob("*.pt")] == ["agent-run.pt"]


def test_evaluating_against_frozen_opponents_moves_only_the_learner(tmp_path):
    """A training run scores its learner against reference points: the drawn
    opponents' ratings must not move, or one run would edit its opponents."""
    registry = registry_with_models(tmp_path, 2)
    for member in registry.members.values():
        member.frozen = True
        member.rating = 1600.0
    trainer = SelfPlayTrainer(
        small_game(),
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )

    trainer.evaluate_against_pool(6, hands=10, seed=5)

    assert all(m.rating == 1600.0 for m in registry.members.values())
    assert trainer.learner_rating != DEFAULT_RATING


# ---- seating a trained model as an opponent -------------------------------


def test_a_checkpoint_can_be_seated_by_path(tmp_path):
    """`model:<path>` is the only bot spec now (see CLAUDE.md, "Heuristic
    bots, removed"), given by path rather than a hardcoded catalog key: a key
    pointing at a checkpoint would break `--list-bots` the moment the file
    went missing."""
    from pokerlab.cli.play import build_players, validate_bot_key

    path = tmp_path / "agent.pt"
    save_checkpoint(path, tiny_model(hidden=32, num_layers=1))
    game = GameConfig(num_players=3, starting_stack=100, small_blind=1, big_blind=2)
    spec = f"model:{path}"
    validate_bot_key(spec)

    players = build_players(3, 0, random.Random(0), [spec, spec], game=game)
    assert sum(1 for p in players if type(p).__name__ == "RLAgentPlayer") >= 1


def test_a_missing_checkpoint_is_rejected_with_a_clear_message(tmp_path):
    from pokerlab.cli.play import validate_bot_key

    with pytest.raises(ValueError, match="no checkpoint at"):
        validate_bot_key(f"model:{tmp_path / 'nope.pt'}")


def test_seating_a_model_without_a_game_config_is_a_clear_error(tmp_path):
    """RLAgentPlayer normalises features by big_blind and starting_stack, which
    an Observation deliberately does not carry."""
    from pokerlab.cli.play import build_players

    path = tmp_path / "agent.pt"
    save_checkpoint(path, tiny_model(hidden=32, num_layers=1))
    with pytest.raises(ValueError, match="GameConfig"):
        build_players(3, 0, random.Random(0), [f"model:{path}"])


def test_seating_a_human_needs_a_factory_for_one():
    """There is no terminal player to fall back on: whoever seats a human says how."""
    from pokerlab.cli.play import build_players

    with pytest.raises(ValueError, match="human_player_factory"):
        build_players(3, 1, random.Random(0), ["model:unused.pt"])


def test_a_table_of_trained_models_plays_without_errors(tmp_path):
    from pokerlab.cli.play import build_players

    for index in range(3):
        save_checkpoint(tmp_path / f"a{index}.pt", tiny_model(hidden=32, num_layers=1))
    game = GameConfig(num_players=3, starting_stack=100, small_blind=1, big_blind=2)
    keys = [f"model:{tmp_path / f'a{i}.pt'}" for i in range(3)]

    table = Table(game, build_players(3, 0, random.Random(1), keys, game=game), rng=random.Random(1))
    total = game.starting_stack * game.num_players
    for _ in range(15):
        table.play_hand()
        # Checked before the rebuy, or conservation would be trivially true.
        assert sum(table.stacks) == total, "chip conservation"
        # Stacks are reset the way evaluation does it: without a rebuy the table
        # busts down below two live seats and the engine refuses to deal.
        table.stacks = [game.starting_stack] * game.num_players


def test_discovery_ranks_models_from_the_global_registry(tmp_path):
    """Every model is in the one shared store with one rating, so 'the best'
    means the same wherever you sit."""
    from pokerlab.cli.play import discover_trained_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    (tmp_path / "models").mkdir()
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    for label, rating in (("vm-a-agent", 1500.0), ("vm-b-agent", 1900.0)):
        (tmp_path / "models" / f"{label}.pt").write_bytes(b"weights")
        registry.members[label] = PoolMember(
            label=label, ref=str(tmp_path / "models" / f"{label}.pt"), rating=rating
        )
    registry.save()

    found = discover_trained_models(tmp_path, limit=10)
    assert [label for label, _p, _r in found] == ["vm-b-agent", "vm-a-agent"]


def test_discovery_skips_registry_entries_whose_file_is_gone(tmp_path):
    from pokerlab.cli.play import discover_trained_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    registry.members["ghost"] = PoolMember(label="ghost", ref="ghost.pt")
    registry.save()
    assert discover_trained_models(tmp_path, fallback_dir=None) == []


def test_discovery_finds_a_model_whose_ref_is_stale_by_looking_it_up_by_label(tmp_path):
    """A `ref` left pointing at an old location must not hide a top model: the
    checkpoint is found in the shared store by its label instead."""
    from pokerlab.cli.play import discover_global_top_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "moved.pt").write_bytes(b"weights")
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    registry.members["moved"] = PoolMember(
        label="moved", ref="machines/old/pool/moved.pt", rating=1800.0
    )
    registry.save()

    found = discover_global_top_models(global_dir, limit=3)
    assert [(label, path) for label, path, _r in found] == [("moved", tmp_path / "models" / "moved.pt")]


def test_discover_global_top_models_reads_the_one_shared_scale(tmp_path):
    """Unlike discover_trained_models, this reads rl/global_arena.py's single
    cross-machine registry rather than approximating 'best' per machine."""
    from pokerlab.cli.play import discover_global_top_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    elsewhere = tmp_path / "machines" / "vm-a" / "pool"
    elsewhere.mkdir(parents=True)
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    for label, rating in (("weak", 1400.0), ("strong", 1900.0), ("mid", 1600.0)):
        path = elsewhere / f"{label}.pt"
        path.write_bytes(b"weights")
        registry.members[label] = PoolMember(
            label=label, ref=str(path), rating=rating
        )
    registry.save()

    found = discover_global_top_models(global_dir, limit=2)
    assert [label for label, _p, _r in found] == ["strong", "mid"]


def test_discover_global_top_models_skips_missing_files(tmp_path):
    """A global-registry `ref` can point anywhere on the volume; a file that
    has since moved or been deleted must not break the whole list."""
    from pokerlab.cli.play import discover_global_top_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    present = tmp_path / "present.pt"
    present.write_bytes(b"weights")
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    registry.members["ghost"] = PoolMember(
        label="ghost", ref=str(tmp_path / "gone.pt"), rating=2000.0
    )
    registry.members["present"] = PoolMember(
        label="present", ref=str(present), rating=1000.0
    )
    registry.save()

    found = discover_global_top_models(global_dir, limit=5)
    assert [label for label, _p, _r in found] == ["present"]


def test_discover_global_top_models_on_a_missing_registry_is_empty(tmp_path):
    from pokerlab.cli.play import discover_global_top_models

    assert discover_global_top_models(tmp_path / "nope", fallback_dir=None) == []
    assert discover_global_top_models(tmp_path / "nope", fallback_dir=tmp_path / "also-nope") == []


def test_with_no_checkpoints_the_models_come_from_the_top_models_folder(tmp_path):
    import json

    from pokerlab.cli.play import discover_global_top_models, discover_trained_models

    top = tmp_path / "top_models"
    top.mkdir()
    for label in ("mid", "best", "unrated"):
        (top / f"{label}.pt").write_bytes(b"weights")
    (top / "ratings.json").write_text(
        json.dumps({"ratings": {"mid": 1820.0, "best": 1847.8, "gone": 1900.0}}), encoding="utf-8"
    )
    found = discover_global_top_models(tmp_path / "no-global", limit=5, fallback_dir=top)
    # rated best first; a rating with no file is skipped; an unrated file comes last
    assert [(label, rating) for label, _p, rating in found] == [
        ("best", 1847.8), ("mid", 1820.0), ("unrated", 1500.0)
    ]
    assert discover_trained_models(tmp_path, fallback_dir=top)[0][0] == "best"
    assert len(discover_global_top_models(tmp_path / "no-global", limit=2, fallback_dir=top)) == 2


def test_the_registry_wins_over_the_top_models_folder(tmp_path):
    from pokerlab.cli.play import discover_global_top_models
    from pokerlab.rl.pool_registry import PoolMember, PoolRegistry

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    (tmp_path / "live.pt").write_bytes(b"weights")
    registry = PoolRegistry(directory=global_dir, max_models=10**9)
    registry.members["live"] = PoolMember(label="live", ref=str(tmp_path / "live.pt"))
    registry.save()
    top = tmp_path / "top_models"
    top.mkdir()
    (top / "copy.pt").write_bytes(b"weights")
    assert [label for label, _p, _r in discover_global_top_models(global_dir, fallback_dir=top)] == ["live"]


def test_the_fallback_folder_is_the_one_push_top_models_writes():
    from pokerlab.cli import play
    from pokerlab.rl import push_top_models

    assert str(play.TOP_MODELS_DIR) == push_top_models.DEFAULT_DIR
    assert play.TOP_MODELS_RATINGS == push_top_models.RATINGS_FILE


# ---- what a published model remembers about the run that made it --------------


def _train_args(**overrides):
    from types import SimpleNamespace

    values = {
        "hp_arm": "sampled", "parent_label": "", "hidden": 512, "num_layers": 3, "head_hidden": 256, "head_layers": 1, "critic_bins": 0, "machine": "host-a", "seed": 7, "resume": False,
        "iterations": 1000, "hands": 512, "table_weights": [25.0, 20.0, 15.0, 10.0, 10.0, 10.0, 5.0, 5.0],
        "stack_min_bb": 1.0, "stack_max_bb": 100.0, "sb": 50, "bb": 100,
        "lr": 3e-4, "ppo_epochs": 4, "clip_epsilon": 0.2,
        "opponent_probability": 0.5,
        "minibatch_size": 1024, "gae_lambda": 0.95, "value_coef": 0.5, "policy_max_grad_norm": 0.5,
        "pool_models": 20, "table_hands": 200, "concurrent_tables": 8, "pool_top_share": 0.5, "pool_top_n": 100,
        "lr_anneal_final": 1e-5, "lr_anneal_iterations": 500, "entropy_anneal_start": 0.1,
        "entropy_anneal_final": 1e-4, "entropy_anneal_iterations": 500, "style_share": 0.3,
        "style_spread": 0.5, "style_temperature_spread": 0.2, "style_jitter": 0.1,
        "belief_oracle": 0.0, "belief_oracle_iterations": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_run_metadata_records_every_swept_axis():
    """Anything a worker's settings can differ by has to be in here, or the run
    it produced cannot be attributed to the settings that produced it -- which
    is the whole reason the metadata slot is being filled at all."""
    from pokerlab.rl.train import run_metadata

    recorded = run_metadata(_train_args(lr=7e-4, hands=1024, ppo_epochs=2))

    for axis in (
        "lr", "hands", "ppo_epochs", "clip_epsilon",
        "opponent_probability", "pool_top_share", "pool_top_n",
        "minibatch_size", "gae_lambda", "value_coef", "policy_max_grad_norm",
        "lr_anneal_final", "lr_anneal_iterations", "entropy_anneal_start", "entropy_anneal_final",
        "entropy_anneal_iterations", "style_share", "style_spread", "style_temperature_spread",
        "style_jitter", "belief_oracle", "belief_oracle_iterations",
    ):
        assert axis in recorded, axis
    assert (recorded["lr"], recorded["hands"], recorded["ppo_epochs"]) == (7e-4, 1024, 2)


def test_run_metadata_records_which_arm_the_worker_was_in():
    """Runs that inherited their settings have them correlated with their
    parent's quality, so a response curve can only be read off the sampled arm.
    Without this field the two are indistinguishable afterwards."""
    from pokerlab.rl.train import run_metadata

    assert run_metadata(_train_args(hp_arm="inherited"))["hp_arm"] == "inherited"
    assert run_metadata(_train_args())["hp_arm"] == "sampled"


def test_the_metadata_survives_the_round_trip_into_a_published_model(tmp_path):
    """It has to come back out of the checkpoint: the next generation reads a
    parent's settings from exactly here to inherit and perturb them."""
    from pokerlab.rl.ppo import save_checkpoint
    from pokerlab.rl.train import run_metadata

    path = tmp_path / "agent.pt"
    save_checkpoint(path, tiny_model(), metadata=run_metadata(_train_args(lr=9e-4)))

    reloaded = torch.load(path, map_location="cpu", weights_only=True)

    assert reloaded["metadata"]["lr"] == 9e-4
    assert reloaded["metadata"]["schema"] >= 1


def test_a_schema_version_travels_with_it():
    """So an analysis can refuse a mixture of schemas instead of averaging
    across fields that changed meaning."""
    from pokerlab.rl.train import RUN_METADATA_VERSION, run_metadata

    assert run_metadata(_train_args())["schema"] == RUN_METADATA_VERSION


# ---- the Elo fill-in phase --------------------------------------------------

GAME6 = fixed_mix(6, stack_bb=100)


def _fill_args(tmp_path, **overrides):
    values = {
        "scratch_dir": tmp_path / "scratch",
        "fill_stop_file": str(tmp_path / "FILL_STOP"),
        "fill_deadline_minutes": 60.0,
        "fill_sessions": 10, "draw_tiers": "10, 100, 1000, all",
        "global_dir": tmp_path / "global",
        "global_root": tmp_path,
        "global_sample": 50,
        "global_benchmark_sample": 5, "session_workers": 1,
        "session_hands": 1000,
        "global_lock_seconds": 120,
        "k_schedule": "0:16, 100:2",
        "machine": "host-a",
        "device": "cpu",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeSessions:
    """Stands in for `run_population_sessions`, recording how it was called."""

    def __init__(self, *, sessions_played=4, played=55, stop_after=None, stop_file=None):
        self.calls = []
        self._sessions = sessions_played
        self._played = played
        # The supervisor's stop flag going up after this many passes.
        self._stop_after = stop_after
        self._stop_file = stop_file

    def __call__(self, **kwargs):
        from pokerlab.rl.global_arena import PopulationSessionsReport

        self.calls.append(kwargs)
        if self._stop_after is not None and len(self.calls) >= self._stop_after:
            self._stop_file.touch()
        return PopulationSessionsReport(
            played=self._played,
            sessions_played=self._sessions,
            # Far larger, as on a real fleet: this merge folded in every other
            # machine's pending results too.
            sessions=self._sessions + 900,
        )


def _patch_sessions(monkeypatch, fake):
    import pokerlab.rl.global_arena as arena
    import pokerlab.rl.train as train_module

    monkeypatch.setattr(arena, "run_population_sessions", fake)
    # Only `.members` is read, to build the rating map the top bias needs.
    monkeypatch.setattr(
        train_module, "load_ranking", lambda _dir: SimpleNamespace(members={})
    )


def test_the_fill_in_stops_once_the_supervisor_says_so(tmp_path, monkeypatch):
    from pokerlab.rl.train import run_elo_fill_in

    fake = FakeSessions(sessions_played=4, stop_after=2, stop_file=tmp_path / "FILL_STOP")
    _patch_sessions(monkeypatch, fake)

    passes, sessions = run_elo_fill_in(_fill_args(tmp_path), GAME6)

    # The flag is checked between passes: the pass it went up in still finishes.
    assert (passes, sessions) == (2, 8)


def test_a_stop_flag_that_is_already_up_ends_the_phase_before_any_round(tmp_path, monkeypatch):
    from pokerlab.rl.train import run_elo_fill_in

    fake = FakeSessions()
    _patch_sessions(monkeypatch, fake)
    (tmp_path / "FILL_STOP").touch()  # the generation is already over

    assert run_elo_fill_in(_fill_args(tmp_path), GAME6) == (0, 0)
    assert fake.calls == []


def test_the_deadline_is_the_only_cap_when_nothing_says_stop(tmp_path, monkeypatch):
    """A worker whose supervisor died must stop on its own."""
    from pokerlab.rl.train import run_elo_fill_in

    fake = FakeSessions(sessions_played=1)
    _patch_sessions(monkeypatch, fake)

    passes, sessions = run_elo_fill_in(
        # No stop file will ever appear, and no time to play in.
        _fill_args(tmp_path, fill_stop_file="", fill_deadline_minutes=0.0), GAME6
    )

    assert (passes, sessions) == (0, 0)


def test_the_deadline_waits_while_another_worker_is_still_training(
    tmp_path, monkeypatch, capsys
):
    """The supervisor touches the hold while some worker of the generation still
    works; every move restarts the cap, so a fast worker keeps filling for as long
    as the slow ones train, and only a hold that stopped moving lets the cap run."""
    import pokerlab.rl.train as train_module
    from pokerlab.rl.train import run_elo_fill_in

    _patch_sessions(monkeypatch, FakeSessions(sessions_played=1))
    # The first reading is the one taken as the phase starts; the next three moved
    # (another worker still training), then the hold stands still.
    beats = iter([1, 2, 3, 4])
    monkeypatch.setattr(train_module, "_hold_beat", lambda _path: next(beats, 4))

    # No time at all on the cap: only the hold keeps the phase going.
    passes, sessions = run_elo_fill_in(_fill_args(tmp_path, fill_deadline_minutes=0.0), GAME6)

    assert (passes, sessions) == (3, 3)
    assert "tetto sospeso" in capsys.readouterr().out


def test_the_hold_sits_beside_the_stop_flag_and_is_read_by_its_moves(tmp_path):
    import os

    from pokerlab.rl.phases import FILL_HOLD_FILENAME, fill_hold_path
    from pokerlab.rl.train import _hold_beat

    stop = tmp_path / "state" / "FILL_STOP"
    hold = fill_hold_path(stop)
    assert hold == tmp_path / "state" / FILL_HOLD_FILENAME
    assert _hold_beat(None) is None
    assert _hold_beat(hold) is None  # not touched yet
    hold.parent.mkdir(parents=True)
    hold.touch()
    os.utime(hold, ns=(1_000, 1_000))
    first = _hold_beat(hold)
    os.utime(hold, ns=(2_000, 2_000))
    assert _hold_beat(hold) != first


def test_a_fill_in_pass_can_never_prune(tmp_path, monkeypatch):
    """It draws with a top bias, and eligibility for deletion is a percentile of
    games -- so a pruning pass under this draw would eat the middle of the
    population instead of its bottom."""
    from pokerlab.rl.global_arena import NO_PRUNE_TRIGGER
    from pokerlab.rl.train import run_elo_fill_in

    fake = FakeSessions(stop_after=1, stop_file=tmp_path / "FILL_STOP")
    _patch_sessions(monkeypatch, fake)

    run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert fake.calls[0]["trigger_size"] == NO_PRUNE_TRIGGER
    assert fake.calls[0]["draw"] is not None
    assert fake.calls[0]["sessions"] == 10


def test_the_worker_counts_the_sessions_it_played_not_the_ones_it_merged(
    tmp_path, monkeypatch
):
    """`sessions` counts what the merge folded in from every machine, which on a
    busy fleet is thousands -- reading it would report that as this worker's."""
    from pokerlab.rl.train import run_elo_fill_in

    fake = FakeSessions(sessions_played=2, stop_after=3, stop_file=tmp_path / "FILL_STOP")
    _patch_sessions(monkeypatch, fake)

    passes, sessions = run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert (passes, sessions) == (3, 6)


def test_the_supervisor_is_told_this_worker_is_only_waiting(tmp_path, monkeypatch):
    """The marker is the worker's half of the handshake: without it the
    supervisor waits for a worker that is waiting for the supervisor."""
    from pokerlab.rl.phases import FILL_DRAINING_FILENAME
    from pokerlab.rl.train import run_elo_fill_in

    seen = []
    marker_path = tmp_path / "scratch" / FILL_DRAINING_FILENAME

    class WatchingSessions(FakeSessions):
        def __call__(self, **kwargs):
            seen.append(marker_path.exists())
            return super().__call__(**kwargs)

    _patch_sessions(monkeypatch, WatchingSessions(stop_after=1, stop_file=tmp_path / "FILL_STOP"))

    run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert seen == [True]  # up before the very first pass
    assert not marker_path.exists()  # and gone afterwards


def test_a_broken_pass_costs_the_extra_passes_and_nothing_else(tmp_path, monkeypatch):
    """By this point the run has trained, published and been rated; a failure in
    a bonus phase must not turn that into a failed process."""
    from pokerlab.rl.phases import FILL_DRAINING_FILENAME
    from pokerlab.rl.train import run_elo_fill_in

    def explode(**_kwargs):
        raise RuntimeError("il volume e' sparito")

    _patch_sessions(monkeypatch, explode)

    passes, sessions = run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert (passes, sessions) == (0, 0)
    # The marker is cleared on the error path too, or the next generation's
    # supervisor reads a stale directory as a worker already draining.
    assert not (tmp_path / "scratch" / FILL_DRAINING_FILENAME).exists()


def test_an_empty_store_ends_the_phase_instead_of_spinning(tmp_path, monkeypatch):
    from pokerlab.rl.train import run_elo_fill_in

    _patch_sessions(monkeypatch, FakeSessions(played=0, sessions_played=0))

    passes, sessions = run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert (passes, sessions) == (0, 0)


def test_the_ranking_is_re_read_for_every_round(tmp_path, monkeypatch):
    """The previous pass just moved the ratings the top bias is computed from,
    and so did every other machine."""
    import pokerlab.rl.global_arena as arena_module
    from pokerlab.rl.train import run_elo_fill_in

    reads = []
    _patch_sessions(
        monkeypatch, FakeSessions(sessions_played=1, stop_after=3, stop_file=tmp_path / "FILL_STOP")
    )
    monkeypatch.setattr(
        arena_module,
        "load_ranking",
        lambda _dir: reads.append(1) or SimpleNamespace(members={}),
    )

    run_elo_fill_in(_fill_args(tmp_path), GAME6)

    assert len(reads) == 3


def test_run_metadata_records_everything_the_run_resolved_to():
    """With a config file a run's settings are not recoverable from its command
    line, so the model carries them -- the evaluation and population knobs too,
    not only the swept axes. Per-machine values and paths stay out."""
    pytest.importorskip("torch")
    from pokerlab.rl.train import run_metadata

    recorded = run_metadata(_train_args(eval_sessions=10, global_sample=50, models_dir=Path("m")))
    assert recorded["settings"]["eval_sessions"] == 10
    assert recorded["settings"]["global_sample"] == 50
    assert "models_dir" not in recorded["settings"] and "machine" not in recorded["settings"]


def test_a_validation_pass_plays_the_sizes_of_the_mixture(tmp_path):
    from pokerlab.rl.table_mix import TableMix

    mix = TableMix(weights=(1, 1, 0, 0, 0, 0, 0, 0), stack_min_bb=5.0, stack_max_bb=50.0,
                   small_blind=1, big_blind=2)
    registry = registry_with_models(tmp_path, 2)
    trainer = SelfPlayTrainer(
        mix,
        TrainConfig(hands_per_iteration=10),
        **tiny_parts(hidden=32, num_layers=1),
        registry=registry,
    )
    assert math.isfinite(trainer.evaluate_against_pool(10, hands=5, seed=4))
    assert trainer.learner_games == 10


def test_the_entropy_bonus_falls_geometrically_and_then_stays_at_the_final_value():
    config = PPOConfig(entropy_coefficient=0.1, entropy_coefficient_final=0.0001,
                       entropy_anneal_iterations=300)
    assert entropy_coefficient_at(config, 1) == pytest.approx(0.1)
    # Halfway in iterations is halfway in orders of magnitude, not in value.
    assert entropy_coefficient_at(config, 151) == pytest.approx(math.sqrt(0.1 * 0.0001))
    assert entropy_coefficient_at(config, 301) == pytest.approx(0.0001)
    assert entropy_coefficient_at(config, 5000) == pytest.approx(0.0001)


def test_without_annealing_the_entropy_bonus_is_the_constant():
    config = PPOConfig(entropy_coefficient=0.02)
    assert [entropy_coefficient_at(config, i) for i in (1, 50, 900)] == [0.02] * 3


def test_annealing_the_entropy_bonus_needs_positive_ends():
    for start, final in ((0.0, 0.001), (0.1, 0.0)):
        with pytest.raises(ValueError):
            PPOConfig(entropy_coefficient=start, entropy_coefficient_final=final,
                      entropy_anneal_iterations=10)
    with pytest.raises(ValueError):
        PPOConfig(entropy_anneal_iterations=-1)


def test_the_fleets_curve_replaces_the_workers_own_constant_when_annealing_is_on():
    args = SimpleNamespace(entropy_anneal_iterations=0,
                           entropy_anneal_start=0.1, entropy_anneal_final=0.0001)
    # Without annealing the bonus is the final value, from the first update.
    assert entropy_settings(args) == {"entropy_coefficient": 0.0001}
    args.entropy_anneal_iterations = 400
    assert PPOConfig(**entropy_settings(args)).entropy_coefficient == 0.1
    assert entropy_settings(args)["entropy_coefficient_final"] == 0.0001


def test_every_iteration_updates_with_that_iterations_entropy_bonus(monkeypatch):
    import pokerlab.rl.train as train_module

    seen = []
    real = train_module.ppo_update
    monkeypatch.setattr(
        train_module, "ppo_update",
        lambda model, optimizer, batch, config: (seen.append(config.entropy_coefficient),
                                                 real(model, optimizer, batch, config))[1],
    )
    trainer = SelfPlayTrainer(
        fixed_mix(3),
        TrainConfig(hands_per_iteration=10),
        PPOConfig(epochs=1, minibatch_size=64, entropy_coefficient=0.1,
                  entropy_coefficient_final=0.001, entropy_anneal_iterations=2),
        rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
    )
    for _ in range(4):
        trainer.train_iteration()
    assert seen == pytest.approx([0.1, math.sqrt(0.1 * 0.001), 0.001, 0.001])


def test_a_training_iteration_with_forked_collectors_runs_and_updates_the_weights():
    trainer = SelfPlayTrainer(
        fixed_mix(3),
        TrainConfig(hands_per_iteration=24, table_hands=8, collect_workers=2),
        PPOConfig(epochs=1, minibatch_size=64),
        rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
    )
    before = [p.detach().clone() for p in trainer.model.parameters()]
    stats = trainer.train_iteration()
    assert stats["decisions"] > 0 and math.isfinite(stats["policy_loss"])
    assert any(not torch.equal(b, a) for b, a in zip(before, trainer.model.parameters()))


def test_forked_collectors_need_the_cpu_and_at_least_one_worker():
    with pytest.raises(ValueError, match="cpu"):
        SelfPlayTrainer(fixed_mix(3), TrainConfig(collect_workers=2), device="cuda",
                        **tiny_parts(hidden=32, num_layers=1))
    with pytest.raises(ValueError, match="at least 1"):
        SelfPlayTrainer(fixed_mix(3), TrainConfig(collect_workers=0),
                        **tiny_parts(hidden=32, num_layers=1))


def two_device_trainer(**kwargs):
    # "cpu" and "cpu:0" are two devices to the trainer, which is what splits the network:
    # the master that trains (cpu:0) and the copy that plays (cpu), with nothing but a CPU
    # to run on. (Only the playing device is ever a `map_location`, which cpu:0 is not.)
    return SelfPlayTrainer(
        fixed_mix(3),
        TrainConfig(hands_per_iteration=12, table_hands=6),
        PPOConfig(epochs=1, minibatch_size=64),
        device="cpu",
        update_device="cpu:0",
        rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
        **kwargs,
    )


def test_with_two_devices_the_network_that_plays_is_a_copy_kept_in_step_with_the_trained_one():
    trainer = two_device_trainer()
    assert trainer.play_model is not trainer.model
    same = lambda: all(
        torch.equal(a, b)
        for a, b in zip(trainer.model.state_dict().values(), trainer.play_model.state_dict().values())
    )
    assert same()
    trainer.train_iteration()  # trains the master, then refreshes the copy
    assert same()


def test_on_one_device_the_network_that_plays_is_the_trained_one():
    trainer = SelfPlayTrainer(fixed_mix(3), TrainConfig(hands_per_iteration=6),
                              rng=random.Random(0), **tiny_parts(hidden=32, num_layers=1))
    assert trainer.play_model is trainer.model


def test_weights_loaded_into_the_trained_network_reach_the_one_that_plays_after_a_sync():
    trainer = two_device_trainer()
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.add_(1.0)
    stale = any(not torch.equal(a, b) for a, b in zip(trainer.model.parameters(), trainer.play_model.parameters()))
    trainer.sync_play_model()
    fresh = all(torch.equal(a, b) for a, b in zip(trainer.model.parameters(), trainer.play_model.parameters()))
    assert stale and fresh


def test_a_split_trainer_plays_its_rated_pass_with_the_copy_not_the_trained_network(tmp_path):
    from pokerlab.rl.table_mix import TableMix

    mix = TableMix(weights=(1, 1, 0, 0, 0, 0, 0, 0), stack_min_bb=5.0, stack_max_bb=50.0,
                   small_blind=1, big_blind=2)
    trainer = SelfPlayTrainer(
        mix,
        TrainConfig(hands_per_iteration=10),
        device="cpu",
        update_device="cpu:0",
        registry=registry_with_models(tmp_path, 2),
        **tiny_parts(hidden=32, num_layers=1),
    )
    assert trainer.play_model is not trainer.model
    assert math.isfinite(trainer.evaluate_against_pool(2, hands=4, seed=2))


def test_a_saved_checkpoint_holds_cpu_tensors(tmp_path):
    trainer = two_device_trainer()
    path = tmp_path / "m.pt"
    save_checkpoint(path, trainer.model, iteration=0)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    assert all(t.device.type == "cpu" for t in state.values())


def test_update_device_resolution():
    from pokerlab.rl.device import resolve_update_device

    assert resolve_update_device("same", "cpu") == "cpu"
    assert resolve_update_device("cuda", "cpu") == "cuda"
    assert resolve_update_device("auto", "cpu") in ("cpu", "cuda")


def test_only_checkpoints_of_the_same_network_are_accepted_as_parents(tmp_path):
    from pokerlab.rl.train import same_network_filter

    wide = tiny_model(hidden=64, num_layers=2)
    narrow = tiny_model(hidden=32, num_layers=1)
    for name, model in (("wide", wide), ("narrow", narrow)):
        save_checkpoint(tmp_path / f"{name}.pt", model, None, iteration=0)
    (tmp_path / "broken.pt").write_bytes(b"not a checkpoint")

    accepts = same_network_filter(wide.shape, wide.equity)

    assert accepts(tmp_path / "wide.pt")
    assert not accepts(tmp_path / "narrow.pt")  # another trunk
    assert not accepts(tmp_path / "broken.pt")  # unreadable
    assert not accepts(tmp_path / "missing.pt")
    assert not same_network_filter(wide.shape, {**wide.equity, "hidden": 9999})(tmp_path / "wide.pt")


def test_without_a_shape_any_trunk_is_a_parent_but_not_other_inputs(tmp_path):
    """With the weights from scratch the shape is a setting of the sweep, so a parent of any
    shape gives its settings; what it read (encoder, feature version) still has to match."""
    from pokerlab.rl.train import same_network_filter

    wide = tiny_model(hidden=64, num_layers=2)
    narrow = tiny_model(hidden=32, num_layers=1, residual=1)
    old = tiny_model(hidden=32, num_layers=1, feature_version=4)
    for name, model in (("wide", wide), ("narrow", narrow), ("old", old)):
        save_checkpoint(tmp_path / f"{name}.pt", model, None, iteration=0)

    any_shape = same_network_filter(None, wide.equity)
    assert any_shape(tmp_path / "wide.pt") and any_shape(tmp_path / "narrow.pt")
    assert not any_shape(tmp_path / "old.pt")  # another feature version
    assert not same_network_filter(None, {**wide.equity, "hidden": 9999})(tmp_path / "wide.pt")
    # and asked with a shape, the same cache still tells the shapes apart
    assert not same_network_filter(wide.shape, wide.equity)(tmp_path / "narrow.pt")


def test_a_validation_pass_gives_the_same_result_whether_forked_copies_play_it_or_not(tmp_path):
    from pokerlab.rl.table_mix import TableMix

    mix = TableMix(weights=(1, 1, 1, 0, 0, 0, 0, 0), stack_min_bb=5.0, stack_max_bb=50.0,
                   small_blind=1, big_blind=2)

    def run(workers, name):
        torch.manual_seed(0)
        trainer = SelfPlayTrainer(
            mix,
            TrainConfig(hands_per_iteration=10, session_workers=workers),
            registry=registry_with_models(tmp_path / name, 3),
            **tiny_parts(hidden=32, num_layers=1),
        )
        rate = trainer.evaluate_against_pool(8, hands=6, seed=3)
        return rate, trainer.learner_rating, trainer.learner_games

    assert run(1, "serial") == run(3, "forked")


def test_refreshing_the_opponents_changes_who_fills_the_seats_from_the_next_table(tmp_path):
    from pokerlab.rl.rollout import OpponentPool

    trainer = SelfPlayTrainer(
        fixed_mix(3), TrainConfig(hands_per_iteration=10, table_hands=5),
        registry=registry_with_models(tmp_path, 2), **tiny_parts(hidden=32, num_layers=1),
    )
    other = registry_with_models(tmp_path / "other", 3)
    trainer.refresh_opponents([], other)  # no opponents: every seat goes to the learner

    assert len(trainer._pool) == 0 and trainer._registry is other
    assert trainer.train_iteration()["decisions"] > 0
    assert isinstance(trainer._pool, OpponentPool)


def test_the_hands_of_an_iteration_are_split_into_even_blocks_with_no_small_leftover():
    from pokerlab.rl.train import hand_blocks

    assert hand_blocks(67_600, 10_000) == [9_658] + [9_657] * 6
    assert hand_blocks(20_800, 10_000) == [6_934, 6_933, 6_933]
    assert hand_blocks(20_000, 10_000) == [10_000, 10_000]
    assert hand_blocks(9_000, 10_000) == [9_000]
    assert hand_blocks(9_000, 0) == [9_000]
    for total, block in [(67_600, 10_000), (10, 4), (7, 1), (101, 50)]:
        blocks = hand_blocks(total, block)
        assert sum(blocks) == total and max(blocks) <= block and max(blocks) - min(blocks) <= 1


def test_the_pool_is_drawn_again_before_every_block_of_hands_but_the_runs_first(tmp_path):
    trainer = SelfPlayTrainer(
        fixed_mix(3), TrainConfig(hands_per_iteration=10, table_hands=5, pool_refresh_hands=4),
        registry=registry_with_models(tmp_path, 2), **tiny_parts(hidden=32, num_layers=1),
    )
    others = [registry_with_models(tmp_path / f"other{n}", 2) for n in range(2)]
    played: list[tuple[int, object]] = []
    collect = trainer._collector.collect

    def recording_collect(num_hands, **kwargs):
        played.append((num_hands, trainer._registry))
        return collect(num_hands, **kwargs)

    trainer._collector.collect = recording_collect
    refreshes = []

    def refresh():
        registry = others[len(refreshes) % 2]
        refreshes.append(registry)
        trainer.refresh_opponents(registry_opponents(registry, fixed_mix(3)), registry)

    assert trainer.train_iteration(refresh)["decisions"] > 0
    assert [hands for hands, _ in played] == [4, 3, 3]
    assert len(refreshes) == 2  # before the second and third blocks: the first plays the start's
    assert [registry for _, registry in played[1:]] == refreshes

    trainer.train_iteration(refresh)
    assert len(refreshes) == 5  # every block of a later iteration starts with a new pool

    played.clear()
    trainer.train_iteration()  # no refresh given: one block, whatever pool_refresh_hands says
    assert [hands for hands, _ in played] == [10]


def test_a_refresh_draws_the_whole_pool_again_and_loads_only_the_newcomers(tmp_path):
    from pokerlab.rl.train import refreshed_opponents

    registry_with_models(tmp_path / "models", 8)
    args = SimpleNamespace(
        global_dir=tmp_path / "global", models_dir=tmp_path / "models", pool_models=3,
        pool_top_share=0.0, pool_top_n=50, device="cpu",
    )
    loaded: dict = {}
    first, opponents, registry = refreshed_opponents(args, small_game(), loaded, random.Random(1))
    assert len(first) == len(opponents) == 3 and set(loaded) == {m.label for m in first}
    assert set(registry.members) == {m.label for m in first} and all(m.frozen for m in first)

    kept_objects = dict(loaded)
    second, opponents, _registry = refreshed_opponents(args, small_game(), loaded, random.Random(2))

    assert {m.label for m in second} != {m.label for m in first}
    assert set(loaded) == {m.label for m in second}  # the ones that left are freed
    for member in second:  # one drawn again keeps the object it had: no second load
        if member.label in kept_objects:
            assert loaded[member.label] is kept_objects[member.label]


def test_the_learning_rate_falls_geometrically_from_the_workers_own_to_the_fleets_final_value():
    config = PPOConfig(learning_rate=1e-3, learning_rate_final=1e-5,
                       learning_rate_anneal_iterations=200)
    assert learning_rate_at(config, 1) == pytest.approx(1e-3)
    assert learning_rate_at(config, 101) == pytest.approx(math.sqrt(1e-3 * 1e-5))
    assert learning_rate_at(config, 201) == pytest.approx(1e-5)
    assert learning_rate_at(config, 9000) == pytest.approx(1e-5)


def test_without_annealing_the_learning_rate_is_the_constant():
    config = PPOConfig(learning_rate=2e-4)
    assert [learning_rate_at(config, i) for i in (1, 50, 900)] == [2e-4] * 3


def test_annealing_the_learning_rate_needs_positive_ends():
    for start, final in ((0.0, 1e-5), (1e-3, 0.0)):
        with pytest.raises(ValueError):
            PPOConfig(learning_rate=start, learning_rate_final=final,
                      learning_rate_anneal_iterations=10)
    with pytest.raises(ValueError):
        PPOConfig(learning_rate_anneal_iterations=-1)


def test_every_iteration_updates_with_that_iterations_learning_rate():
    trainer = SelfPlayTrainer(
        fixed_mix(3),
        TrainConfig(hands_per_iteration=10),
        PPOConfig(epochs=1, minibatch_size=64, learning_rate=1e-3,
                  learning_rate_final=1e-5, learning_rate_anneal_iterations=2),
        rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
    )
    seen = []
    for _ in range(4):
        trainer.train_iteration()
        seen.append(trainer.optimizer.param_groups[0]["lr"])
    assert seen == pytest.approx([1e-3, 1e-4, 1e-5, 1e-5])



def test_every_minibatch_is_full_and_the_remainder_is_left_out_of_that_epoch(model):
    """10 decisions in minibatches of 4: two steps an epoch, never a short third of 2."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    stats = ppo_update(model, optimizer, constant_batch(model, 1.0, size=10),
                       PPOConfig(epochs=3, minibatch_size=4))
    assert stats["grad_steps"] == 6


def test_a_batch_smaller_than_one_minibatch_is_used_whole(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    stats = ppo_update(model, optimizer, constant_batch(model, 1.0, size=5),
                       PPOConfig(epochs=2, minibatch_size=16))
    assert stats["grad_steps"] == 2


# ---- snapshots: a model published in the middle of a run ------------------------


def _snapshot_args(tmp_path, **overrides):
    return _train_args(
        scratch_dir=str(tmp_path / "scratch"), models_dir=tmp_path / "models",
        global_dir=tmp_path / "global", benchmark_dir=tmp_path / "benchmark",
        archive_prefix="gen0001-w00", global_lock_seconds=60, device="cpu", session_workers=1,
        session_hands=100, benchmark_resident=2, benchmark_rotate_every=10,
        snapshot_benchmark_sessions=7, **overrides,
    )


def _snapshot_trainer():
    return SelfPlayTrainer(
        fixed_mix(3), TrainConfig(hands_per_iteration=10),
        PPOConfig(epochs=1, minibatch_size=64), rng=random.Random(0),
        **tiny_parts(hidden=32, num_layers=1),
    )


def test_a_snapshot_is_published_as_a_model_of_its_own_at_the_rating_the_anchors_give_it(
    tmp_path, monkeypatch
):
    from pokerlab.rl import benchmark as benchmark_module
    from pokerlab.rl.pool_registry import parse_k_schedule
    from pokerlab.rl.train import publish_snapshot

    seen = {}

    def fake_rate(model, directory, mix, **kwargs):
        seen.update(kwargs)
        return benchmark_module.BenchmarkRating(
            bb_per_100=4.5, sessions=kwargs["sessions"], hands=700, opponents=3,
            rating_after=1632.0, games_after=kwargs["games"] + kwargs["sessions"],
        )

    monkeypatch.setattr(benchmark_module, "rate_against_benchmark", fake_rate)
    refreshed = []
    monkeypatch.setattr(
        "pokerlab.rl.train.write_snapshot", lambda *a, **k: refreshed.append((a, k))
    )
    trainer = _snapshot_trainer()
    trainer.train_iteration()
    games_before, rating_before = trainer.learner_games, trainer.learner_rating
    (tmp_path / "scratch").mkdir()

    label = publish_snapshot(
        _snapshot_args(tmp_path), trainer, fixed_mix(3), run_id="20261014-120000",
        k_schedule=parse_k_schedule("0:16"),
    )

    assert label == "host-a-gen0001-w00-agent-20261014-120000-i0001"
    assert (tmp_path / "models" / f"{label}.pt").exists()
    # It was rated by a pass of its own, started from the learner's rating and games now.
    assert seen["sessions"] == 7 and seen["games"] == games_before and seen["rating"] == rating_before
    # The published model carries what the anchors said, and the registry has it at that rating.
    import torch

    from pokerlab.rl.global_store import read_member

    checkpoint = torch.load(tmp_path / "models" / f"{label}.pt", map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    assert metadata["publish_rating"] == 1632.0 and metadata["benchmark_bb100"] == 4.5
    assert metadata["snapshot_iteration"] == 1
    member = read_member(tmp_path / "global", label)
    assert member.rating == 1632.0 and member.games == games_before + 7
    # The learner goes on from the rating the anchors gave the snapshot, with its own session
    # count, and no file is left under a name the sweep takes.
    assert trainer.learner_rating == 1632.0 and trainer.learner_games == games_before
    assert not list((tmp_path / "scratch").glob("*"))
    # The ranking readers go by is refreshed, or the new model would not show for hours.
    assert len(refreshed) == 1 and refreshed[0][0][0] == tmp_path / "global"
    assert refreshed[0][1].get("force") is True


def test_the_next_snapshot_starts_from_the_rating_the_previous_one_earned(tmp_path, monkeypatch):
    from pokerlab.rl import benchmark as benchmark_module
    from pokerlab.rl.pool_registry import parse_k_schedule
    from pokerlab.rl.train import publish_snapshot

    starts = []
    earned = iter([1640.0, 1655.0])

    def fake_rate(model, directory, mix, **kwargs):
        starts.append(kwargs["rating"])
        return benchmark_module.BenchmarkRating(
            bb_per_100=1.0, sessions=kwargs["sessions"], hands=700, opponents=3,
            rating_after=next(earned), games_after=kwargs["games"] + kwargs["sessions"],
        )

    monkeypatch.setattr(benchmark_module, "rate_against_benchmark", fake_rate)
    monkeypatch.setattr("pokerlab.rl.train.write_snapshot", lambda *a, **k: None)
    trainer = _snapshot_trainer()
    first_start = trainer.learner_rating
    (tmp_path / "scratch").mkdir()

    for iteration in (1, 2):
        trainer.train_iteration()
        publish_snapshot(
            _snapshot_args(tmp_path), trainer, fixed_mix(3), run_id=f"20261014-12000{iteration}",
            k_schedule=parse_k_schedule("0:16"),
        )

    assert starts == [first_start, 1640.0]
    assert trainer.learner_rating == 1655.0


def test_the_snapshot_that_stops_the_run_is_not_published_its_weights_are_the_final_model(
    tmp_path, monkeypatch
):
    """One set of weights under one label: the run publishes these as its final model next."""
    from pokerlab.rl import benchmark as benchmark_module
    from pokerlab.rl.early_stop import EarlyStop
    from pokerlab.rl.pool_registry import parse_k_schedule
    from pokerlab.rl.train import publish_snapshot

    readings = iter([5.0, 4.0, 4.5])

    def fake_rate(model, directory, mix, **kwargs):
        return benchmark_module.BenchmarkRating(
            bb_per_100=next(readings), sessions=kwargs["sessions"], hands=700, opponents=3,
            rating_after=1650.0, games_after=kwargs["games"] + kwargs["sessions"],
        )

    monkeypatch.setattr(benchmark_module, "rate_against_benchmark", fake_rate)
    monkeypatch.setattr("pokerlab.rl.train.write_snapshot", lambda *a, **k: None)
    trainer = _snapshot_trainer()
    (tmp_path / "scratch").mkdir()
    stop = EarlyStop(patience=2)
    labels = []
    for iteration in (1, 2, 3):
        trainer.train_iteration()
        labels.append(
            publish_snapshot(
                _snapshot_args(tmp_path), trainer, fixed_mix(3),
                run_id=f"20261014-12000{iteration}", k_schedule=parse_k_schedule("0:16"),
                early_stop=stop,
            )
        )

    assert labels[0] is not None and labels[1] is not None and labels[2] is None
    assert stop.triggered and stop.best == 5.0 and stop.best_iteration == 1
    assert len(list((tmp_path / "models").glob("*.pt"))) == 2
    # The rating the anchors gave is the learner's: the final pass starts from it.
    assert trainer.learner_rating == 1650.0
    assert not list((tmp_path / "scratch").glob("*"))


def test_a_snapshot_with_no_anchors_to_rate_it_is_not_published(tmp_path, monkeypatch):
    from pokerlab.rl import benchmark as benchmark_module
    from pokerlab.rl.pool_registry import parse_k_schedule
    from pokerlab.rl.train import publish_snapshot

    monkeypatch.setattr(benchmark_module, "rate_against_benchmark", lambda *a, **k: None)
    trainer = _snapshot_trainer()
    trainer.train_iteration()
    (tmp_path / "scratch").mkdir()

    label = publish_snapshot(
        _snapshot_args(tmp_path), trainer, fixed_mix(3), run_id="20261014-120000",
        k_schedule=parse_k_schedule("0:16"),
    )

    assert label is None
    assert not (tmp_path / "models").exists() or not list((tmp_path / "models").glob("*.pt"))
    assert not list((tmp_path / "scratch").glob("*"))


# ---- feature versions: the other version stays servable -------------------------------


def test_a_model_of_the_other_feature_version_saves_loads_and_keeps_its_input_size(tmp_path):
    from pokerlab.rl.features import OBS_DIM_V4

    old = tiny_model(hidden=32, num_layers=1, feature_version=4)
    assert (old.feature_version, old.obs_dim) == (4, OBS_DIM_V4)
    path = tmp_path / "v4.pt"
    save_checkpoint(path, old)

    saved = torch.load(path, weights_only=True)
    assert (saved["feature_version"], saved["obs_dim"]) == (4, OBS_DIM_V4)
    check_compatible(saved, str(path))  # still served by this build

    rebuilt, _checkpoint = build_model_from_checkpoint(path)
    assert (rebuilt.feature_version, rebuilt.obs_dim) == (4, OBS_DIM_V4)
    for before, after in zip(old.parameters(), rebuilt.parameters()):
        assert torch.equal(before, after)

    newest = tiny_model(hidden=32, num_layers=1)
    assert (newest.feature_version, newest.obs_dim) == (FEATURE_VERSION, OBS_DIM)
    assert newest.trunk[0].in_features != old.trunk[0].in_features


def test_weights_of_another_feature_version_are_not_loaded_into_this_network(tmp_path):
    path = tmp_path / "v4.pt"
    save_checkpoint(path, tiny_model(hidden=32, num_layers=1, feature_version=4))

    with pytest.raises(IncompatibleCheckpointError, match="feature version 4"):
        load_checkpoint(path, tiny_model(hidden=32, num_layers=1))


def test_a_model_cannot_claim_a_size_its_version_does_not_have():
    with pytest.raises(ValueError, match="has .* features"):
        PokerActorCritic(obs_dim=OBS_DIM + 1, equity=tiny_model().equity)
    with pytest.raises(ValueError, match="not one this build serves"):
        tiny_model(feature_version=99)


def test_a_parent_must_read_the_same_feature_version(tmp_path):
    from pokerlab.rl.train import same_network_filter

    old = tiny_model(hidden=32, num_layers=1, feature_version=4)
    new = tiny_model(hidden=32, num_layers=1)
    save_checkpoint(tmp_path / "old.pt", old, None, iteration=0)
    save_checkpoint(tmp_path / "new.pt", new, None, iteration=0)

    accepts = same_network_filter(new.shape, new.equity)
    assert accepts(tmp_path / "new.pt") and not accepts(tmp_path / "old.pt")
    assert same_network_filter(old.shape, old.equity, 4)(tmp_path / "old.pt")

    # a run that resumes from it starts from scratch instead, naming what differs
    found = parent_shape_mismatch(tmp_path / "old.pt", new.shape, new.equity)
    assert found is not None and found["feature_version"] == 4
    assert parent_shape_mismatch(tmp_path / "new.pt", new.shape, new.equity) is None


def test_the_policy_function_carries_the_version_of_its_model():
    from pokerlab.rl.policy import make_policy_fn

    assert make_policy_fn(tiny_model(feature_version=4)).feature_version == 4
    assert make_policy_fn(tiny_model()).feature_version == FEATURE_VERSION


def test_a_learner_trains_against_pool_models_of_the_other_feature_version(tmp_path):
    """The store keeps its version-4 models: a run on version 3 draws them as
    opponents like any other, and each is fed the vector it was trained on (a model given
    another version's would fail on the shape of its first layer, not play badly)."""
    from pokerlab.rl.features import OBS_DIM_V4

    game = fixed_mix(3)
    save_checkpoint(tmp_path / "veteran.pt", tiny_model(hidden=32, num_layers=1, feature_version=4))
    registry = PoolRegistry(directory=tmp_path)
    registry.members["veteran"] = PoolMember(label="veteran", ref="veteran.pt")
    opponents = registry_opponents(registry, game, count=1)
    assert [o.label for o in opponents] == ["veteran"]

    widths: set[int] = set()

    def record(module, args, _output):
        if isinstance(module, torch.nn.Linear):
            widths.add(args[0].shape[1])

    handle = torch.nn.modules.module.register_module_forward_hook(record)
    try:
        trainer = SelfPlayTrainer(
            game,
            TrainConfig(hands_per_iteration=12, opponent_probability=1.0),
            PPOConfig(epochs=1, minibatch_size=64),
            rng=random.Random(0),
            **tiny_parts(hidden=32, num_layers=1),
            extra_opponents=opponents,
        )
        stats = trainer.train_iteration()
    finally:
        handle.remove()

    assert stats["decisions"] > 0
    assert trainer.model.feature_version == FEATURE_VERSION
    # The first layer of each policy's trunk reads the features after the card planes and the
    # encoder's output: its width says which encoding the model was fed.
    latent = trainer.model.equity["latent"]
    trunk_inputs = {OBS_DIM - CARDS_DIM + latent, OBS_DIM_V4 - CARDS_DIM + latent}
    assert trunk_inputs <= widths, "the learner read its own vector, the veteran its own"


# -- study settings: residual trunks, dual clip, shrink and perturb ---------------------------


def test_a_residual_network_is_rebuilt_residual_and_an_old_checkpoint_as_plain(tmp_path):
    from pokerlab.rl.policy import ResidualBlock

    residual = tiny_model(hidden=16, num_layers=2, residual=1)
    assert sum(isinstance(m, ResidualBlock) for m in residual.trunk) == 2
    path = tmp_path / "residual.pt"
    save_checkpoint(path, residual)
    rebuilt, _ = build_model_from_checkpoint(path)
    assert rebuilt.residual == 1
    for before, after in zip(residual.parameters(), rebuilt.parameters()):
        assert torch.equal(before, after)

    plain = tmp_path / "plain.pt"
    save_checkpoint(plain, tiny_model(hidden=16, num_layers=2))
    saved = torch.load(plain, weights_only=True)
    del saved["residual"]  # as every checkpoint saved before the setting existed
    torch.save(saved, plain)
    old, _ = build_model_from_checkpoint(plain)
    assert old.residual == 0


def test_the_dual_clip_bounds_a_negative_advantage_and_leaves_the_rest():
    from pokerlab.rl.ppo import clipped_objective

    ratio = torch.tensor([10.0, 10.0, 0.5, 1.1])
    advantages = torch.tensor([-1.0, 1.0, -1.0, -2.0])
    plain = clipped_objective(ratio, advantages, 0.2)
    dual = clipped_objective(ratio, advantages, 0.2, dual_clip=3.0)
    assert plain.tolist() == pytest.approx([-10.0, 1.2, -0.8, -2.2])
    assert dual.tolist() == pytest.approx([-3.0, 1.2, -0.8, -2.2])
    with pytest.raises(ValueError):
        PPOConfig(dual_clip=0.5)


def test_shrink_and_perturb_moves_the_trained_layers_and_not_the_frozen_encoder():
    from pokerlab.rl.ppo import shrink_and_perturb

    model = tiny_model(hidden=16, num_layers=1)
    before = copy.deepcopy(model.state_dict())
    torch.manual_seed(0)
    shrink_and_perturb(model, 0.0)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    shrink_and_perturb(model, 0.5)
    after = model.state_dict()
    assert all(torch.equal(before[k], v) for k, v in after.items() if k.startswith("equity_encoder"))
    assert not torch.equal(before["trunk.0.weight"], after["trunk.0.weight"])
    assert not torch.equal(before["value_head.0.weight"], after["value_head.0.weight"])
    # LayerNorm is not a Linear: left alone
    assert torch.equal(before["trunk.1.weight"], after["trunk.1.weight"])
