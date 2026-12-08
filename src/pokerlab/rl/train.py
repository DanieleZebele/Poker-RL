"""Self-play PPO training loop, and the `poker-train` entry point.

Requires the `rl` extra (`pip install -e ".[rl]"`).
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import socket
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from pokerlab.config import (
    ConfigError,
    add_config_arguments,
    format_config,
    parse_with_config,
    resolved_settings,
)
from pokerlab.players.rl_agent import RLAgentPlayer
from pokerlab.rl.action_space import add_raise_sizing_argument, set_raise_sizing
from pokerlab.rl.allin_reward import DEFAULT_ALLIN_RUNOUTS
from pokerlab.rl.belief_inputs import NEAR_COMBOS, ORACLE_MODES
from pokerlab.rl.benchmark import (
    DEFAULT_ANCHOR_ROTATE_EVERY,
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_BENCHMARK_SESSIONS,
    DEFAULT_RESIDENT_ANCHORS,
)
from pokerlab.rl.device import resolve_device, resolve_update_device
from pokerlab.rl.diversity import DEFAULT_PROBES, DEFAULT_PROTECT_TOP
from pokerlab.rl.early_stop import EarlyStop, effective_min_iterations
from pokerlab.rl.equity_net import (
    encoder_config,
    equity_net_from_checkpoint,
    load_encoder_weights,
    load_equity_checkpoint,
)
from pokerlab.rl.features import BUILT_VERSIONS, FEATURE_VERSION
from pokerlab.rl.forking import run_in_copies, torch_seeded
from pokerlab.rl.global_arena import (
    BENCHMARK_GAMES_PERCENTILE,
    BENCHMARK_MARGIN,
    DEFAULT_BENCHMARK_SAMPLE,
    DEFAULT_GLOBAL_DIR,
    DEFAULT_GLOBAL_SESSIONS,
    DEFAULT_POPULATION_SAMPLE,
    DRAW_TIERS,
    draw_tiers_text,
    ranking_for_draw,
)
from pokerlab.rl.global_store import (
    DEFAULT_LOCK_SECONDS,
    DEFAULT_MODELS_DIR,
    load_ranking,
    publish_model,
    write_sidecar,
    write_snapshot,
)
from pokerlab.rl.grad_log import ClipReading, GradientReading, NormReading, format_gradient_line
from pokerlab.rl.memory import release_free_memory
from pokerlab.rl.phases import (
    DONE,
    ELO_FILL,
    ELO_PLAY,
    EVALUATION,
    FILL_DRAINING_FILENAME,
    SERIES,
    fill_hold_path,
    hyperparameters_marker,
    marker,
    progress_marker,
)
from pokerlab.rl.policy import (
    DEFAULT_HEAD_HIDDEN,
    DEFAULT_HEAD_LAYERS,
    DEFAULT_HIDDEN,
    DEFAULT_NUM_LAYERS,
    PokerActorCritic,
    make_critic_fns,
    make_policy_fn,
)
from pokerlab.rl.pool_registry import (
    DEFAULT_ELIMINATION_FRACTION,
    DEFAULT_K_SCHEDULE,
    DEFAULT_POOL_SIZE,
    DEFAULT_POPULATION_TRIGGER,
    DEFAULT_PROTECT_PERCENTILE,
    DEFAULT_RATING,
    PoolMember,
    PoolRegistry,
    format_k_schedule,
    k_for_games,
    k_schedule_text,
    parse_k_schedule,
)
from pokerlab.rl.ppo import (
    PPOConfig,
    build_batch,
    build_model_from_checkpoint,
    check_compatible,
    checkpoint_shape,
    critic_of,
    entropy_coefficient_at,
    learning_rate_at,
    load_checkpoint,
    ppo_update,
    save_checkpoint,
    shrink_and_perturb,
)
from pokerlab.rl.rollout import (
    DANGER_TEXTURES,
    DEFAULT_CONCURRENT_TABLES,
    DEFAULT_TABLE_HANDS,
    CriticFns,
    HandTrajectory,
    Opponent,
    OpponentPool,
    SelfPlayCollector,
    TableBank,
    policy_opponent,
)
from pokerlab.rl.siblings import sibling_parsers
from pokerlab.rl.style_log import format_style_line, merge_style
from pokerlab.rl.styles import StyleConfig, add_style_arguments, style_config_from_args
from pokerlab.rl.sweep_log import (
    WEIGHTS_INHERITED,
    WEIGHTS_SCRATCH,
    SweepObservation,
    write_observation,
)
from pokerlab.rl.table_mix import (
    DEFAULT_SESSION_HANDS,
    TableMix,
    add_table_arguments,
    sizes_text,
    table_mix_from_args,
)
from pokerlab.rl.training_pool import (
    DEFAULT_TOP_N,
    DEFAULT_TOP_SHARE,
    available_labels,
    build_training_registry,
    draw_training_pool,
    format_parent_tiers,
    parse_parent_tiers,
)
from pokerlab.rl.value_diagnostics import (
    ValueDiagnostics,
    format_value_diagnostics,
    value_diagnostics,
)

# Where a run keeps its final model until it is published to the shared store.
DEFAULT_SCRATCH_DIR = Path("checkpoints/scratch")

# The live learner is a session participant but never a pool member: it changes
# every iteration, so persisting it would rate a moving target. Its rating is
# carried on the trainer and written beside each checkpoint it saves.
LEARNER_LABEL = "learner"

# Hands per rated block inside `evaluate_against_pool`, i.e. how long one of its
# sessions is. Elo reads only the *sign* of a block's chip delta, so a short
# session is close to a coin flip: the stronger side finishes ahead barely more
# often than not, and the rating equilibrates far closer to the pool than the
# strength deserves. Session length is the only lever that moves that
# equilibrium; a lower K shrinks the jitter around it and cannot move it.
# One rated session is 1,000 hands, everywhere: the in-run validation, the pass
# against the frozen anchors and the population passes all use the same length,
# because the Elo scale itself is defined by how often a session of that length
# picks the stronger model. A pass of a different length would be a different
# scale silently sharing the same numbers.
# A pass is `--eval-sessions` sessions, with opponents re-drawn from the pool
# before each one.
DEFAULT_EVAL_SESSIONS = 10


def announce(stage: str) -> None:
    """Write the `phase: <stage>` line `poker-loop --status` looks for.

    Its own line, flushed at once: the watcher reads this log while the run is
    still going, and a stage that lasts minutes (the population pass plays
    thousands of hands without printing anything) would otherwise show as
    whatever the last ordinary line said.
    """
    print(marker(stage), flush=True)


# One progress line at most this often. The two stages that report take ~50 and
# ~90 minutes, so this is ~100 and ~180 lines each: enough that `--status` is
# never more than half a minute stale, few enough that the log stays readable
# and the watcher, which re-reads the whole file on every poll, stays cheap.
PROGRESS_EVERY_SECONDS = 30.0

# The `valore ...` lines (`rl/value_diagnostics.py`) are printed on the first
# iteration and then every this many. Two lines of ~12 groups each are too long
# to repeat every iteration, and the spread they report moves slowly.
VALUE_DIAGNOSTICS_EVERY = 10


class PhaseProgress:
    """Throttled `avanzamento` lines for a long, otherwise silent stage.

    The population pass and the benchmark pass each take the better part of
    an hour and print, between them, four lines. `--status` and the dashboard
    could therefore only say "elo: gioco" and leave the operator guessing
    whether the worker was working or wedged -- the 10-minute stale-log warning
    fires routinely inside both -- and could not answer the question actually
    being asked, which is how much is left.

    The pass itself reports every session and knows nothing about cadence;
    deciding how often that reaches the log belongs here, with the rest of what
    a run prints. The ETA is the plainest possible extrapolation of the elapsed
    time, which is the right model for these two stages: every session is the
    same number of hands, so the rate really is flat.
    """

    def __init__(
        self,
        stage: str,
        *,
        every_seconds: float = PROGRESS_EVERY_SECONDS,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stage = stage
        self.every_seconds = every_seconds
        self._now = now
        self._started = now()
        self._last: float | None = None

    def __call__(self, done: int, total: int, detail: str = "") -> None:
        current = self._now()
        # Always the first line (so a stage announces its size as it starts) and
        # always the last (so a finished stage does not sit at 97% forever).
        if self._last is not None and done < total and current - self._last < self.every_seconds:
            return
        self._last = current
        elapsed = current - self._started
        eta = elapsed * (total - done) / done if 0 < done < total and elapsed > 0 else None
        print(progress_marker(self.stage, done, total, detail=detail, eta_seconds=eta), flush=True)


def registry_opponents(
    registry: PoolRegistry,
    mix: TableMix,
    *,
    device: str | torch.device = "cpu",
    count: int | None = None,
    members: Sequence[PoolMember] | None = None,
    on_skip: Callable[[Path, str], None] | None = None,
) -> list[Opponent]:
    """Seat fillers from a registry of models, best rated first.

    This is the torch-side glue for `pool_registry`, which is deliberately
    torch-free. `fill_slots` may hand back the same member twice when the pool
    is short of `count`; the model behind it is loaded once and the resulting
    `Opponent` reused, so a duplicate costs a list entry and not a second copy
    of the weights in memory.

    A checkpoint that fails to load is skipped with a reason, never fatal --
    the pool directory is user-owned and one bad file must not stop training.
    """
    slots = (
        list(members)
        if members is not None
        else registry.fill_slots(registry.max_models if count is None else count)
    )
    built: dict[str, Opponent] = {}
    opponents: list[Opponent] = []
    for member in slots:
        if member.label in built:
            opponents.append(built[member.label])
            continue
        path = Path(registry.directory) / member.ref
        try:
            model, _checkpoint = build_model_from_checkpoint(path, device=device)
        except Exception as exc:  # noqa: BLE001 - see docstring
            if on_skip is not None:
                on_skip(path, str(exc))
            continue
        opponent = policy_opponent(member.label, make_policy_fn(model, device=device), mix)
        built[member.label] = opponent
        opponents.append(opponent)
    return opponents


def hand_blocks(total: int, block: int) -> list[int]:
    """`total` hands split into as few blocks of at most `block` as possible, of sizes that
    differ by at most one (67,600 at 10,000: seven of 9,657-9,658), so no block is a small
    leftover that a few forked copies play while the rest wait. `block` <= 0 is one block."""
    if block <= 0 or total <= block:
        return [total]
    count = -(-total // block)
    base, extra = divmod(total, count)
    return [base + 1] * extra + [base] * (count - extra)


@dataclass(frozen=True)
class TrainConfig:
    hands_per_iteration: int = 256
    opponent_probability: float = 0.5
    # A table keeps its players for this many hands, and `concurrent_tables` of them
    # are played in turn: see `rollout.DEFAULT_TABLE_HANDS`.
    table_hands: int = DEFAULT_TABLE_HANDS
    concurrent_tables: int = DEFAULT_CONCURRENT_TABLES
    # Boards a hand closed before the river is averaged over for its training reward
    # (`rl/allin_reward.py`); 0 trains on the chips that moved.
    allin_runouts: int = DEFAULT_ALLIN_RUNOUTS
    # A curriculum, off: the share of the hands dealt a dangerous river board, of which only the
    # river decisions are trained on (`SelfPlayCollector(danger_boards=)`).
    danger_boards: float = 0.0
    danger_texture: str = "flush4"
    # The critic in hindsight: its equities on the hand's whole board (`SelfPlayCollector`).
    critic_runout: bool = False
    # Oracle guiding (feature version 5): the share of the opponents' true cards mixed into the
    # learner's beliefs, falling linearly to 0 over `belief_oracle_iterations` (0: held).
    belief_oracle: float = 0.0
    belief_oracle_iterations: int = 0
    belief_oracle_mode: str = "mix"  # `belief_inputs.ORACLE_MODES`
    # `near`: the combos the range is kept to, one value or one per street (preflop, flop, turn, river)
    belief_oracle_near: tuple[int, ...] = (NEAR_COMBOS,)
    # Forked copies of the process that play an iteration's hands (`SelfPlayCollector.collect`);
    # 1 plays them here, as before. CPU only: a CUDA context does not survive a fork.
    collect_workers: int = 1
    # The same for the sessions of a rated pass (`forking.run_in_copies`): the validation
    # here, and the passes of `benchmark.py` and `global_arena.py` the run ends with.
    session_workers: int = 1
    # An iteration's hands are collected in blocks of at most this many, and the opponent pool
    # is drawn again before every block but the run's first (`train_iteration(refresh=)`); 0 =
    # one block, the pool changing only between iterations (`--pool-refresh-every`).
    pool_refresh_hands: int = 0
    # How the pool models in the opponent seats are given a style (`rl/styles.py`).
    styles: StyleConfig = field(default_factory=StyleConfig)
    # There is deliberately no knob for seating the run's own past selves: a
    # snapshot is a copy of the network being trained, so it drifts with it and
    # anchors nothing, and every seat it took would be a seat not facing an
    # independently trained model from the pool.
    gamma: float = 1.0
    lam: float = 0.95
    # None derives big_blind / starting_stack, which puts a stack-sized swing at
    # a value target of ~1.0. See SelfPlayCollector's reward_scale.
    reward_scale: float | None = None


class SelfPlayTrainer:
    def __init__(
        self,
        mix: TableMix,
        train_config: TrainConfig | None = None,
        ppo_config: PPOConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        update_device: str | torch.device | None = None,
        rng: random.Random | None = None,
        model: PokerActorCritic,
        critic: CriticFns,
        extra_opponents: Sequence[Opponent] = (),
        registry: PoolRegistry | None = None,
        initial_rating: float = DEFAULT_RATING,
        k_schedule: Sequence[tuple[int, float]] = DEFAULT_K_SCHEDULE,
    ) -> None:
        counts = (
            (train_config.collect_workers, train_config.session_workers)
            if train_config is not None
            else (1, 1)
        )
        if min(counts) < 1:
            raise ValueError("collect_workers and session_workers must be at least 1")
        if max(counts) > 1 and str(device).startswith("cuda"):
            raise ValueError(
                "collecting hands in forked copies needs the cpu: a CUDA context does not survive a fork"
            )
        self._mix = mix
        self._k_schedule = tuple(k_schedule)
        self._registry = registry
        # Carried, not persisted: see LEARNER_LABEL. The model this run
        # publishes enters the global ranking at whatever rating the learner has
        # earned by then.
        #
        # **`initial_rating` is the parent's published rating when this run
        # inherits its weights**, not the 1500 baseline. A child of a model rated
        # 1620 does not start out as an unknown quantity: it starts as that model
        # plus some training, so the prior is informative and throwing it away
        # would make the run spend its first rated sessions re-discovering where
        # its own lineage sits. What keeps this from compounding an ancestor's
        # error down a lineage is that the prior is *weak*: at the schedule's
        # offset the inherited value carries about 6% of the weight of the final
        # rating after 600 rated sessions, the rest coming from the sessions
        # actually played. See `DEFAULT_K_SCHEDULE` for the arithmetic.
        self._learner_rating = float(initial_rating)
        # How many rated sessions the learner has played in *this* run, which is
        # what its K is read from (`DEFAULT_K_SCHEDULE`). It is not a member of
        # the registry -- see LEARNER_LABEL -- so nothing else counts them. It
        # starts at **zero even when the rating is inherited**, and the two
        # together are exactly what the schedule's hyperbolic gain expects: a
        # starting point worth something, and no claim to having earned it.
        # `rate_against_benchmark` continues this same count, so one run is rated
        # on one schedule from its first validation session to publication.
        self._learner_games = 0
        self._train = train_config if train_config is not None else TrainConfig()
        self._ppo = ppo_config if ppo_config is not None else PPOConfig()
        self._device = device
        # **The hands and the update can run on different devices.** `device` is where the
        # policy plays (the CPU: a decision at a time is no faster on a GPU), `update_device`
        # where the PPO update and the critic run, on big batches. The network that is
        # trained -- the master: optimizer, critic, checkpoints -- lives on `update_device`;
        # the one that plays is a copy on `device`, refreshed after every update
        # (`sync_play_model`). On a single device they are the same object.
        self._update_device = device if update_device is None else update_device
        self._rng = rng if rng is not None else random.Random()
        self._model = model.to(self._update_device)
        self._play_model = (
            copy.deepcopy(self._model).to(device)
            if str(self._update_device) != str(device)
            else self._model
        )
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self._ppo.learning_rate)
        self._iteration = 0
        self._blocks_collected = 0
        self._value_diagnostics: ValueDiagnostics | None = None

        self._pool = OpponentPool(list(extra_opponents))
        self._reward_scale = (
            self._train.reward_scale
            if self._train.reward_scale is not None
            else mix.big_blind / mix.starting_stack
        )
        # The closure reads the live model, so updated weights take effect with
        # no rebuilding between iterations.
        self._collector = SelfPlayCollector(
            mix,
            # PPO trains on the bins it drew: the learner sizes its raises by them, whatever the
            # process's raise sizing (which its opponents and every rated session follow).
            make_policy_fn(self._play_model, device=device, raise_sizing="bin"),
            rng=self._rng,
            opponent_pool=self._pool,
            opponent_probability=self._train.opponent_probability,
            reward_scale=self._reward_scale,
            table_hands=self._train.table_hands,
            concurrent_tables=self._train.concurrent_tables,
            allin_runouts=self._train.allin_runouts,
            styles=self._train.styles,
            critic=critic,
            critic_runout=self._train.critic_runout,
            child_setup=_prepare_collector_copy,
            danger_boards=self._train.danger_boards,
            danger_texture=self._train.danger_texture,
        )

    @property
    def model(self) -> PokerActorCritic:
        """The network being trained: what is loaded into, saved and published."""
        return self._model

    def refresh_opponents(self, opponents: Sequence[Opponent], registry: PoolRegistry | None) -> None:
        """Change who fills the seats the learner is not in -- from the next table on -- and
        the field the validation passes score against. The learner's own rating and session
        count are the trainer's, so they carry over untouched."""
        self._pool = OpponentPool(list(opponents))
        self._collector.set_pool(self._pool)
        self._registry = registry

    @property
    def play_model(self) -> PokerActorCritic:
        """The network that plays, on the playing device: `model` itself on one device, a
        refreshed copy of it on two. Whatever plays hands (a rated pass, the benchmark) must
        take this one, since `make_policy_fn` moves the network it is given."""
        return self._play_model

    def sync_play_model(self) -> None:
        """Copy the trained weights into the network that plays; a no-op on one device. Called
        after every update, and by whoever loads weights into `model` from outside."""
        if self._play_model is not self._model:
            self._play_model.load_state_dict(self._model.state_dict())

    @property
    def style_hands(self) -> int:
        """Learner-seat hands behind `style_rates`."""
        return self._collector.style_hands

    @property
    def style_by_group(self) -> dict[str, tuple[int, dict[str, tuple[int, int]]]]:
        """The learner's style per group of table sizes: `{group: (hands, rates)}`."""
        return self._collector.style_by_group

    @property
    def style_rates(self) -> dict[str, tuple[int, int]]:
        """How this model plays: `(events, opportunities)` per statistic, over its
        recent training hands (`rollout.STYLE_WINDOW`)."""
        return self._collector.style_rates

    @property
    def value_diagnostics(self) -> ValueDiagnostics | None:
        """The critic's target spread by table size and stack, last iteration."""
        return self._value_diagnostics

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def learner_rating(self) -> float:
        return self._learner_rating

    @property
    def learner_games(self) -> int:
        """Rated sessions the learner has played in this run; sets its K."""
        return self._learner_games

    @property
    def registry(self) -> PoolRegistry | None:
        return self._registry

    def evaluate_against_pool(
        self,
        sessions: int = DEFAULT_EVAL_SESSIONS,
        *,
        seed: int | None = None,
        hands: int = DEFAULT_SESSION_HANDS,
        device: str | torch.device | None = None,
        workers: int | None = None,
    ) -> float:
        """Play the ranked pool, return bb/100, and update everyone's rating.

        `sessions` rated sessions of `hands` hands each, with a fresh draw of
        opponents from the pool and the learner in a fresh seat before every one.
        The default is 10 sessions of 1,000 hands, and both halves of that matter:
        CLAUDE.md measures the bb/100 of a *single* session as having a ~350-570
        bb/100 spread across seeds, so one session could never rank anything,
        while a session shorter than 1,000 hands would be on a different Elo
        scale than every other rated result in the project (see `table_mix.DEFAULT_SESSION_HANDS`).
        The rating accumulates across every validation pass of the run and then
        into `rate_against_benchmark`, on one continuous session count.

        Seats are swapped through `SeatProxy` so the same `Table` lives across the
        whole pass and the button keeps rotating -- rebuilding it per session
        would reset the button to the same seat every time and hand whoever sits
        there a systematic positional edge.

        **What this number is not.** The rating these sessions build is measured
        against a field of *live* models whose own ratings carry error, and it
        rates a moving target: the weights change between one pass and the next,
        so a session played at iteration 100 scored a network that no longer
        exists. That is why the validation is deliberately the *smaller* half of
        a run's rated sessions and why the published rating is earned against the
        pinned anchors.

        **The learner is rated through `DEFAULT_K_SCHEDULE`, on its own session
        count, not at the flat K.** It is not a registry member, so it has no
        `games` the schedule could read. At a flat K the rating could not travel:
        a session moves it by at most `K * 0.5`, so the first evaluation's
        sessions are worth only a few tens of points against a pool whose mean
        sits well away from the starting rating. The schedule's first tiers are
        what let a run's first passes move the rating at all, and they expire on
        their own as the learner's session count grows.

        The returned bb/100 is measured from stack deltas, for the same reason
        `evaluate` does: hands the learner wins without acting produce no
        trajectory and are systematically winning ones.
        """
        if self._registry is None:
            raise ValueError("evaluate_against_pool needs a registry; none was configured")

        device = self._device if device is None else device
        workers = self._train.session_workers if workers is None else workers
        mix = self._mix
        needed = mix.max_players - 1
        opponents = registry_opponents(
            self._registry,
            mix,
            device=device,
            count=max(self._registry.max_models, needed),
        )
        if len(opponents) < needed:
            raise ValueError(
                f"the pool can seat only {len(opponents)} opponents, "
                f"a {mix.max_players}-handed table needs {needed}"
            )

        streams = random.Random(seed)
        # The deals and the bots' choices of each session come from that session's own seed
        # (below), not from one stream shared by all of them, so a session plays the same
        # hands wherever it runs and the pass can be spread over forked copies.
        seat_rng = random.Random(streams.random())
        size_rng = random.Random(streams.random())

        # Everything the pass decides is drawn here, before anyone plays: the size of each
        # session (held for all of it: a session compares the same participants over the same
        # hands), the learner's seat, the opponents (sample() draws positions, so a member
        # that fill_slots duplicated can legitimately occupy two seats -- that is what
        # weighting a short pool by duplication means) and the seed.
        plan: list[tuple[int, int, list[int], int]] = []
        for _ in range(sessions):
            num_players = mix.draw_size(size_rng)
            learner_seat = seat_rng.randrange(num_players)
            drawn = seat_rng.sample(range(len(opponents)), num_players - 1)
            plan.append((num_players, learner_seat, drawn, streams.getrandbits(62)))

        learners = [
            RLAgentPlayer(
                f"s{seat}",
                LEARNER_LABEL,
                policy_fn=make_policy_fn(self._play_model, device=device),
                big_blind=mix.big_blind,
                starting_stack=mix.starting_stack,
            )
            for seat in range(mix.max_players)
        ]

        def play(index: int) -> tuple[list[int], dict[int, str]]:
            num_players, learner_seat, drawn, session_seed = plan[index]
            with torch_seeded(session_seed):
                session_rng = random.Random(session_seed)
                bot_rng = random.Random(session_rng.random())
                # A table of its own: its button starts where every table's does, which
                # cannot favour anyone, the learner's seat and the opponents being random.
                bank = TableBank(mix, session_rng)
                proxies = bank.seats(num_players)
                occupants: dict[int, str] = {}
                draw = iter(drawn)
                for seat, proxy in enumerate(proxies):
                    if seat == learner_seat:
                        proxy.inner = learners[seat]
                        proxy.name = LEARNER_LABEL
                        occupants[seat] = LEARNER_LABEL
                    else:
                        opponent = opponents[next(draw)]
                        proxy.inner = opponent.factory(proxy.player_id, opponent.label, bot_rng)
                        proxy.name = opponent.label
                        occupants[seat] = opponent.label
                return bank.play_session(num_players, hands), occupants

        played = run_in_copies(play, sessions, workers)

        won = 0
        for (_size, learner_seat, _drawn, _seed), (block_delta, occupants) in zip(plan, played):
            won += block_delta[learner_seat]

            # A member seated twice contributes both seats to one result, so
            # it is rated on how its strategy did, not on which chair it sat in.
            results: dict[str, float] = {}
            for seat, label in occupants.items():
                results[label] = results.get(label, 0.0) + block_delta[seat]
            ratings = {
                label: self._learner_rating
                if label == LEARNER_LABEL
                else self._registry.members[label].rating
                if label in self._registry.members
                else DEFAULT_RATING
                for label in results
            }
            # The learner is not a registry member, so the schedule cannot read
            # its games; it counts them itself and hands over the K. Read before
            # the increment, exactly as `record_session_with_ratings` does for a
            # member: a session is rated at the experience its player had when
            # it sat down.
            k_factors = {
                label: k_for_games(member.games, self._k_schedule)
                for label, member in self._registry.members.items()
                if label in results
            }
            k_factors[LEARNER_LABEL] = k_for_games(self._learner_games, self._k_schedule)
            deltas = self._registry.record_session_with_ratings(
                results, ratings, k_factors=k_factors
            )
            self._learner_rating += deltas.get(LEARNER_LABEL, 0.0)
            self._learner_games += 1

        release_free_memory()
        return won / mix.big_blind / (sessions * hands) * 100

    def adopt_rating(self, rating: float) -> None:
        """Take `rating` as the learner's: the next rated session starts from it.

        The session count is left alone. A snapshot's rating comes from a pass against the
        pinned anchors, a better reading of where the run stands than the validation's, and
        the next rating should start from it; but it describes an earlier network, so the
        count that sets the K stays the learner's own (its validation sessions) and the
        rating can still travel as the weights improve."""
        self._learner_rating = float(rating)

    def archive(
        self, path: str | Path, *, iteration: int, metadata: dict | None = None
    ) -> None:
        """Save the current weights, with the learner rating beside them.

        Calling this again with the *same* `path` overwrites in place, which is
        how `main()` adds the run's outcomes to the model it already wrote.
        Nothing is added to any
        registry: the model is published to the shared store once, at the end of
        the run (`publish_model`), so a label never changes weights after it
        exists. The sidecar carries the rating so that even a run that dies
        before publishing can have its model salvaged at the rating it earned.

        `metadata` rides inside the checkpoint (`save_checkpoint` has always had
        the slot and nothing ever used it). It is what the run was *configured
        with* -- see `run_metadata` -- and it exists for two jobs that cannot be
        done without it: attributing an outcome to the settings that produced
        it, and letting the next generation inherit those settings from a parent
        instead of guessing. No new file, no NFS concern, and it travels with
        the published model automatically because the archive *is* what gets
        published.
        """
        save_checkpoint(path, self._model, iteration=iteration, metadata=metadata)
        write_sidecar(
            path,
            rating=self._learner_rating,
            style=self.style_rates,
            style_hands=self.style_hands,
        )

    def train_iteration(self, refresh: Callable[[], None] | None = None) -> dict[str, float]:
        """One iteration: collect `hands_per_iteration` hands, then one PPO update.

        With `refresh` and `pool_refresh_hands` > 0 the hands are collected in blocks of at
        most that many (`hand_blocks`), and `refresh` -- which draws the opponent pool again
        and hands it to `refresh_opponents` -- is called before every block but the run's
        first, so the opponents change every `pool_refresh_hands` hands while only one pool's
        models are held at a time. The critic and the advantages are per hand, so collecting
        in blocks changes nothing else."""
        self._iteration += 1
        self._collector.oracle_share = belief_oracle_at(self._train, self._iteration)
        self._collector.oracle_mode = self._train.belief_oracle_mode
        self._collector.oracle_near = self._train.belief_oracle_near
        blocks = hand_blocks(
            self._train.hands_per_iteration,
            self._train.pool_refresh_hands if refresh is not None else 0,
        )
        trajectories: list[HandTrajectory] = []
        for block in blocks:
            if refresh is not None and self._blocks_collected > 0:
                refresh()
            trajectories.extend(self._collector.collect(
                block,
                gamma=self._train.gamma,
                lam=self._train.lam,
                workers=self._train.collect_workers,
            ))
            self._blocks_collected += 1
        # Before the update: these are the values the policy collected with.
        self._value_diagnostics = value_diagnostics(trajectories)
        batch = build_batch(trajectories, device=self._update_device)
        ppo = replace(
            self._ppo, entropy_coefficient=entropy_coefficient_at(self._ppo, self._iteration)
        )
        learning_rate = learning_rate_at(self._ppo, self._iteration)
        for group in self._optimizer.param_groups:
            group["lr"] = learning_rate
        stats = ppo_update(self._model, self._optimizer, batch, ppo)
        self.sync_play_model()
        stats["iteration"] = float(self._iteration)
        stats["decisions"] = float(len(batch))
        stats["reward_bb"] = sum(t.reward for t in trajectories) / max(len(trajectories), 1)
        # The batch and the trajectories are dropped when this returns; hand back their pages
        # now, or the process grows by a few tens of MB with every iteration.
        del batch, trajectories
        release_free_memory()
        return stats

    def train(
        self, iterations: int, *, checkpoint_path: str | Path | None = None
    ) -> list[dict[str, float]]:
        history = []
        for _ in range(iterations):
            stats = self.train_iteration()
            history.append(stats)
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    self._model,
                    self._optimizer,
                    iteration=self._iteration,
                    metadata={"table_weights": list(self._mix.weights)},
                )
        return history


# Bumped whenever the *meaning* of a field changes, so an analysis can refuse a
# mixture of schemas rather than average across them.
RUN_METADATA_VERSION = 1

# The axes `poker-loop` draws per worker, in the order a reader wants them: the
# arm first (it says whether the rest can be read as an independent draw), then
# the settings. This is the list the worker *reports*; the axes themselves
# live in `loop.HP_AXES`, and a test requires every one of them to appear
# here -- adding an axis to the sweep without making it visible would produce
# runs whose configuration cannot be recovered from their own log.
REPORTED_AXES = (
    "hp_arm",
    "lr",
    "hands",
    "ppo_epochs",
    "clip_epsilon",
    "minibatch_size",
    "gae_lambda",
    "value_coef",
    "policy_max_grad_norm",
    "opponent_probability",
    # How strong a field this run drew. Reported like the rest, and worth
    # reading next to the `pool rating: media ...` line printed just below,
    # which is the strength these two actually produced.
    "pool_top_share",
    "pool_top_n",
    # The annealing curves (the learning rate starts at `lr`) and how the styled
    # opponents are drawn: swept like the rest.
    "lr_anneal_final",
    "lr_anneal_iterations",
    "entropy_anneal_start",
    "entropy_anneal_final",
    "entropy_anneal_iterations",
    "style_share",
    "style_spread",
    "style_temperature_spread",
    "style_jitter",
    # Oracle guiding (feature version 5): how much of the true cards and over how many iterations.
    "belief_oracle",
    "belief_oracle_iterations",
    # The trunks' width and depth: swept when the weights start from scratch (`SHAPE_AXES`).
    "hidden",
    "num_layers",
)

# The axes of the sweep that are the network's shape: the trunks' width and depth (the heads stay
# the fleet's). Swept only when every worker trains from scratch (`inherit_weights` off), since
# weights do not move between shapes; and a step on them is a step only between two trunks of the
# same kind (`trunk_residual`): three residual blocks are another network than three plain layers.
SHAPE_AXES = ("hidden", "num_layers")


def trunk_residual(metadata: dict | None) -> int:
    """Whether a run's trunks were residual (1) or plain (0), from its metadata: the top level
    (`network_shape`), else the `settings` it resolved to, else 0 (a model published before the
    setting existed is plain)."""
    if not isinstance(metadata, dict):
        return 0
    settings = metadata.get("settings")
    for source in (metadata, settings if isinstance(settings, dict) else {}):
        value = source.get("residual")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def parent_step_axes(metadata: dict | None, residual: int) -> dict[str, float]:
    """The axes a parent's settings are a step *from* for a run whose trunks are `residual`: its
    recorded axes, without the shape when its trunks were of the other kind (the child's shape
    then came from the fleet's `[network]`, not from a step on the parent's)."""
    axes = recorded_axes(metadata)
    if trunk_residual(metadata) != residual:
        for axis in SHAPE_AXES:
            axes.pop(axis, None)
    return axes

# Where the annealing curves start when neither a flag nor `config.toml` says,
# shared by `poker-train` and `poker-loop`.
DEFAULT_ENTROPY_ANNEAL_START = 0.1
DEFAULT_ENTROPY_ANNEAL_FINAL = 0.0001
DEFAULT_LR_ANNEAL_FINAL = 1e-5


def recorded_axes(metadata: dict | None) -> dict[str, float]:
    """The numeric value of every reported axis a run's metadata records.

    An axis is read at the top level of the metadata, and failing that from the
    `settings` the run resolved to (`config.resolved_settings`): an axis that joined
    the sweep after a model was published is not at the top level of its metadata,
    but the value it trained with is in its settings, so its children still inherit
    it and its step still counts as evidence for the sweep optimizer.
    """
    if not isinstance(metadata, dict):
        return {}
    settings = metadata.get("settings")
    sources = [metadata, settings if isinstance(settings, dict) else {}]
    found: dict[str, float] = {}
    for axis in REPORTED_AXES:
        for source in sources:
            value = source.get(axis)
            if isinstance(value, int | float) and not isinstance(value, bool):
                found[axis] = value
                break
    return found


def add_network_arguments(parser: argparse.ArgumentParser) -> None:
    """The four numbers that make a network's shape, for every CLI that builds one.

    They are the fleet's: `config.toml`'s `[network]` section sets them and
    `poker-loop` forwards them to every worker. A model is rebuilt from the shape its
    checkpoint recorded, so changing them affects only the networks trained from now
    on -- and a worker whose parent has a different shape starts from scratch.
    """
    parser.add_argument(
        "--hidden", type=int, default=DEFAULT_HIDDEN,
        help="width of the layers of each trunk (the policy's and the critic's)",
    )
    parser.add_argument(
        "--num-layers", type=int, default=DEFAULT_NUM_LAYERS,
        help="number of layers in each trunk (the policy's and the critic's)",
    )
    parser.add_argument(
        "--head-hidden", type=int, default=DEFAULT_HEAD_HIDDEN,
        help="width of the hidden layers of each head (policy and value)",
    )
    parser.add_argument(
        "--head-layers", type=int, default=DEFAULT_HEAD_LAYERS,
        help="hidden layers in each head before its output layer; 0 is a head that is "
        "the output layer alone",
    )
    parser.add_argument(
        "--residual", type=int, choices=(0, 1), default=0,
        help="1: each trunk is a Linear, num_layers residual blocks and a LayerNorm (SimBa), "
        "policy and critic alike; 0: num_layers plain layers. config.toml's [network] sets it",
    )
    parser.add_argument(
        "--dual-clip", type=float, default=0.0,
        help="dual-clip PPO: with a negative advantage the surrogate is bounded below at this "
        "times the advantage (> 1; 0 = off). A study setting",
    )
    parser.add_argument(
        "--shrink-perturb", type=float, default=0.0,
        help="soft shrink and perturb: after every step each Linear moves this share of the way "
        "to a fresh initialisation (0 = off). A study setting",
    )
    parser.add_argument(
        "--inherit-shrink", type=float, default=0.0,
        help="shrink and perturb once, when resuming: the weights become this times themselves "
        "plus the rest a fresh initialisation (0 = off). A study setting",
    )
    parser.add_argument(
        "--critic-bins", type=int, default=DEFAULT_CRITIC_BINS,
        help="0: the critic is one value trained on the squared error; N >= 2: a classifier "
        "over N bins (HL-Gauss, uniform in symlog of the value), trained on the cross-entropy. "
        "Only the critic's output layer depends on it: a parent "
        "with another critic passes on everything else",
    )
    parser.add_argument(
        "--equity-model", type=str, default="",
        help="checkpoint of an equity network (studies/equity_net), required: the policy reads "
        "its per-player encoder in place of the card planes and the critic, a network of its "
        "own, reads the equity of every player in place of them",
    )
    parser.add_argument(
        "--feature-version", type=int, choices=BUILT_VERSIONS, default=FEATURE_VERSION,
        help="the encoding new networks read (rl/features.py): 3, or 5, which gives the policy a "
        "belief about every opponent's cards in place of the opponent statistics and needs "
        "--belief-model. A parent of another version is not one: the worker starts from scratch",
    )
    parser.add_argument(
        "--belief-model", type=str, default="",
        help="file of a belief network (studies/belief, rl/belief.py), copied into every network "
        "of feature version 5 built here; trained on the same --equity-model",
    )


def add_oracle_arguments(parser: argparse.ArgumentParser) -> None:
    """Oracle guiding (feature version 5), for `poker-train` and `poker-loop`, which forwards it."""
    parser.add_argument(
        "--belief-oracle", type=float, default=TrainConfig.belief_oracle,
        help="feature version 5, training only: the share of the opponents' true cards mixed into "
        "the learner's beliefs ((1 - s) * range + s * true hand), so the policy learns early what "
        "the vectors are for; 0 (off) gives it only what it may know",
    )
    parser.add_argument(
        "--belief-oracle-iterations", type=int, default=TrainConfig.belief_oracle_iterations,
        help="iterations over which --belief-oracle falls linearly to 0; 0 holds it",
    )
    parser.add_argument(
        "--belief-oracle-mode", choices=ORACLE_MODES, default=TrainConfig.belief_oracle_mode,
        help="how the true cards are given: mix (every vector (1 - s) * range + s * true hand), swap "
        "(with probability s an opponent is read as its true hand for the whole hand), near (with "
        "probability s its range is kept to the combos nearest its true hand), tilt (every range reweighed towards "
        "its true hand until its width is (1 - s) of the range's)",
    )
    parser.add_argument(
        "--belief-oracle-near", type=int, nargs="+", default=list(TrainConfig.belief_oracle_near),
        help="with --belief-oracle-mode near: how many combos, the nearest the true hand, the range is kept "
        "to; one value, or four (preflop, flop, turn, river)",
    )


def belief_oracle_at(config: TrainConfig, iteration: int) -> float:
    """The share of the true cards in the learner's beliefs at `iteration` (from 1): the start,
    falling linearly to 0 at iteration `belief_oracle_iterations + 1`, or held with 0 iterations."""
    if config.belief_oracle <= 0 or config.belief_oracle_iterations <= 0:
        return max(config.belief_oracle, 0.0)
    left = 1.0 - (iteration - 1) / config.belief_oracle_iterations
    return config.belief_oracle * max(left, 0.0)


def network_belief(args: argparse.Namespace) -> dict | None:
    """The belief file a new network is built with: None below version 5."""
    if args.feature_version != 5:
        return None
    from pokerlab.rl.belief import load_belief_file

    return load_belief_file(args.belief_model)


def build_network(args: argparse.Namespace, mix: TableMix) -> PokerActorCritic:
    """A new network as the flags ask: its shape, its equity encoder and, at version 5, its
    belief network, weights loaded and frozen."""
    from pokerlab.rl.belief import belief_spec

    equity_saved = load_equity_checkpoint(args.equity_model)
    saved_belief = network_belief(args)
    model = PokerActorCritic(
        **network_shape(args),
        equity=encoder_config(equity_saved),
        critic=critic_support(mix, args.critic_bins),
        feature_version=args.feature_version,
        belief=None if saved_belief is None else belief_spec(saved_belief),
    )
    load_encoder_weights(model.equity_encoder, equity_saved)
    if saved_belief is not None:
        model.belief_net.load_state_dict(saved_belief["state"])
    return model


# The scalar critic, as every model before the classifier was trained with.
DEFAULT_CRITIC_BINS = 0
# How far past the largest possible result the support reaches, in deepest stacks.
CRITIC_MARGIN = 0.05


def critic_support(mix: TableMix, bins: int) -> dict[str, float] | None:
    """The classifier critic for `bins` bins on `mix` (None for 0: the scalar critic).

    The value is the training reward, big blinds times `big_blind / starting_stack` (the
    trainer's default reward scale), so one big blind is `unit` and the deepest stack 1: a seat
    can lose at most its own stack and win at most every other seat's, which on the largest
    table is `max_players - 1` deepest stacks."""
    if bins == 0:
        return None
    unit = mix.big_blind / mix.starting_stack
    return {
        "bins": bins,
        "low": -(1 + CRITIC_MARGIN),
        "high": mix.max_players - 1 + CRITIC_MARGIN,
        "unit": unit,
    }


def network_shape(args: argparse.Namespace) -> dict[str, int]:
    """The shape the flags (or `config.toml`) ask for."""
    return {
        "hidden": args.hidden,
        "num_layers": args.num_layers,
        "head_hidden": args.head_hidden,
        "head_layers": args.head_layers,
        "residual": getattr(args, "residual", 0),
    }


def parent_shape_mismatch(
    path: str | Path,
    shape: dict[str, int],
    equity: dict[str, int],
    feature_version: int = FEATURE_VERSION,
    belief: dict | None = None,
) -> dict | None:
    """The shape of the checkpoint at `path` if it is not `shape` (with `equity`, the shape of
    the equity encoder it is built with, and `feature_version`, the encoding it reads), else None.

    Raises `IncompatibleCheckpointError` for a checkpoint that is not one this build serves
    at all: that is a broken parent, not a different one, and resuming from it was never going
    to work. One of another feature version is served but different: its input is not the
    same, so the weights cannot be exchanged.
    """
    parent = torch.load(path, map_location="cpu", weights_only=True)
    check_compatible(parent, str(path))
    found = checkpoint_shape(parent)
    shape = {"residual": 0, **shape}  # a shape given without it is a plain network
    if parent["feature_version"] != feature_version:
        return {**found, "feature_version": parent["feature_version"]}
    if found != shape:
        return found
    # The same shape, but built with another equity encoder: the weights cannot be exchanged.
    found_equity = parent["equity"]
    if found_equity != equity:
        return {**found, "equity": found_equity}
    # Version 5 built on another belief network: its policy read other vectors.
    return None if parent.get("belief") == belief else {**found, "belief": parent.get("belief")}


_NETWORK_OF: dict[str, tuple | None] = {}
_SCRATCH_RUN_OF: dict[str, bool] = {}


def parent_run_metadata(path: str | Path) -> dict | None:
    """The metadata a published checkpoint carries, or None when it cannot be read."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 - torch raises whatever the mount felt like
        return None
    metadata = checkpoint.get("metadata") if isinstance(checkpoint, dict) else None
    return metadata if isinstance(metadata, dict) else None


def run_resumed(metadata: dict) -> bool:
    """Whether the run that published a model resumed from a parent's weights. Models of
    before `resumed` was recorded say it by their `parent_label`, which was given only to a
    run that resumed."""
    if "resumed" in metadata:
        return bool(metadata["resumed"])
    return bool(metadata.get("parent_label"))


def scratch_run_filter() -> Callable[[str | Path], bool]:
    """A test for "this checkpoint is the final model of a run trained from scratch": not a
    snapshot (whose rating is that of a run cut short) and not a run that resumed weights.

    What a run with `inherit_weights` off takes its settings from: its gain is then the step's
    alone, measured against a parent that also started from nothing. Remembered for the life of
    the process like `same_network_filter`; an unreadable file is not a parent."""

    def accepts(path: str | Path) -> bool:
        key = str(path)
        if key not in _SCRATCH_RUN_OF:
            metadata = parent_run_metadata(path)
            _SCRATCH_RUN_OF[key] = (
                metadata is not None
                and metadata.get("snapshot_iteration") is None
                and not run_resumed(metadata)
            )
        return _SCRATCH_RUN_OF[key]

    return accepts


def same_network_filter(
    shape: dict[str, int] | None,
    equity: dict[str, int],
    feature_version: int = FEATURE_VERSION,
    belief_fingerprint: str | None = None,
) -> Callable[[str | Path], bool]:
    """A test for "this checkpoint can be resumed into a network of `shape` and `equity`":
    the same trunk and head sizes, the same equity encoder, the same feature version and, at
    version 5, the same belief network (`belief_fingerprint`, None below it).

    `shape` None accepts any trunk and head: what a parent is when only its settings are taken
    (`inherit_weights` off), where the shape is an axis of the sweep and the inputs it reads
    (encoder, version, belief) are what still has to match.

    A published checkpoint never changes, so what is read from one is remembered for the
    life of the process (the supervisor asks about every model of the store each
    generation, and a read is ~7 ms). A file that cannot be read or is not this build's
    is simply not a parent."""
    inputs = (tuple(sorted(equity.items())), feature_version, belief_fingerprint)
    if shape is not None:
        shape = {"residual": 0, **shape}  # a shape given without it is a plain network
        wanted_shape = tuple(shape[key] for key in sorted(shape))

    def accepts(path: str | Path) -> bool:
        key = str(path)
        if key not in _NETWORK_OF:
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                check_compatible(checkpoint, key)
                found = checkpoint_shape(checkpoint)
                _NETWORK_OF[key] = (
                    tuple(found[name] for name in sorted(found)),
                    (
                        tuple(sorted(checkpoint["equity"].items())),
                        checkpoint["feature_version"],
                        (checkpoint.get("belief") or {}).get("fingerprint"),
                    ),
                )
            except Exception:  # noqa: BLE001 - torch raises whatever the mount felt like
                _NETWORK_OF[key] = None
        network = _NETWORK_OF[key]
        if network is None or network[1] != inputs:
            return False
        return shape is None or network[0] == wanted_shape

    return accepts


def check_network_arguments(args: argparse.Namespace) -> None:
    """Refuse a shape that cannot be built, naming the flag, before anything starts."""
    for name, minimum in (("hidden", 1), ("num_layers", 1), ("head_hidden", 1), ("head_layers", 0)):
        if getattr(args, name) < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {getattr(args, name)}")
    if args.critic_bins < 0 or args.critic_bins == 1:
        raise ValueError(f"critic_bins must be 0 (a scalar critic) or at least 2, got {args.critic_bins}")
    if not args.equity_model:
        raise ValueError("--equity-model is required: set equity_model in config.toml or pass the flag")
    if not Path(args.equity_model).is_file():
        raise ValueError(f"--equity-model {args.equity_model}: no such file")
    if args.feature_version == 5:
        if not args.belief_model or not Path(args.belief_model).is_file():
            raise ValueError(f"feature version 5 needs --belief-model, a file: got {args.belief_model!r}")
        from pokerlab.rl.belief import file_fingerprint, load_belief_file

        trained_on = load_belief_file(args.belief_model).get("equity_model", "")
        if not Path(trained_on).is_file() or file_fingerprint(trained_on) != file_fingerprint(args.equity_model):
            raise ValueError(
                f"--belief-model {args.belief_model} was trained on the equity network {trained_on!r}, "
                f"not on --equity-model {args.equity_model}: it scores the combos in another space"
            )
    if not 0.0 <= args.belief_oracle <= 1.0 or args.belief_oracle_iterations < 0:
        raise ValueError("--belief-oracle is a share in [0, 1] and --belief-oracle-iterations at least 0")
    if len(args.belief_oracle_near) not in (1, 4) or min(args.belief_oracle_near) < 1:
        raise ValueError("--belief-oracle-near is one count, or four (preflop, flop, turn, river), each at least 1")
    style_config_from_args(args)  # raises, naming the flag, on a style setting that cannot be used


def run_metadata(args: argparse.Namespace) -> dict:
    """What this run was configured with, to ride inside the published model.

    `save_checkpoint` has always had a `metadata` slot and nothing ever filled
    it. Filling it is what makes two things possible that are otherwise not:
    **attributing** an outcome to the settings that produced it, and letting the
    next generation **inherit** those settings from a parent instead of guessing
    them. It costs no new file and no shared-directory write, because the
    archive this rides in *is* what `publish_model` copies into the store.

    Only what the run was *set to* goes here. The outcomes are added later, once
    they exist (see `outcome_metadata`): the benchmark rating and bb/100 are
    not known until after the last archive is written.

    `hp_arm` is recorded, never acted on: which arm a worker was in is a
    `poker-loop` decision, and without it an analysis cannot separate the runs
    whose settings were drawn independently -- the ones a response curve can be
    read from -- from the ones that inherited them, whose settings correlate
    with their parent's quality by construction.
    """
    return {
        "schema": RUN_METADATA_VERSION,
        "hp_arm": args.hp_arm,
        "machine": args.machine,
        "seed": args.seed,
        "resumed": bool(args.resume),
        "parent_label": args.parent_label,
        **network_shape(args),
        "critic_bins": args.critic_bins,
        "iterations": args.iterations,
        "hands": args.hands,
        "table_weights": list(args.table_weights),
        "stack_min_bb": args.stack_min_bb,
        "stack_max_bb": args.stack_max_bb,
        "sb": args.sb,
        "bb": args.bb,
        "lr": args.lr,
        "ppo_epochs": args.ppo_epochs,
        "clip_epsilon": args.clip_epsilon,
        "minibatch_size": args.minibatch_size,
        "gae_lambda": args.gae_lambda,
        "value_coef": args.value_coef,
        "policy_max_grad_norm": args.policy_max_grad_norm,
        "opponent_probability": args.opponent_probability,
        "pool_models": args.pool_models,
        "table_hands": args.table_hands,
        "concurrent_tables": args.concurrent_tables,
        "pool_top_share": args.pool_top_share,
        "pool_top_n": args.pool_top_n,
        "lr_anneal_final": args.lr_anneal_final,
        "lr_anneal_iterations": args.lr_anneal_iterations,
        "entropy_anneal_start": args.entropy_anneal_start,
        "entropy_anneal_final": args.entropy_anneal_final,
        "entropy_anneal_iterations": args.entropy_anneal_iterations,
        "style_share": args.style_share,
        "style_spread": args.style_spread,
        "style_temperature_spread": args.style_temperature_spread,
        "style_jitter": args.style_jitter,
        "belief_oracle": args.belief_oracle,
        "belief_oracle_iterations": args.belief_oracle_iterations,
        # Everything else the run resolved to (evaluation, population pass,
        # fill-in...): with a config file, a run's settings are no longer
        # recoverable from its command line.
        "settings": resolved_settings(vars(args)),
    }


def record_sweep_observation(
    args: argparse.Namespace,
    *,
    label: str,
    parent_rating: float,
    parent_settings: dict[str, float],
    rating: float,
    cpu_seconds: float,
) -> None:
    """Leave the evidence the sweep optimizer learns from, if this run has a parent.

    Only a run with a named parent whose settings are on record has a step to report: one
    that resumed from it (`weights` "inherited"), or one that took only its settings and
    trained from scratch (`--parent-checkpoint`, `weights` "scratch": `poker-loop` with
    `inherit_weights` off). Any other leaves nothing, and a failure to write is reported and
    swallowed -- a finished, published model must not become a failed run over a side file.
    """
    if not (args.parent_label and parent_settings and (args.resume or args.parent_checkpoint)):
        return
    settings = recorded_axes(run_metadata(args))
    # A shape the parent gave no step on (trunks of the other kind, `parent_step_axes`) is left
    # out on both sides, which the optimizer reads as a step of 0, not as a child to drop.
    for axis in SHAPE_AXES:
        if axis not in parent_settings:
            settings.pop(axis, None)
    try:
        write_observation(
            args.global_dir,
            SweepObservation(
                label=label,
                parent=args.parent_label,
                parent_rating=parent_rating,
                rating=rating,
                cpu_seconds=cpu_seconds,
                settings=settings,
                parent_settings=parent_settings,
                machine=args.machine,
                weights=WEIGHTS_INHERITED if args.resume else WEIGHTS_SCRATCH,
            ),
        )
    except OSError as error:
        print(f"sweep: osservazione non scritta ({error})", flush=True)
        return
    print(
        f"sweep: guadagno {rating - parent_rating:+.0f} Elo sul genitore "
        f"{args.parent_label} ({parent_rating:.0f} -> {rating:.0f}), "
        f"{cpu_seconds / 60:.0f} min di CPU",
        flush=True,
    )


# ---- the Elo fill-in phase ---------------------------------------------------
#
# A worker that reaches the end of its run while the rest of its generation is
# still training would otherwise exit and leave its core idle until the slowest
# worker finished. With `--hands` drawn per worker (`loop.hyperparameter_plan`)
# run lengths are *deliberately* ragged, so several workers a generation finish
# well early.
#
# **Why spend it on Elo and not on more training.** Two reasons. Training more
# would publish more models, and the store's problem is not that it holds too
# few but that few of them have a rating worth anything: a pass seats ~50
# models, so a given one comes up rarely and can sit for many generations on
# the number its own training run published. And a
# longer run is not comparable with the others in its generation, which is the
# whole point of the sweep -- the fast workers are fast because they drew fewer
# hands, and giving those runs extra iterations would erase the very axis being
# measured. Rating passes cost nothing to the experiment: they touch no
# published model's weights, only what is known about them.
#
# So the fast workers become the fleet's rating engine, which is where the work
# belongs: they are idle, and the ratings are what everything else reads.

# The safety cap is expressed in **minutes only** -- a
# maximum number of passes would be a cap on work, and what actually has to be
# bounded is how long a worker can hold its core while its supervisor waits.
# **It counts only once nobody is left to wait for**: while some worker of the
# generation is still training, its supervisor keeps touching the hold file
# (`phases.fill_hold_path`) and every sight of it moving restarts the cap. Before
# that, the cap ran from the moment a worker began filling, and the fast workers of
# a generation whose runs stop anywhere between 800 and 3,000 iterations hit it and
# idled while the slow ones trained on. So the cap is now only for a worker that
# never hears from its supervisor again (killed mid-generation, a state directory
# that moved): it stops 150 minutes after the last sign of life.
DEFAULT_FILL_DEADLINE_MINUTES = 150
# **Ten sessions a pass, against the usual ~55 models drawn.** The end-of-run
# pass is `DEFAULT_GLOBAL_SESSIONS` (100) sessions; a fill-in pass is a unit
# of *waiting*, so it has to be short enough that the worker notices the stop flag
# soon after it goes up and short enough to re-draw often. Ten sessions are
# 10,000 hands and ~3 minutes, and the worker re-reads the ranking between
# passes, so a long wait is many independent draws rather than one stale one. The
# cost it does not avoid is loading the drawn models: ~203 MB and a few seconds
# every pass, which is why the pass is not made shorter still.
DEFAULT_FILL_SESSIONS = 10


def run_elo_fill_in(args, mix) -> tuple[int, int]:
    """Play rating passes until the rest of the generation catches up.

    Returns `(passes, sessions)`. Stops on the first of: the supervisor's stop
    flag (checked between passes, so a pass in progress always finishes), the
    deadline, or a pass that plays nothing at all -- a store too small to seat a table would otherwise
    spin. **The deadline is held while the generation is still working**: whenever
    the supervisor's hold file has moved since the last look (it touches it at every
    poll while some worker is still training), the deadline starts again from now.

    **Pruning is off and the draw is biased, and the two go together.** These
    passes lift `trigger_size` to `NO_PRUNE_TRIGGER` and draw through
    `tiered_draw`, which gives a quarter of the seats to each of ranks 1-10,
    11-100, 101-1,000 and the rest. That is the right place to spend a waiting
    worker's time -- the top is the only part of the ranking anything reads,
    `pick_parents` draws from the best 100. Eligibility for deletion is a percentile of `games`, so a biased draw
    makes the often-seated eligible sooner and leaves the rarely-drawn tail
    permanently immune: a fill-in pass that could prune would eat the middle of
    the population instead of its bottom, and it cannot.
    """
    from pokerlab.rl.global_arena import (
        NO_PRUNE_TRIGGER,
        run_population_sessions,
        tiered_draw,
    )

    scratch = Path(args.scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    draining = scratch / FILL_DRAINING_FILENAME
    stop_file = Path(args.fill_stop_file) if args.fill_stop_file else None
    hold_file = fill_hold_path(stop_file) if stop_file is not None else None
    cap_seconds = max(0.0, args.fill_deadline_minutes) * 60.0
    deadline = time.monotonic() + cap_seconds
    last_beat = _hold_beat(hold_file)

    announce(ELO_FILL)
    # Written *before* the first pass, so the supervisor learns this worker is
    # only waiting as soon as it is true. Writing it after would have the
    # supervisor hold the whole generation for a worker already filling in.
    draining.touch()
    passes = sessions = 0
    try:
        while True:
            if stop_file is not None and stop_file.exists():
                break
            # The only thing read is whether the hold moved since the last look: a
            # moved hold means another worker is still training, and the cap starts
            # again from now. Its mtime is the NFS server's clock, never compared
            # with this host's.
            beat = _hold_beat(hold_file)
            held = beat is not None and beat != last_beat
            if held:
                last_beat = beat
                deadline = time.monotonic() + cap_seconds
            elif time.monotonic() >= deadline:
                break
            # Re-read every pass: the previous one just moved the ratings the
            # bias is computed from, and other machines moved them too.
            ratings = ranking_for_draw(args.global_dir)
            report = run_population_sessions(
                global_dir=args.global_dir,
                root=args.global_root,
                mix=mix,
                machine=args.machine,
                population_sample=args.global_sample,
                benchmark_sample=args.global_benchmark_sample,
                sessions=args.fill_sessions,
                session_hands=args.session_hands,
                device=args.device,
                fork_workers=args.session_workers,
                lock_ttl=args.global_lock_seconds,
                trigger_size=NO_PRUNE_TRIGGER,
                k_schedule=parse_k_schedule(args.k_schedule),
                draw=tiered_draw(ratings, tiers=parse_parent_tiers(args.draw_tiers)),
                on_skip=lambda path, why: print(f"  riempimento elo, saltato {path}: {why}"),
            )
            if report.played == 0:
                print("riempimento elo: popolazione insufficiente per un tavolo, esco")
                break
            passes += 1
            # `sessions_played`, not `sessions`: the latter counts what this
            # merge folded in from every machine, which on a busy fleet is
            # thousands and would misreport what this worker played.
            sessions += report.sessions_played
            remaining = deadline - time.monotonic()
            # No ETA on purpose: the number this worker knows is its safety cap,
            # and reporting that as "time left" would make the generation's
            # `fine :` line quote hours for the one worker nobody is waiting on
            # (see `monitor.format_finishing_line`).
            print(
                f"riempimento elo: passata {passes}, {sessions} sessioni giocate, "
                + ("altri worker ancora al lavoro, tetto sospeso" if held
                   else f"tetto fra {max(0, round(remaining / 60))}m"),
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - the run is already complete and
        # published by this point; a failure here must cost the extra passes and
        # nothing else, exactly as the end-of-run pass's own guard does.
        print(f"riempimento elo interrotto per errore: {exc}")
    finally:
        # Always, including on the error path: a marker left behind would have
        # the next generation's supervisor read a stale directory as a worker
        # that is already draining.
        draining.unlink(missing_ok=True)
    print(f"riempimento elo: {passes} passate, {sessions} sessioni giocate")
    return passes, sessions


def _hold_beat(hold_file: Path | None) -> int | None:
    """The hold file's mtime in nanoseconds, or None when there is none (no supervisor, or
    it has not touched the file yet). Only compared with an earlier reading of itself."""
    if hold_file is None:
        return None
    try:
        return hold_file.stat().st_mtime_ns
    except OSError:
        return None


def _prepare_collector_copy(seed: int) -> None:
    """Runs in each forked copy of the collector: torch's random stream is the one thing
    outside the collector that decides actions, and it is a copy of the parent's, so every
    copy would draw the same numbers; and a copy must not open a thread pool of its own."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def refreshed_opponents(
    args: argparse.Namespace,
    mix,
    loaded: dict[str, Opponent],
    rng: random.Random,
) -> tuple[list[PoolMember], list[Opponent], PoolRegistry]:
    """The training pool drawn again, from the store and the ranking as they are now, with
    the settings of the first draw (`--pool-top-share`, `--pool-top-n`): the new members, the
    opponents that play them, and the in-memory registry the validation scores against.

    Only the models not already in memory are loaded from disk: one drawn again keeps the
    object it had, and the ones that left are dropped from `loaded` so their weights are
    freed."""
    ranking = load_ranking(args.global_dir).members
    members = draw_training_pool(
        ranking,
        available_labels(args.models_dir),
        size=args.pool_models,
        rng=rng,
        top_share=args.pool_top_share,
        top_n=args.pool_top_n,
    )
    registry = build_training_registry(args.models_dir, members)
    for member in members:
        if member.label not in loaded:
            for opponent in registry_opponents(
                registry,
                mix,
                device=args.device,
                members=[member],
                on_skip=lambda path, why: print(f"skipping {path.name}: {why}"),
            ):
                loaded[member.label] = opponent
    for label in set(loaded) - {member.label for member in members}:
        del loaded[label]
    opponents = [loaded[member.label] for member in members if member.label in loaded]
    return members, opponents, registry


def entropy_settings(args: argparse.Namespace) -> dict[str, float | int]:
    """The entropy bonus fields of `PPOConfig`: the annealing curve from
    `--entropy-anneal-start` to `--entropy-anneal-final` over `--entropy-anneal-iterations`,
    or, with 0 iterations, the final value from the first update. All three are axes of
    the sweep: `poker-loop` hands each worker its own, inherited from its parent and
    perturbed (`config.toml` is where a worker with no parent starts)."""
    if args.entropy_anneal_iterations:
        return {
            "entropy_coefficient": args.entropy_anneal_start,
            "entropy_coefficient_final": args.entropy_anneal_final,
            "entropy_anneal_iterations": args.entropy_anneal_iterations,
        }
    return {"entropy_coefficient": args.entropy_anneal_final}


def publish_snapshot(
    args: argparse.Namespace,
    trainer: SelfPlayTrainer,
    mix,
    *,
    run_id: str,
    k_schedule,
    early_stop: EarlyStop | None = None,
) -> str | None:
    """Publish the model the run has now, at the rating the frozen anchors give it.

    The snapshot is a copy of the weights, rated from the learner's rating and session count at this
    moment, by a pass of its own (`--snapshot-benchmark-sessions`), and published as a model with a
    label of its own, so a label still means one set of weights forever. **What the anchors said
    becomes the learner's rating** (`SelfPlayTrainer.adopt_rating`, not its session count or its
    optimizer): the next snapshot, and the final model's pass, start from it instead of from the
    validation's number. Returns the label, or None
    when it could not be rated (no anchors yet) -- a snapshot is only worth publishing with the
    rating the anchors give it, so there is no fallback to the pool's number. The file lives under
    a name the loop's sweep does not publish (`snapshot-*`): a worker that dies mid-pass leaves
    nothing behind that would enter the ranking on an unearned rating.

    With `early_stop`, the snapshot's bb/100 is its reading: when it says stop
    (`early_stop.triggered`), the snapshot is **not** published -- these weights are the run's
    final model, which the run publishes next with its own pass, and one set of weights should
    not enter the store under two labels."""
    from pokerlab.rl.benchmark import rate_against_benchmark

    iteration = trainer.iteration
    prefix = f"{args.archive_prefix}-" if args.archive_prefix else ""
    tag = f"i{iteration:04d}"
    label = f"{args.machine}-{prefix}agent-{run_id}-{tag}"
    path = Path(args.scratch_dir) / f"snapshot-{run_id}-{tag}.pt"
    pool_rating = trainer.learner_rating
    metadata = {
        **run_metadata(args),
        "snapshot_iteration": iteration,
        "run_label": f"{args.machine}-{prefix}agent-{run_id}",
    }
    trainer.archive(path, iteration=iteration, metadata=metadata)
    announce(SERIES)
    try:
        anchors = {
            label_: member.rating
            for label_, member in load_ranking(args.global_dir).members.items()
        }
        rated = rate_against_benchmark(
            trainer.play_model,
            args.benchmark_dir,
            mix,
            label=label,
            rating=pool_rating,
            games=trainer.learner_games,
            schedule=k_schedule,
            anchor_ratings=anchors,
            sessions=args.snapshot_benchmark_sessions,
            hands=args.session_hands,
            resident=args.benchmark_resident,
            rotate_every=args.benchmark_rotate_every,
            device=args.device,
            workers=args.session_workers,
            seed=(args.seed or 0) + iteration,
            on_skip=lambda path_, why: print(f"  snapshot, saltato {path_}: {why}"),
            on_progress=PhaseProgress(SERIES),
        )
        if rated is None:
            print(f"        snapshot i{iteration}: niente ancore per valutarlo, non lo pubblico")
            return None
        trainer.adopt_rating(rated.rating_after)
        if early_stop is not None and early_stop.observe(iteration, rated.bb_per_100):
            print(
                f"        snapshot i{iteration}: {rated.bb_per_100:+.1f} bb/100 su {rated.sessions} "
                f"sessioni contro {rated.opponents} ancore; early stop: nessun miglioramento da "
                f"{early_stop.since_best} snapshot (migliore {early_stop.best:+.1f} a "
                f"i{early_stop.best_iteration}), mi fermo qui e lo pubblico come modello finale",
                flush=True,
            )
            return None
        style, style_hands = merge_style(
            {name: list(pair) for name, pair in trainer.style_rates.items()},
            trainer.style_hands,
            rated.style,
            rated.style_hands,
        )
        trainer.archive(
            path,
            iteration=iteration,
            metadata={
                **metadata,
                "pool_rating": pool_rating,
                "publish_rating": rated.rating_after,
                "publish_games": rated.games_after,
                "benchmark_bb100": rated.bb_per_100,
                "benchmark_bb100_by_size": {
                    str(n): bb for n, bb in rated.bb_per_100_by_size.items()
                },
                "benchmark_hands": rated.hands,
                "style": style,
                "style_hands": style_hands,
            },
        )
        published = publish_model(
            path,
            models_dir=args.models_dir,
            global_dir=args.global_dir,
            name=f"{label}.pt",
            rating=rated.rating_after,
            games=rated.games_after,
            style=style,
            style_hands=style_hands,
            machine=args.machine,
            lock_ttl=args.global_lock_seconds,
        )
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
    if published is None:
        print(f"        snapshot i{iteration}: {label} esiste già, non lo ripubblico")
        return None
    # The ranking everything reads (`registry.json`, the dashboard, the GUI) is a snapshot
    # that otherwise waits for the next population pass, which for a long run is hours away:
    # a model published in the middle of one would not show until then. Forced, whatever the
    # file's age (it still waits for nobody: if another process is rewriting it, that one's
    # copy is as fresh).
    try:
        write_snapshot(args.global_dir, machine=args.machine, force=True)
    except OSError as exc:
        print(f"        snapshot i{iteration}: registry.json non aggiornato: {exc}")
    print(
        f"        snapshot i{iteration}: {rated.bb_per_100:+.1f} bb/100 su {rated.sessions} "
        f"sessioni contro {rated.opponents} ancore, pubblicato {published.label} "
        f"(rating {rated.rating_after:.0f}, {rated.games_after} partite)",
        flush=True,
    )
    return published.label


def inherited_rating(path: str | Path, *, default: float = DEFAULT_RATING) -> float:
    """The rating a resumed parent was published with, or `default`.

    A run that inherits its weights inherits its starting rating too: the child
    is that parent plus some training, not an unknown quantity, so starting it at
    the 1500 baseline would spend its first rated sessions re-discovering where
    its own lineage already sits. See `SelfPlayTrainer.__init__` for why this does
    not compound an ancestor's error (the prior is weak by construction) and
    `pool_registry.DEFAULT_K_SCHEDULE` for the offset that encodes how weak.

    `publish_rating` is what a model was registered with -- the number the global
    ranking holds for it. `pool_rating` is the fallback when it is missing:
    worse, being measured against one run's drawn pool, but far better than the
    baseline. Anything unreadable falls through to `default`, which is the same
    thing a fresh run does.
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - a missing or foreign file is not fatal
        return float(default)
    metadata = checkpoint.get("metadata") or {}
    for key in ("publish_rating", "pool_rating"):
        value = metadata.get(key)
        if isinstance(value, int | float) and math.isfinite(value):
            return float(value)
    return float(default)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a poker agent with self-play PPO.")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--hands", type=int, default=256, help="hands collected per iteration")
    add_table_arguments(parser)
    add_network_arguments(parser)
    # The two PPO knobs worth sweeping, exposed so a per-worker draw can reach
    # them. `epochs x clip_epsilon` is the classic stability trade -- more
    # passes over the same batch move further from the policy that collected
    # it, and the clip is what bounds how far. Adding a flag is safe; removing
    # one while a supervisor runs is what takes the fleet down (see "Never
    # delete a `poker-train` CLI flag while a supervisor is running").
    parser.add_argument(
        "--ppo-epochs", type=int, default=PPOConfig.epochs,
        help="passes PPO makes over each collected batch",
    )
    parser.add_argument(
        "--clip-epsilon", type=float, default=PPOConfig.clip_epsilon,
        help="PPO's ratio clip: how far the updated policy may move from the "
        "one that collected the batch",
    )
    parser.add_argument(
        "--minibatch-size", type=int, default=PPOConfig.minibatch_size,
        help="decisions per PPO minibatch; smaller means more gradient steps per epoch",
    )
    parser.add_argument(
        "--gae-lambda", type=float, default=TrainConfig.lam,
        help="GAE lambda: how far advantages look ahead before trusting the critic",
    )
    parser.add_argument(
        "--value-coef", type=float, default=PPOConfig.value_coefficient,
        help="weight of the value loss in the PPO loss",
    )
    parser.add_argument(
        "--policy-max-grad-norm", type=float, default=PPOConfig.policy_max_grad_norm,
        help="gradient clipping norm of the policy's weights",
    )
    parser.add_argument(
        "--update-device", default="same",
        help="where the PPO update and the critic run: same (as --device), auto (the GPU if "
        "there is one, else as --device), cpu or cuda. The hands are played on --device; with "
        "--device cpu --update-device cuda a worker collects on the CPU and trains on the GPU",
    )
    parser.add_argument(
        "--pool-refresh-every", type=int, default=0,
        help="every this many iterations, draw the opponent pool again from the store as it is "
        "now, with the same --pool-top-share and --pool-top-n (0: the pool drawn at the start "
        "stays for the whole run). Fleet-wide: read from config.toml, not swept",
    )
    parser.add_argument(
        "--pool-refresh-hands", type=int, default=0,
        help="collect each iteration's hands in blocks of at most this many and draw the "
        "opponent pool again before every block, so only --pool-models models are held at a "
        "time while the field changes every this many hands; takes the place of "
        "--pool-refresh-every (0: off). Fleet-wide: read from config.toml, not swept",
    )
    parser.add_argument(
        "--session-workers", type=int, default=1,
        help="forked copies of the process that play the sessions of a rated pass at the same "
        "time -- the validation, the pass against the anchors, the cross-machine Elo passes "
        "(1: none). They share the loaded models and exit with their sessions. A CPU-only "
        "option. Forwarded to every worker by poker-loop",
    )
    parser.add_argument(
        "--collect-workers", type=int, default=1,
        help="forked copies of the process that play an iteration's hands at the same time "
        "(1: no copies). Each adds ~120 MB while it runs and exits with its hands; a CPU-only "
        "option. Forwarded to every worker by poker-loop",
    )
    parser.add_argument(
        "--entropy-anneal-iterations", type=int, default=0,
        help="iterations over which the entropy bonus falls from --entropy-anneal-start to "
        "--entropy-anneal-final, geometrically, counted from the start of THIS run (a worker "
        "that inherited a trained parent starts the curve again); 0 = no annealing, the bonus "
        "is --entropy-anneal-final from the first update. An axis of poker-loop's sweep",
    )
    parser.add_argument(
        "--entropy-anneal-start", type=float, default=DEFAULT_ENTROPY_ANNEAL_START,
        help="entropy bonus at a run's first iteration (unused without annealing)",
    )
    parser.add_argument(
        "--entropy-anneal-final", type=float, default=DEFAULT_ENTROPY_ANNEAL_FINAL,
        help="entropy bonus once the annealing is over (the whole run's, without annealing)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr-anneal-iterations", type=int, default=0,
        help="iterations over which the learning rate falls from --lr (the worker's own, swept "
        "value) to --lr-anneal-final, geometrically, counted from the start of THIS run; "
        "0 = constant. An axis of poker-loop's sweep",
    )
    parser.add_argument(
        "--lr-anneal-final", type=float, default=DEFAULT_LR_ANNEAL_FINAL,
        help="the learning rate once the annealing is over, an absolute value (unused "
        "without annealing)",
    )
    parser.add_argument(
        "--device", default="auto",
        help="cpu, cuda or auto (the default): the GPU if there is one",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/agent.pt"))
    parser.add_argument("--resume", action="store_true", help="load --checkpoint before training")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="the shared store of every trained model: opponents are drawn from "
        "here and this run's final model is published here when it ends",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=DEFAULT_SCRATCH_DIR,
        help="where this run keeps its final model until it is published",
    )
    parser.add_argument(
        "--archive-prefix",
        default="",
        help="inserted in the published model's name after the machine id, e.g. "
        "gen0155-w07, so a model's name says which run produced it",
    )
    parser.add_argument(
        "--machine",
        default=socket.gethostname().split(".")[0],
        help="this host's id: prefixed to published model names so machines "
        "cannot collide, and named in the locks it takes",
    )
    parser.add_argument(
        "--pool-models",
        type=int,
        default=DEFAULT_POOL_SIZE,
        help="how many opponents to draw from the shared store for this run "
        "(0 disables); every run draws its own, so runs face different fields",
    )
    parser.add_argument(
        "--pool-top-share", type=float, default=DEFAULT_TOP_SHARE,
        help="share of those opponents drawn from the best-rated models; every "
        "remaining seat is drawn uniformly from the whole store",
    )
    parser.add_argument(
        "--pool-top-n", type=int, default=DEFAULT_TOP_N,
        help="how many of the best-rated models count as 'the top' for the draw",
    )
    parser.add_argument(
        "--opponent-probability",
        type=float,
        default=TrainConfig.opponent_probability,
        help="chance that a seat the learner does not hold goes to an opponent "
        "rather than to another copy of the learner. At 6-max the default 0.5 "
        "leaves 2.5 of 6 seats to opponents, every one of them a previously "
        "trained pool model; 1.0 doubles it",
    )
    parser.add_argument(
        "--table-hands", type=int, default=TrainConfig.table_hands,
        help="hands a training table keeps the same players: what the model reads about "
        "an opponent (VPIP, 3-bet...) is then true of the one in front of it, and it "
        "fills in over these hands. 1 redraws the table every hand and the statistics "
        "never exist",
    )
    parser.add_argument(
        "--concurrent-tables", type=int, default=TrainConfig.concurrent_tables,
        help="tables played in turn, hand by hand, so a batch is not the same few "
        "opponents repeated for --table-hands hands",
    )
    add_style_arguments(parser)
    parser.add_argument(
        "--allin-runouts", type=int, default=TrainConfig.allin_runouts,
        help="a hand whose betting closed before the river is trained on its expected "
        "result over this many boards instead of the one that came (unbiased, and it "
        "drops the runout's luck from the value target); 0 trains on the chips that "
        "moved. Training only: every reported and rated result is the real chips",
    )
    parser.add_argument(
        "--danger-boards", type=float, default=TrainConfig.danger_boards,
        help="a curriculum, training only: this share of the hands is dealt a dangerous river board "
        "(--danger-texture) and only their river decisions are trained on; 0 = off",
    )
    parser.add_argument(
        "--danger-texture", default=TrainConfig.danger_texture, choices=DANGER_TEXTURES,
        help="the board of --danger-boards: flush4 = exactly four cards of one suit by the river",
    )
    add_oracle_arguments(parser)
    add_raise_sizing_argument(parser)
    parser.add_argument(
        "--critic-runout", dest="critic_runout", action="store_true", default=False,
        help="the critic reads every player's equity on the board the hand will have once all "
        "five cards are out (the deck is already shuffled), not on the cards out so far: the "
        "baseline then takes the luck of the cards to come out of the advantages. Training only, "
        "never seen by the policy. Off by default: in place of the equities on the board as it "
        "stands it explained less of the return (they are what the all-in runouts' expected "
        "result follows)",
    )
    parser.add_argument(
        "--no-critic-runout", dest="critic_runout", action="store_false",
        help="the critic reads the equities on the board as it stands (the default)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--hp-arm", default="",
        help="which hyperparameter arm `poker-loop` put this worker in "
        "(\"sampled\" or \"inherited\"); recorded in the published model and "
        "never acted on, so an analysis can tell the two apart",
    )
    parser.add_argument(
        "--parent-label", default="",
        help="the published model this run resumed from, given by `poker-loop`; "
        "recorded in the published model and, with the parent's settings, in the "
        "sweep log the optimizer learns from (`rl/sweep_log.py`)",
    )
    parser.add_argument(
        "--parent-checkpoint", type=Path, default=None,
        help="the published model whose settings this run took without its weights, given by "
        "`poker-loop` with inherit_weights off: read only for the settings it records, so the "
        "finished run can say what its step from them gained (`rl/sweep_log.py`)",
    )
    parser.add_argument(
        "--parent-rating", type=float, default=None,
        help="that parent's rating in the ledger when this run started, given by `poker-loop`: "
        "the other half of the gain a run from scratch reports",
    )
    parser.add_argument(
        "--initial-rating", type=float, default=None,
        help="the rating this run starts from, given by `poker-loop`: its parent's rating in "
        "the ledger now. Without it a resumed run starts from the rating its checkpoint was "
        "published with, and a fresh one from the baseline",
    )
    parser.add_argument(
        "--eval-every", type=int, default=100,
        help="iterations between validation passes (0 disables)",
    )
    parser.add_argument(
        "--eval-sessions", type=int, default=DEFAULT_EVAL_SESSIONS,
        help="rated sessions per validation pass, each --session-hands hands "
        "with opponents re-drawn from the pool. Over a 1000-iteration run at "
        "--eval-every 100 that is 100 rated sessions, which then continue into "
        "the pass against the frozen anchors on one session count",
    )
    parser.add_argument(
        "--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR,
        help="the frozen opponent set the benchmark pass rates this run's "
        "published model against (--benchmark-sessions) -- never seated in training",
    )
    parser.add_argument(
        "--global-dir", type=Path, default=DEFAULT_GLOBAL_DIR,
        help="the cross-machine population Elo registry (rl/global_arena.py)",
    )
    parser.add_argument(
        "--global-root", type=Path, default=Path("checkpoints"),
        help="the checkpoint root: the model store (models/) and the benchmark "
        "sets (benchmark/) the population passes draw from are found under it",
    )
    parser.add_argument("--global-sample", type=int, default=DEFAULT_POPULATION_SAMPLE)
    parser.add_argument("--global-benchmark-sample", type=int, default=DEFAULT_BENCHMARK_SAMPLE)
    parser.add_argument(
        "--draw-tiers", type=draw_tiers_text, default=format_parent_tiers(DRAW_TIERS),
        help="who the population passes (end of run and fill-in) seat: the cutoffs "
             "of the rating ranking, each with an equal share of the seats (a tier is "
             "the best N rated models, or 'all'); a tier listed twice gets twice the "
             "share. '10, 100, 1000, all' is a quarter each of ranks 1-10, 11-100, "
             "101-1000 and the rest",
    )
    parser.add_argument(
        "--global-sessions", type=int, default=DEFAULT_GLOBAL_SESSIONS,
        help="rated sessions of the end-of-run population pass, each seating "
        "models drawn at random from the sample; the pass's cost is very nearly "
        "linear in it (~1.1 s per session)",
    )
    parser.add_argument(
        "--benchmark-sessions", type=int, default=DEFAULT_BENCHMARK_SESSIONS,
        help="rated sessions of --session-hands hands this run's model plays "
        "against opponents drawn at random from --benchmark-dir before it is "
        "published (0 disables). The rating it earns there is what it is "
        "published with, and its session count continues the one the validation "
        "passes built",
    )
    parser.add_argument(
        "--snapshot-every", type=int, default=0,
        help="every this many iterations the run publishes the model it has at that moment "
        "(0 = only the final one, at the end). Each snapshot plays "
        "--snapshot-benchmark-sessions rated sessions against the frozen anchors first and is "
        "published with the rating that earns, as a model of its own (the label ends in "
        "-i<iteration>); the learner's own rating and the run go on untouched",
    )
    parser.add_argument(
        "--snapshot-benchmark-sessions", type=int, default=DEFAULT_BENCHMARK_SESSIONS,
        help="rated sessions of --session-hands hands a snapshot plays against the frozen "
        "anchors to earn its published rating (the final model plays --benchmark-sessions)",
    )
    parser.add_argument(
        "--early-stop-patience", type=int, default=0,
        help="stop the run when this many snapshots in a row (--snapshot-every) have not beaten "
        "the best bb/100 against the anchors any earlier snapshot reached; the model of that "
        "moment is then the final one (0: never, the run goes to --iterations)",
    )
    parser.add_argument(
        "--early-stop-min-iterations", type=int, default=0,
        help="never stop early before this iteration, nor before the oracle ends "
        "(--belief-oracle-iterations)",
    )
    parser.add_argument(
        "--benchmark-resident", type=int, default=DEFAULT_RESIDENT_ANCHORS,
        help="frozen anchors held in memory at once during the round against "
        "them: each slice is drawn at random and dropped for the next, so this "
        "bounds the worker's memory while the round still faces the whole set",
    )
    parser.add_argument(
        "--benchmark-rotate-every", type=int, default=DEFAULT_ANCHOR_ROTATE_EVERY,
        help="rated sessions played against one slice of --benchmark-resident "
        "anchors before a new slice is drawn (lower: more checkpoint loads, "
        "more varied field)",
    )
    parser.add_argument(
        "--global-lock-seconds", type=int, default=DEFAULT_LOCK_SECONDS,
        help="how long a per-model lock lives before it counts as abandoned",
    )
    parser.add_argument(
        "--k-schedule", type=k_schedule_text, default=format_k_schedule(DEFAULT_K_SCHEDULE),
        help="the Elo K staircase as games:K pairs, e.g. '0:16, 20:11, 45:7.4': the K a "
             "model is rated at once it has played that many sessions. Applies to the "
             "learner, the pass against the anchors and the population merge",
    )
    parser.add_argument("--global-trigger-size", type=int, default=DEFAULT_POPULATION_TRIGGER)
    parser.add_argument(
        "--global-eliminate-fraction", type=float, default=DEFAULT_ELIMINATION_FRACTION
    )
    parser.add_argument(
        "--global-protect-percentile", type=float, default=DEFAULT_PROTECT_PERCENTILE
    )
    parser.add_argument(
        "--prune-protect-top", type=int, default=DEFAULT_PROTECT_TOP,
        help="the pruning keeps this many best-rated models of the store whatever they play; below "
        "them it removes the models whose play is nearest to another's (rl/diversity.py)",
    )
    parser.add_argument(
        "--diversity-probes", type=str, default=DEFAULT_PROBES,
        help="the fixed decisions a model's play is read on to tell how alike two models are "
        "(studies/agents/diversity_study.py probes); without the file nothing is pruned",
    )
    parser.add_argument(
        "--benchmark-games-percentile", type=float, default=BENCHMARK_GAMES_PERCENTILE,
        help="a model becomes a frozen anchor only if its games are above this "
        "percentile of the population's (a rating built on few games is not evidence)",
    )
    parser.add_argument(
        "--benchmark-margin", type=float, default=BENCHMARK_MARGIN,
        help="a model becomes a frozen anchor only if its rating is more than this "
        "many points above the best anchor; candidates added together must also "
        "clear each other by more than this",
    )

    parser.add_argument(
        "--global-elo", dest="global_elo", action="store_true", default=True,
        help="after this run finishes, try one cross-machine population Elo pass "
        "(on by default)",
    )
    parser.add_argument(
        "--no-global-elo", dest="global_elo", action="store_false",
        help="disable the end-of-run population pass entirely",
    )
    # Off by default, and that is the right way round: a hand-run `poker-train`
    # should end when it ends, not sit for two hours playing rating passes. Only
    # `poker-loop` turns it on, because only a supervisor has other workers to
    # wait for and a stop flag to tell this one when they are done.
    parser.add_argument(
        "--elo-fill-in", dest="elo_fill_in", action="store_true", default=False,
        help="after the end-of-run pass, keep playing rating passes until the "
        "supervisor's stop file appears or the deadline passes; a worker that "
        "finished early spends the wait on ratings instead of idling",
    )
    parser.add_argument(
        "--fill-stop-file", default="",
        help="the supervisor writes this file once every worker of the "
        "generation has finished or is itself filling in; empty means nothing "
        "will ever say stop, so only the deadline ends the phase",
    )
    parser.add_argument(
        "--fill-deadline-minutes", type=float, default=DEFAULT_FILL_DEADLINE_MINUTES,
        help="cap on the phase, in minutes, counted from the last moment the supervisor "
        "said some worker of the generation was still working (the hold file beside "
        "--fill-stop-file); the only cap there is",
    )
    parser.add_argument(
        "--fill-sessions", type=int, default=DEFAULT_FILL_SESSIONS,
        help="rated sessions of one fill-in pass, each seating models drawn at "
        "random from the sample; small on purpose, so the worker re-draws often "
        "and stops soon after being told to",
    )
    add_config_arguments(parser)
    return parser


def _sibling_parsers() -> list[argparse.ArgumentParser]:
    """Every other CLI that reads `config.toml`: a key meant for one is not a typo here."""
    return sibling_parsers("pokerlab.rl.train", with_torch=True)


def main() -> None:
    parser = build_parser()
    try:
        args, report = parse_with_config(parser, siblings=_sibling_parsers)
    except ConfigError as error:
        parser.exit(2, f"{parser.prog}: config: {error}\n")
    args.device = resolve_device(args.device)
    args.update_device = resolve_update_device(args.update_device, args.device)
    set_raise_sizing(args.raise_sizing)
    if args.print_config:
        print(format_config(
            vars(args),
            [k for k, v in report.applied.items() if vars(args)[k] == v],
            [k for k in report.overridden if k in report.applied and vars(args)[k] == report.applied[k]],
            report.override.name if report.override is not None else "machine file",
        ))
        return
    if report.path is not None:
        print(f"config: {report.files}, {len(report.applied)} valori", flush=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    mix = table_mix_from_args(args)
    k_schedule = parse_k_schedule(args.k_schedule)

    # This run's own draw from the shared store: different for every run, so
    # workers do not all train against the same field. Rated against the global
    # ranking's snapshot, and held only in memory (see `build_training_registry`).
    draw_rng = random.Random(args.seed)
    ranking = load_ranking(args.global_dir).members
    drawn = draw_training_pool(
        ranking,
        available_labels(args.models_dir),
        size=args.pool_models,
        rng=draw_rng,
        top_share=args.pool_top_share,
        top_n=args.pool_top_n,
    )
    registry = build_training_registry(args.models_dir, drawn)

    archived = (
        registry_opponents(
            registry,
            mix,
            device=args.device,
            count=args.pool_models,
            on_skip=lambda path, why: print(f"skipping {path.name}: {why}"),
        )
        if args.pool_models > 0
        else []
    )
    check_network_arguments(args)
    shape = network_shape(args)
    # The policy gets the equity network's per-player encoder (frozen, kept in the model's
    # own weights) and the critic the full network's output (training only); at version 5 the
    # policy also gets the belief network (frozen, in the model's weights too).
    equity_saved = load_equity_checkpoint(args.equity_model)
    equity_config = encoder_config(equity_saved)
    model = build_network(args, mix)
    critic = make_critic_fns(
        model, equity_net_from_checkpoint(equity_saved), device=args.update_device
    )
    if args.resume:
        # A parent of another shape cannot be loaded into this network, and
        # `pick_parents` draws by rating, not by shape, so after the shape in
        # `config.toml` changes this is an ordinary event, not an error: the worker
        # trains the new shape from scratch (and, having taken no step from that
        # parent, records no sweep observation).
        parent_shape = parent_shape_mismatch(
            args.checkpoint, shape, equity_config, args.feature_version, model.belief
        )
        if parent_shape is not None:
            print(
                f"parent has a different network ({parent_shape}), this run builds "
                f"{ {**shape, 'equity': equity_config, 'feature_version': args.feature_version} }: "
                "starting from scratch instead of resuming",
                flush=True,
            )
            args.resume = False
    trainer = SelfPlayTrainer(
        mix,
        TrainConfig(
            hands_per_iteration=args.hands,
            opponent_probability=args.opponent_probability,
            table_hands=args.table_hands,
            concurrent_tables=args.concurrent_tables,
            allin_runouts=args.allin_runouts,
            danger_boards=args.danger_boards,
            danger_texture=args.danger_texture,
            critic_runout=args.critic_runout,
            belief_oracle=args.belief_oracle,
            belief_oracle_iterations=args.belief_oracle_iterations,
            belief_oracle_mode=args.belief_oracle_mode,
            belief_oracle_near=tuple(args.belief_oracle_near),
            collect_workers=args.collect_workers,
            session_workers=args.session_workers,
            pool_refresh_hands=args.pool_refresh_hands,
            styles=style_config_from_args(args),
            lam=args.gae_lambda,
        ),
        PPOConfig(
            learning_rate=args.lr,
            learning_rate_anneal_iterations=args.lr_anneal_iterations,
            learning_rate_final=args.lr_anneal_final,
            **entropy_settings(args),
            epochs=args.ppo_epochs,
            clip_epsilon=args.clip_epsilon,
            minibatch_size=args.minibatch_size,
            value_coefficient=args.value_coef,
            policy_max_grad_norm=args.policy_max_grad_norm,
            dual_clip=args.dual_clip,
            shrink_perturb=args.shrink_perturb,
        ),
        device=args.device,
        update_device=args.update_device,
        rng=random.Random(args.seed),
        model=model,
        critic=critic,
        extra_opponents=archived,
        registry=registry,
        initial_rating=(
            args.initial_rating
            if args.initial_rating is not None
            else inherited_rating(args.checkpoint) if args.resume else DEFAULT_RATING
        ),
        k_schedule=k_schedule,
    )
    # What the parent was trained with and published at: the other half of the
    # step this run is about to take, for the sweep log written at publication.
    parent_settings: dict[str, float] = {}
    parent_rating = trainer.learner_rating
    if args.resume:
        resumed = load_checkpoint(args.checkpoint, trainer.model, device=args.update_device)
        # the file is the source of truth for the frozen encoder
        load_encoder_weights(trainer.model.equity_encoder, equity_saved)
        if args.inherit_shrink:
            # shrink and perturb at the start (Ash & Adams 2020): the inherited weights moved
            # 1 - `inherit_shrink` of the way towards a fresh initialisation
            shrink_and_perturb(trainer.model, 1 - args.inherit_shrink)
            print(f"pesi ereditati ristretti a {args.inherit_shrink} + inizializzazione nuova", flush=True)
        trainer.sync_play_model()
        parent_settings = recorded_axes(resumed.get("metadata"))
        if resumed.get("critic_head_reset"):
            print(
                f"parent's critic {critic_of(resumed) or 'scalar'} (output started "
                f"{resumed.get('critic_output_init') or 'the old way'}), this run's "
                f"{trainer.model.critic or 'scalar'}: the critic's output layer starts afresh, "
                "everything else is inherited",
                flush=True,
            )
        print(
            f"resumed from {args.checkpoint} "
            f"(rating ereditato {trainer.learner_rating:.0f})"
        )
    elif args.parent_label and args.parent_checkpoint is not None:
        # The parent's settings without its weights (`poker-loop` with inherit_weights off):
        # read for the step the sweep log will report, with the parent's rating in the ledger
        # when this run started as the other half of the gain. No rating, no observation. A
        # parent with trunks of the other kind gave no shape: this run's came from `[network]`.
        parent_settings = parent_step_axes(
            parent_run_metadata(args.parent_checkpoint), getattr(args, "residual", 0)
        )
        if args.parent_rating is not None and math.isfinite(args.parent_rating):
            parent_rating = float(args.parent_rating)
        else:
            parent_settings = {}
        print(
            f"pesi da zero, iperparametri di {args.parent_label}"
            + (f" (rating {parent_rating:.0f})" if parent_settings else ""),
            flush=True,
        )
    early_stop = EarlyStop(
        patience=args.early_stop_patience if args.snapshot_every > 0 else 0,
        min_iterations=effective_min_iterations(
            args.early_stop_min_iterations, args.belief_oracle, args.belief_oracle_iterations
        ),
    )
    if early_stop.patience:
        print(
            f"early stop: dopo {early_stop.patience} snapshot senza un nuovo massimo contro le "
            f"ancore, non prima dell'iterazione {early_stop.min_iterations}",
            flush=True,
        )

    run_id = time.strftime("%Y%m%d-%H%M%S")
    Path(args.scratch_dir).mkdir(parents=True, exist_ok=True)
    archive_path = Path(args.scratch_dir) / f"agent-{run_id}.pt"
    print(f"device {args.device} | tables {sizes_text(args.table_weights)} | {args.hands} hands/iteration")
    if args.update_device != args.device:
        print(f"update on {args.update_device}: hands are played on {args.device}", flush=True)
    # Built from `run_metadata`, not from `args` directly, so the line in the log
    # and the metadata inside the published checkpoint cannot disagree about what
    # this run was.
    recorded = run_metadata(args)
    print(
        hyperparameters_marker({axis: recorded[axis] for axis in REPORTED_AXES if axis in recorded}),
        flush=True,
    )
    models = registry.ranked()
    if models:
        print(f"pool: drew {len(models)} of {len(available_labels(args.models_dir))} models "
              f"from {args.models_dir}, seating {len(archived)}")
        print(registry.summary(limit=5))
        # On its own line and in a fixed shape, because `rl/monitor.py` parses it
        # into the `pool` column of `--status` and the dashboard. Without it the
        # `eval` and `rating` columns are uninterpretable: they say how the learner
        # did, and this says against whom. Two workers of the same generation draw
        # different fields, so a rating of 1520 can mean opposite things.
        pool_ratings = [m.rating for m in registry.members.values()]
        if pool_ratings:
            print(
                f"pool rating: media {statistics.fmean(pool_ratings):.0f} "
                f"min {min(pool_ratings):.0f} max {max(pool_ratings):.0f}",
                flush=True,
            )
    else:
        print(f"no models in {args.models_dir} yet -- plain self-play for this run")
    if args.entropy_anneal_iterations:
        print(
            f"entropy bonus: {args.entropy_anneal_start:g} -> {args.entropy_anneal_final:g} "
            f"over {args.entropy_anneal_iterations} iterations",
            flush=True,
        )
    if args.lr_anneal_iterations:
        print(
            f"learning rate: {args.lr:g} -> {args.lr_anneal_final:g} "
            f"over {args.lr_anneal_iterations} iterations",
            flush=True,
        )
    live_members = list(registry.members.values())
    live_opponents = {opponent.label: opponent for opponent in archived}
    # The pool drawn again every --pool-refresh-hands hands, inside the iteration: the trainer
    # calls this before each block of hands. Only the models of the pool in use are held (the
    # ones that left are freed here, and their pages handed back), so --pool-models sizes the
    # memory and --pool-refresh-hands how often the field changes.
    by_hands = args.pool_refresh_hands > 0 and args.pool_models > 0
    faced: dict[str, float] = {}  # every model drawn in this iteration -> its rating
    draws = 0

    def refresh_by_hands() -> None:
        nonlocal live_members, draws
        live_members, opponents, live_registry = refreshed_opponents(
            args, mix, live_opponents, draw_rng
        )
        trainer.refresh_opponents(opponents, live_registry)
        release_free_memory()
        draws += 1
        faced.update((member.label, member.rating) for member in live_members)

    first_iteration = True
    for _ in range(args.iterations):
        if by_hands:
            faced.clear()
            draws = 0
            if first_iteration:  # the run's first block plays the pool drawn at the start
                faced.update((member.label, member.rating) for member in live_members)
        elif (
            args.pool_refresh_every > 0
            and args.pool_models > 0
            and trainer.iteration > 0
            and trainer.iteration % args.pool_refresh_every == 0
        ):
            before = {member.label for member in live_members}
            live_members, opponents, live_registry = refreshed_opponents(
                args, mix, live_opponents, draw_rng
            )
            trainer.refresh_opponents(opponents, live_registry)
            changed = len({member.label for member in live_members} - before)
            ratings = [member.rating for member in live_members]
            print(f"pool refreshed: {changed} of {len(live_members)} models are new", flush=True)
            if ratings:
                # The same line, in the same shape, as after the first draw: the watcher keeps
                # the last one, so the `pool` column follows the field the run faces now.
                print(
                    f"pool rating: media {statistics.fmean(ratings):.0f} "
                    f"min {min(ratings):.0f} max {max(ratings):.0f}",
                    flush=True,
                )
        stats = trainer.train_iteration(refresh=refresh_by_hands if by_hands else None)
        first_iteration = False
        if by_hands and draws:
            print(
                f"pool refreshed: {draws} draws of {args.pool_models} in this iteration "
                f"(every {args.pool_refresh_hands} hands at most), {len(faced)} distinct models",
                flush=True,
            )
            # The usual line over every model the iteration faced, so the `pool` column of
            # `--status` and the dashboard follows the field of the iteration just played.
            print(
                f"pool rating: media {statistics.fmean(faced.values()):.0f} "
                f"min {min(faced.values()):.0f} max {max(faced.values()):.0f}",
                flush=True,
            )
        print(
            f"iter {int(stats['iteration']):4}  "
            f"reward {stats['reward_bb']:+7.2f} bb  "
            f"policy {stats['policy_loss']:+.4f}  "
            f"value {stats['value_loss']:8.3f}  "
            f"entropy {stats['entropy']:.3f}  "
            f"kl {stats['approx_kl']:.4f}  "
            f"clip {stats['clip_fraction']:.3f}"
        )
        # Every iteration, so the dashboard can draw it like the `iter` columns; a line
        # of its own so the `iter` format the status parsers read does not change.
        print(
            format_gradient_line(
                GradientReading(
                    policy=ClipReading(
                        stats["grad_norm_policy"], stats["grad_norm_policy_sd"],
                        stats["grad_clipped_policy"], args.policy_max_grad_norm,
                    ),
                    critic=NormReading(stats["grad_norm_critic"], stats["grad_norm_critic_sd"]),
                    steps=int(stats["grad_steps"]),
                )
            )
        )
        iteration = int(stats["iteration"])
        if trainer.value_diagnostics is not None and (
            iteration == 1 or iteration % VALUE_DIAGNOSTICS_EVERY == 0
        ):
            for line in format_value_diagnostics(trainer.value_diagnostics):
                print(line)
            if trainer.style_hands:
                print(format_style_line(trainer.style_hands, trainer.style_rates))
                for group, (hands, rates) in trainer.style_by_group.items():
                    print(format_style_line(hands, rates, group=group))
            # Starts with "vantaggi", so the status parsers (which read only
            # `iter ` lines) are unaffected, like the `valore` lines.
            print(
                f"vantaggi grezzi: media {stats['adv_mean']:+.4f}  "
                f"std {stats['adv_std']:.4f}"
            )
        if args.eval_every and (
            iteration % args.eval_every == 0
            # The last iteration always evaluates, whatever the interval: this
            # reading is the run's final word on the learner, and it is also the
            # rating the model is published with whenever the benchmark pass
            # cannot run.
            or iteration == args.iterations
        ):
            # Nobody to play against yet (an empty store): rating waits for a
            # later run, but the live checkpoint is still saved.
            if registry.members:
                announce(EVALUATION)
                win_rate = trainer.evaluate_against_pool(
                    args.eval_sessions,
                    seed=args.seed,
                    hands=args.session_hands,
                )
                print(
                    f"        eval vs pool: {win_rate:+.1f} bb/100  "
                    f"rating {trainer.learner_rating:.0f}"
                )
            save_checkpoint(
                args.checkpoint, trainer.model, trainer.optimizer, iteration=trainer.iteration
            )
            print(f"        saved {args.checkpoint}")

        if (
            args.snapshot_every
            and iteration % args.snapshot_every == 0
            and iteration < args.iterations
        ):
            publish_snapshot(
                args, trainer, mix, run_id=run_id, k_schedule=k_schedule, early_stop=early_stop
            )
            if early_stop.triggered:
                break

    # **The model that is kept is the one the run ends with**, and it is written
    # once, here. It has to be written before the benchmark pass: that pass
    # measures `trainer.model` -- the live weights -- and publishes the rating it
    # earns, so the archive has to *be* those weights or the number would
    # describe a different model than the one that goes into the store. Written
    # this early, a worker that dies during the benchmark still leaves a file
    # (and the sidecar with its rating) for the loop's sweep to publish.
    #
    # **The latest checkpoint, not the best-rated one.** The rating comes from a
    # few thousand hands against this run's own drawn pool, a noisy measurement,
    # while training improving the model is a reliable prior: selecting on a noisy
    # rating throws away part of the improvement the later checkpoint carries.
    # Re-measure this (duplicate-deck duel of a mid-run checkpoint against the
    # final one from the same seed) before changing it. Replace the blind rule
    # only with a *good* measurement -- the benchmark bb/100 is deterministic and
    # scored against models never seated in training, so selecting on it would
    # also catch the runs where the later model genuinely is worse.
    pool_rating = trainer.learner_rating
    final_iteration = trainer.iteration
    trainer.archive(archive_path, iteration=final_iteration, metadata=run_metadata(args))
    print(f"        archived {archive_path} (iterazione {final_iteration}, "
          f"rating {pool_rating:.0f})")

    # **The benchmark pass runs before publishing, and its rating is what the
    # model is published with.** The alternative -- publish first, on the rating
    # `evaluate_against_pool` measured -- puts a model into the global ranking on
    # a number earned against the 50 opponents this one run happened to draw,
    # which orders the top of the ranking unreliably. The frozen anchors
    # are a fixed scale and are never seated in training, so the rating they give
    # means the same thing for every model on every machine.
    #
    # **These sessions are deliberately NOT queued for the global merge.** They
    # are already in the rating the model is published with, and
    # `_apply_session` would re-apply the identical evidence a second time from
    # the member's own games count -- worse than applying it once (simulated),
    # because re-using the same outcomes cannot add information and does add
    # movement. The model is registered with the rating *and* the session
    # count this pass earned (`games_after`), which is what makes the local
    # computation authoritative rather than a report.
    prefix = f"{args.archive_prefix}-" if args.archive_prefix else ""
    label = f"{args.machine}-{prefix}{archive_path.stem}"
    publish_rating = pool_rating
    publish_games = trainer.learner_games
    benchmark_bb100: float | None = None
    benchmark_by_size: dict[str, float] = {}
    benchmark_hands = 0
    # How the model plays: what training measured, then refreshed by the benchmark
    # pass below, whose half a million hands dwarf the training window.
    final_style = {name: list(pair) for name, pair in trainer.style_rates.items()}
    final_style_hands = trainer.style_hands

    if args.benchmark_sessions > 0:
        announce(SERIES)
        from pokerlab.rl.benchmark import rate_against_benchmark

        anchors = {
            label_: member.rating
            for label_, member in load_ranking(args.global_dir).members.items()
        }
        rated = rate_against_benchmark(
            trainer.play_model,
            args.benchmark_dir,
            mix,
            label=label,
            rating=pool_rating,
            games=trainer.learner_games,
            schedule=k_schedule,
            anchor_ratings=anchors,
            sessions=args.benchmark_sessions,
            hands=args.session_hands,
            resident=args.benchmark_resident,
            rotate_every=args.benchmark_rotate_every,
            device=args.device,
            workers=args.session_workers,
            seed=args.seed or 0,
            on_skip=lambda path, why: print(f"  benchmark, saltato {path}: {why}"),
            on_progress=PhaseProgress(SERIES),
        )
        if rated is not None:
            publish_rating = rated.rating_after
            publish_games = rated.games_after
            benchmark_bb100, benchmark_hands = rated.bb_per_100, rated.hands
            final_style, final_style_hands = merge_style(
                final_style, final_style_hands, rated.style, rated.style_hands
            )
            print(
                f"        benchmark: {rated.bb_per_100:+.1f} bb/100 su "
                f"{rated.sessions} sessioni contro {rated.opponents} ancore, "
                f"rating {publish_rating:.0f} "
                f"(era {pool_rating:.0f} contro il pool, "
                f"{publish_games} partite)"
            )
            # A diagnostic and nothing else: the rating is one number over the
            # whole mixture, this says whether a model is lopsided across sizes.
            benchmark_by_size = {str(n): bb for n, bb in rated.bb_per_100_by_size.items()}
            print(
                "        per tavolo: "
                + "  ".join(f"{n} giocatori {bb:+.1f}" for n, bb in rated.bb_per_100_by_size.items())
                + " bb/100"
            )

    # The outcomes only exist now, after the benchmark pass, so the archive
    # is rewritten once with them before it is copied into the store. Same
    # weights (`trainer.model` is what the pass just measured, and what the
    # last archive holds), one 3 MB write, and the published model then
    # carries both what it was configured with and what that produced --
    # which is what makes a population of runs analysable at all.
    #
    # `benchmark_bb100` is the response variable to read: `--benchmark-sessions`
    # sessions of 1,000 hands against the frozen anchors, which are never
    # seated in training and whose ratings are pinned.
    trainer.archive(
        archive_path,
        iteration=final_iteration,
        metadata={
            **run_metadata(args),
            "pool_rating": pool_rating,
            "publish_rating": publish_rating,
            "publish_games": publish_games,
            "benchmark_bb100": benchmark_bb100,
            "benchmark_bb100_by_size": benchmark_by_size,
            "benchmark_hands": benchmark_hands,
            "early_stop": early_stop.summary(),
            # How the model plays at the end of training (events, opportunities over
            # its last `STYLE_WINDOW` seat-hands), kept with the weights it describes.
            "style": final_style,
            "style_hands": final_style_hands,
        },
    )
    # The CPU this child cost, up to its publication: training, validation and the
    # benchmark pass. Process time and not wall time -- a machine running twenty
    # workers would otherwise bill a setting for its neighbours.
    cpu_seconds = time.process_time()
    published = publish_model(
        archive_path,
        models_dir=args.models_dir,
        global_dir=args.global_dir,
        name=f"{args.machine}-{prefix}{archive_path.name}",
        rating=publish_rating,
        games=publish_games,
        style=final_style,
        style_hands=final_style_hands,
        machine=args.machine,
        lock_ttl=args.global_lock_seconds,
    )
    if published is not None:
        print(
            f"published {published.label} "
            f"(rating {publish_rating:.0f}, {publish_games} partite)"
        )
        archive_path.unlink(missing_ok=True)
        archive_path.with_suffix(".json").unlink(missing_ok=True)
        record_sweep_observation(
            args,
            label=published.label,
            parent_rating=parent_rating,
            parent_settings=parent_settings,
            rating=publish_rating,
            cpu_seconds=cpu_seconds,
        )

    if args.global_elo:
        try:
            from pokerlab.rl.global_arena import run_population_sessions, tiered_draw

            report = run_population_sessions(
                global_dir=args.global_dir,
                root=args.global_root,
                mix=mix,
                machine=args.machine,
                population_sample=args.global_sample,
                benchmark_sample=args.global_benchmark_sample,
                sessions=args.global_sessions,
                session_hands=args.session_hands,
                device=args.device,
                fork_workers=args.session_workers,
                lock_ttl=args.global_lock_seconds,
                draw=tiered_draw(
                    ranking_for_draw(args.global_dir),
                    tiers=parse_parent_tiers(args.draw_tiers),
                ),
                trigger_size=args.global_trigger_size,
                eliminate_fraction=args.global_eliminate_fraction,
                protect_percentile=args.global_protect_percentile,
                protect_top=args.prune_protect_top,
                diversity_probes=args.diversity_probes,
                k_schedule=k_schedule,
                on_skip=lambda path, why: print(f"  global pass, saltato {path}: {why}"),
                on_phase=announce,
                on_progress=PhaseProgress(ELO_PLAY),
            )
        except Exception as exc:  # noqa: BLE001 - a shared cross-machine pass
            # must never turn an otherwise-successful training run into a
            # failed process exit; the next run, here or elsewhere, just
            # tries again.
            print(f"global pass saltato per errore: {exc}")
        else:
            if report.sessions == 0 and report.deferred_sessions == 0:
                print("global pass: popolazione insufficiente per un tavolo, salto questa passata")
                if report.ghosts_dropped:
                    print(f"  ripulite {report.ghosts_dropped} voci fantasma dal registro")
            else:
                line = (
                    f"global pass: {report.sessions} sessioni, "
                    f"{report.participants} modelli coinvolti"
                )
                if report.deferred_sessions:
                    line += f", {report.deferred_sessions} rimandate (modelli occupati)"
                if report.ghosts_dropped:
                    line += f", {report.ghosts_dropped} voci fantasma ripulite"
                if report.triggered_elimination:
                    line += (
                        f", eliminati {report.eliminated}, "
                        f"{report.deleted_files} file cancellati"
                    )
                print(line)
        try:
            from pokerlab.rl.global_arena import add_benchmark_candidates

            for member in add_benchmark_candidates(
                global_dir=args.global_dir,
                root=args.global_root,
                machine=args.machine,
                games_percentile=args.benchmark_games_percentile,
                margin=args.benchmark_margin,
                minimum_anchors=mix.max_players - 1,
                lock_ttl=args.global_lock_seconds,
                on_skip=lambda path, why: print(f"  benchmark, saltato {path}: {why}"),
            ):
                print(
                    f"benchmark: aggiunto {member.label} "
                    f"(rating {member.rating:.0f}, {member.games} partite)"
                )
        except Exception as exc:  # noqa: BLE001 - same reasoning as the pass above
            print(f"aggiunta al benchmark saltata per errore: {exc}")

    # Only after the run's own pass: the fill-in passes are extra, and a worker
    # whose own results were not merged has nothing to fill in *for*.
    if args.elo_fill_in:
        run_elo_fill_in(args, mix)

    # Whatever happened above -- a pass skipped, an error absorbed, no pass
    # asked for -- the run got to its end; the watcher's "still working" ends here.
    announce(DONE)


if __name__ == "__main__":
    main()
