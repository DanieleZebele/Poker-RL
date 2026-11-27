"""Turning played hands into PPO training data.

There is no Gym-style `step()` in this path on purpose. `Table` drives a hand
synchronously and `RLAgentPlayer` reports every decision through its
`on_decision` hook, so a trajectory falls out of ordinary play with no threads
and no re-implementation of the betting loop.

Pure Python, like the rest of the encoding path: numpy and torch only earn their
place in `rl/ppo.py`, where trajectories become tensors.
"""

from __future__ import annotations

import multiprocessing
import random
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pokerlab.cards.card import Card, Rank, Suit
from pokerlab.engine.actions import Action, LegalAction
from pokerlab.engine.arranged_deal import ArrangingRandom, deal_positions
from pokerlab.engine.history import HandHistory
from pokerlab.engine.stats import StatsTracker, analyse_hand
from pokerlab.engine.table import Table
from pokerlab.players.base import Observation, Player
from pokerlab.players.rl_agent import DealView, DecisionRecord, PolicyFn, RLAgentPlayer
from pokerlab.rl.allin_reward import DEFAULT_ALLIN_RUNOUTS, expected_deltas
from pokerlab.rl.belief_inputs import NEAR_COMBOS, MemoryTracker
from pokerlab.rl.style_log import SIZE_GROUPS, STYLE_WINDOW, size_group
from pokerlab.rl.styles import StyleConfig
from pokerlab.rl.table_mix import TableMix
from pokerlab.rl.value_diagnostics import street_label

STYLE_PLAYER = "learner"

# How the training collector seats its tables. A table keeps the same players for
# `DEFAULT_TABLE_HANDS` hands (the statistics window of `engine/stats.py`), so what
# the model reads about an opponent is true of the player in front of it; and
# `DEFAULT_CONCURRENT_TABLES` tables are played in turn, hand by hand, so a batch is
# not the same few opponents repeated. One hand per table is the old behaviour.
DEFAULT_TABLE_HANDS = 200
DEFAULT_CONCURRENT_TABLES = 8


@dataclass(frozen=True)
class CriticFns:
    """What a collector needs because the critic reads more than the policy does
    (`rl/policy.py`): two batched callables, so this module stays free of torch.

    `equity` maps the `DealView`s of many decisions to one row of equities each (a
    number per seat in the order of the views, 0 for a seat out of the hand), and `value`
    maps their policy features and those rows to the critic's state values."""

    equity: Callable[[Sequence[DealView]], list[list[float]]]
    value: Callable[[Sequence[list[float]], Sequence[list[float]]], list[float]]


# How many decisions go through the critic's callables at once.
CRITIC_CHUNK = 4096


@dataclass
class HandTrajectory:
    """One seat's decisions in one hand, plus the terminal reward.

    The episode is a single hand, and every hand starts from freshly drawn
    stacks: `Observation` has no memory of previous hands, so an episode
    spanning several hands would not be Markov with respect to the features.
    """

    seat: int
    player_id: str
    decisions: list[DecisionRecord]
    reward: float  # chip delta over the hand, always in big blinds
    num_players: int = 0  # the table this hand was played at, for per-size reporting
    # The most this seat could win or lose, in big blinds: its own stack or the
    # deepest opponent's, whichever is smaller. What sets the scale of the hand's
    # result, so it is what `value_diagnostics` groups the targets by.
    effective_stack_bb: float = 0.0
    advantages: list[float] = field(default_factory=list)
    returns: list[float] = field(default_factory=list)


def compute_gae(
    trajectory: HandTrajectory, *, gamma: float = 1.0, lam: float = 0.95
) -> tuple[list[float], list[float]]:
    """Generalised advantage estimation over one hand.

    `gamma` defaults to 1.0: hands are finite and the reward is terminal, so
    every decision genuinely contributes to the final chip delta and
    discounting would only add bias. `lam < 1` still trades a little bias for
    variance against an imperfect critic.
    """
    values = [d.value for d in trajectory.decisions]
    rewards = [d.reward for d in trajectory.decisions]
    advantages = [0.0] * len(values)

    next_value = 0.0  # the hand is over after the last decision
    running = 0.0
    for t in reversed(range(len(values))):
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
        next_value = values[t]

    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


@dataclass(frozen=True)
class Opponent:
    """A non-learner seat filler: a label plus a uniform-signature factory."""

    label: str
    factory: Callable[[str, str, random.Random], Player]


def policy_opponent(label: str, policy_fn: PolicyFn, mix: TableMix) -> Opponent:
    """Wrap a frozen policy (a previously trained model) as an opponent.

    The factory takes an optional style (`rl/styles.py`) as a fourth argument: the same
    weights, with a push on the logits. The model is loaded once however many styles it
    plays with."""

    def factory(player_id: str, name: str, rng: random.Random, style=None) -> Player:
        return RLAgentPlayer(
            player_id,
            name,
            policy_fn=policy_fn,
            big_blind=mix.big_blind,
            starting_stack=mix.starting_stack,
            style=style,
        )

    return Opponent(label=label, factory=factory)


class OpponentPool:
    """Who fills the seats the learner is not sitting in.

    Self-play against nothing but the current policy can chase its own tail:
    the reward is relative, so both sides can drift without either getting
    stronger, and the agent learns exploits that only work against its twin.
    Previously trained models (`extra_opponents`, drawn from the ranked pool --
    see `train.py::registry_opponents`) anchor it to something that does not
    move with it.

    **The run's own past selves are deliberately not in here.** A frozen
    snapshot of the learner is a copy of the network being trained, so it
    drifts with it and anchors nothing -- the opposition it provides is the
    same tail-chasing self-play the fixed pool exists to replace, and every
    seat it took was a seat not facing a real, independently trained model.
    With nothing in the pool (an empty store, the very first run ever),
    `sample` returns `None` and every seat goes to the learner -- plain
    self-play until there is something else to train against.
    """

    def __init__(self, opponents: Sequence[Opponent] = ()) -> None:
        self._fixed = list(opponents)

    def sample(self, rng: random.Random) -> Opponent | None:
        """An opponent for one seat, or None to seat the learner there."""
        return rng.choice(self._fixed) if self._fixed else None

    def __len__(self) -> int:
        return len(self._fixed)


class SeatProxy(Player):
    """Delegates to whoever occupies the seat this hand.

    Swapping occupants this way keeps one `Table` alive across hands, so the
    button keeps rotating; rebuilding the table per hand would reset it to the
    same seat every time.
    """

    def __init__(self, player_id: str, name: str) -> None:
        super().__init__(player_id, name)
        self.inner: Player | None = None

    def act(self, observation: Observation, legal_actions: list[LegalAction]) -> Action:
        assert self.inner is not None, "seat was never assigned an occupant"
        return self.inner.act(observation, legal_actions)


DANGER_TEXTURES = ("flush4",)


def danger_board(rng: random.Random, num_players: int, texture: str = "flush4") -> dict[int, Card]:
    """Where to deal a dangerous river board, as `ArrangingRandom` placements. `flush4`: exactly four
    cards of one suit among the five (any four ranks of a random suit, one card of another suit), in
    a random order, so the fourth suited card falls on the flop, the turn or the river alike. The hole
    cards are left to the shuffle: given the board, every hand still holds what it would."""
    if texture not in DANGER_TEXTURES:
        raise ValueError(f"unknown danger texture {texture!r}: one of {DANGER_TEXTURES}")
    suit = rng.choice(list(Suit))
    suited = [Card(rank, suit) for rank in rng.sample(list(Rank), 4)]
    other = rng.choice([Card(rank, s) for s in Suit if s != suit for rank in Rank])
    board = [*suited, other]
    rng.shuffle(board)
    positions = deal_positions(num_players)
    slots = [*positions["flop"], *positions["turn"], *positions["river"]]
    return dict(zip(slots, board, strict=True))


class TableBank:
    """One `Table` per table size, built the first time that size is needed.

    Every size keeps its own button and its own seat proxies, so a run that
    moves between 2 and 9 seats never rebuilds a table (which would reset the
    button) and a size's positions stay uniform over time.

    **Stacks are drawn here, per hand, from a separate rng**: `Table` consumes its
    own `random.Random` only to shuffle, once per hand, so keeping the stacks off
    it means a fixed seed deals the identical card sequence whatever the stacks
    and the betting turn out to be -- which the duplicate-deck measurements
    (`studies/agents/duel_power.py`) rely on.
    """

    def __init__(
        self,
        mix: TableMix,
        rng: random.Random,
        stack_rng: random.Random | None = None,
    ) -> None:
        self.mix = mix
        self._rng = rng
        self._stack_rng = stack_rng if stack_rng is not None else random.Random(rng.random())
        self._tables: dict[tuple[int, int], tuple[Table, list[SeatProxy]]] = {}
        # The hand just played, for a caller that wants more than the stacks.
        self.last_hand: HandHistory | None = None
        # Every seat's hole cards in the hand being played, from the table's own
        # spectator hook: what a critic that sees more than the players do reads.
        self.hole_cards: dict[int, tuple[Card, Card]] = {}
        # And the five community cards the hand will have (the engine's `runout`).
        self.runout: tuple[Card, ...] = ()
        # Cards the next hand must deal where (`arrange_next`), or None for an ordinary shuffle.
        self._arranged: dict[int, Card] | None = None

    def _entry(self, num_players: int, slot: int = 0) -> tuple[Table, list[SeatProxy]]:
        entry = self._tables.get((slot, num_players))
        if entry is None:
            proxies = [SeatProxy(f"s{seat}", f"S{seat}") for seat in range(num_players)]
            entry = (
                Table(
                    self.mix.config(num_players),
                    list(proxies),
                    rng=self._rng,
                    on_hand_started=self._hand_started,
                    memory_tracker=MemoryTracker(),
                ),
                proxies,
            )
            self._tables[(slot, num_players)] = entry
        return entry

    def _hand_started(self, info: dict) -> None:
        self.hole_cards = info["hole_cards"]
        self.runout = info["runout"]

    def reseed(self, seed: int) -> None:
        """Restart both random streams (the deals and the stacks) from `seed`: what a forked
        copy of the collector does so that it does not repeat its siblings' hands."""
        self._rng.seed(seed)
        self._stack_rng.seed(self._rng.random())

    def seats(self, num_players: int, slot: int = 0) -> list[SeatProxy]:
        """The proxies of the `num_players` table, for the caller to seat.

        `slot` names one of several tables of the same size played at once (each with
        its own button and its own statistics); one slot is all most callers use."""
        return self._entry(num_players, slot)[1]

    def reset_stats(self, num_players: int, slot: int = 0) -> None:
        """Start the statistics of this table afresh: a new set of players is about to
        sit, and what was learned about the last ones describes nobody here. The same for
        its memory (`rl/belief_inputs.py`), which the belief networks of version 5 read:
        computed only when such a model asks, so a table without one pays for a list."""
        table = self._entry(num_players, slot)[0]
        table.stats_tracker = StatsTracker()
        table.memory_tracker = MemoryTracker()

    def arrange_next(self, placements: dict[int, Card]) -> None:
        """Deal the next hand with these cards at these positions of the deal order
        (`engine/arranged_deal.py`), the rest shuffled as usual: a training curriculum's way to
        meet a rare board more often (`SelfPlayCollector(danger_boards=)`). One hand only."""
        self._arranged = dict(placements)

    def play_hand(self, num_players: int, slot: int = 0) -> tuple[list[int], list[int]]:
        """One hand from freshly drawn stacks: `(stacks before, stacks after)`."""
        table, _proxies = self._entry(num_players, slot)
        before = self.mix.draw_stacks(self._stack_rng, num_players)
        table.stacks = list(before)
        arranged, self._arranged = self._arranged, None
        if arranged is None:
            self.last_hand = table.play_hand().hand_history
        else:
            # `Table` uses its rng only to shuffle, once per hand: lending it an arranging one
            # for this hand deals the chosen cards through the engine's own dealing.
            table._rng = ArrangingRandom(arranged, seed=self._rng.random())
            try:
                self.last_hand = table.play_hand().hand_history
            finally:
                table._rng = self._rng
        return before, list(table.stacks)

    def play_session(
        self,
        num_players: int,
        hands: int,
        on_hand: Callable[[HandHistory], None] | None = None,
    ) -> list[int]:
        """`hands` hands at one table size: the chip delta of every seat.

        **A session has its own opponent statistics**: the tracker starts blank and watches
        the session's hands, so a model reads, as it plays, what the players in front of it
        have done -- as in training, which is what makes a rating measure the model it
        trained. The next session, with other players in the seats, starts blank again.

        `on_hand`, if given, is handed each finished hand."""
        self.reset_stats(num_players)
        deltas = [0] * num_players
        for _ in range(hands):
            before, after = self.play_hand(num_players)
            if on_hand is not None and self.last_hand is not None:
                on_hand(self.last_hand)
            for seat in range(num_players):
                deltas[seat] += after[seat] - before[seat]
        return deltas


@dataclass
class _TableSession:
    """One table of the training collector: who sits where until `hands_left` runs out."""

    num_players: int
    occupants: list[Opponent | None]  # None: the learner
    players: list[Player]
    hands_left: int


class SelfPlayCollector:
    """Plays hands and collects the learner's trajectories.

    Every hand draws its own table (`TableMix`): a size, and an independent
    starting stack for every seat. The stacks are redrawn after every hand
    rather than carried over, so the agent trains on a stationary distribution
    instead of drifting into short-stack and busted-seat states; the button of
    each size still rotates, so positions stay uniform.

    With no `opponent_pool`, every seat is the learner -- plain self-play.

    `reward_scale` multiplies the big-blind chip delta to produce the *training*
    reward the critic has to predict. Leaving it at 1.0 means value targets span
    roughly +/- the deepest stack in big blinds -- 100 -- so the squared value loss
    lands around 10,000 and swamps a policy loss of order 0.01.
    `big_blind / starting_stack` (the deepest stack) puts a full-depth swing at
    1.0. `HandTrajectory.reward` stays in big blinds regardless, for reporting.

    **A hand whose betting closed before the river is trained on its expected result**
    (`rl/allin_reward.py`) over `allin_runouts` boards instead of the one that came:
    no decision follows, so it is unbiased and drops the runout's luck, which is most
    of the value target's variance on the preflop. 0 trains on the chips that moved.
    `HandTrajectory.reward` is always the chips that moved.
    """

    def __init__(
        self,
        mix: TableMix,
        policy_fn: PolicyFn,
        *,
        rng: random.Random | None = None,
        opponent_pool: OpponentPool | None = None,
        opponent_probability: float = 0.5,
        reward_scale: float = 1.0,
        table_hands: int = DEFAULT_TABLE_HANDS,
        concurrent_tables: int = DEFAULT_CONCURRENT_TABLES,
        allin_runouts: int = DEFAULT_ALLIN_RUNOUTS,
        styles: StyleConfig | None = None,
        critic: CriticFns,
        critic_runout: bool = False,
        child_setup: Callable[[int], None] | None = None,
        danger_boards: float = 0.0,
        danger_texture: str = "flush4",
    ) -> None:
        if not 0.0 <= danger_boards <= 1.0:
            raise ValueError("danger_boards is a share of the hands, between 0 and 1")
        if table_hands < 1 or concurrent_tables < 1:
            raise ValueError("table_hands and concurrent_tables must be at least 1")
        if allin_runouts < 0:
            raise ValueError("allin_runouts must be 0 (off) or more")
        self._allin_runouts = allin_runouts
        # Called with a fresh seed in every forked copy that plays hands (see `collect`):
        # the place to restart whatever random stream lives outside this module (torch's).
        self._child_setup = child_setup
        self._styles = styles if styles is not None else StyleConfig()
        # Opponent seats opened so far, and how many of them were given a style.
        self.opponent_seats = 0
        self.styled_seats = 0
        self._critic = critic
        self._mix = mix
        self._reward_scale = reward_scale
        self._table_hands = table_hands
        self._sessions: list[_TableSession | None] = [None] * concurrent_tables
        self._turn = 0
        self._pool = opponent_pool
        self._opponent_probability = opponent_probability
        self._rng = rng if rng is not None else random.Random()
        self._pending: dict[int, list[DecisionRecord]] = {}
        self._style = StatsTracker(window=STYLE_WINDOW)
        # The same, kept apart per group of table sizes, each over its own window.
        self._style_by_group = {
            f"{low}-{high}": StatsTracker(window=STYLE_WINDOW) for low, high in SIZE_GROUPS
        }

        # Oracle guiding (feature version 5): the share of the opponents' true cards in the
        # learner's beliefs and how they are given (`belief_inputs.ORACLE_MODES`), set by the
        # trainer before every iteration.
        self.oracle_share = 0.0
        self.oracle_mode = "mix"
        self.oracle_near: tuple[int, ...] = (NEAR_COMBOS,)
        self._bank = TableBank(mix, self._rng)
        # Its own rng, so the boards it imagines never touch the deals.
        self._runout_rng = random.Random(self._rng.random())
        # A curriculum, training only and off by default: this share of the hands is dealt a
        # dangerous river board (`danger_board`), and only their river decisions are trained on.
        # The earlier streets of such a hand would teach a false future (the flush comes too
        # often: suited hands and draws would look better than they are); on the river nothing
        # is left to come and every hole card is still as likely as at a real table given the
        # board, so a river decision of a rigged hand is a fair sample of a rare spot, only more
        # frequent. Its own rng, drawn only when it is on, so a run without it deals as before.
        self._danger_boards = danger_boards
        self._danger_texture = danger_texture
        self._danger_rng = random.Random(self._rng.random()) if danger_boards > 0 else None
        self.danger_hands = 0
        # One learner per seat index, shared by every table size: a learner holds
        # no per-table state, and its seat comes from the observation.
        self._learners = [
            RLAgentPlayer(
                f"s{seat}",
                f"RL{seat}",
                policy_fn=policy_fn,
                big_blind=mix.big_blind,
                starting_stack=mix.starting_stack,
                on_decision=self._record,
                deal_holes=lambda: self._bank.hole_cards,
                oracle=lambda: (self.oracle_share, self.oracle_mode, self.oracle_near),
                deal_runout=(lambda: self._bank.runout) if critic_runout else None,
            )
            for seat in range(mix.max_players)
        ]

    def set_pool(self, pool: OpponentPool | None) -> None:
        """Seat other opponents from the next table on: the tables already open keep theirs."""
        self._pool = pool

    def _record_style(self, learner_seats: set[int]) -> None:
        """Add what the learner's seats did in the hand just played to its style."""
        hand = self._bank.last_hand
        if hand is None:
            return
        dealt = list(hand.starting_stacks)
        counts = analyse_hand(
            hand.actions,
            dealt=dealt,
            button_seat=hand.button_seat,
            board_cards=len(hand.community_cards),
            player_ids={seat: f"s{seat}" for seat in dealt},
        )
        by_size = self._style_by_group[size_group(len(dealt))]
        for seat in learner_seats:
            if seat in hand.starting_stacks:
                self._style.add(STYLE_PLAYER, counts[f"s{seat}"])
                by_size.add(STYLE_PLAYER, counts[f"s{seat}"])

    @property
    def style_hands(self) -> int:
        """Learner-seat hands behind `style_rates` (it fills up to `STYLE_WINDOW`)."""
        return self._style.hands(STYLE_PLAYER)

    @property
    def style_rates(self) -> dict[str, tuple[int, int]]:
        """`(events, opportunities)` per statistic over the learner's recent hands:
        how the *model* plays, every seat it sat in pooled."""
        return self._style.rates(STYLE_PLAYER)

    @property
    def style_by_group(self) -> dict[str, tuple[int, dict[str, tuple[int, int]]]]:
        """`{group: (hands, rates)}` like `style_hands`/`style_rates`, one entry per group
        of table sizes the learner has played at (`style_log.SIZE_GROUPS`)."""
        return {
            group: (tracker.hands(STYLE_PLAYER), tracker.rates(STYLE_PLAYER))
            for group, tracker in self._style_by_group.items()
            if tracker.hands(STYLE_PLAYER)
        }

    def _record(self, record: DecisionRecord) -> None:
        self._pending.setdefault(record.seat, []).append(record)

    def _open_table(self, slot: int, num_players: int | None = None) -> _TableSession:
        """A new table for `slot`: a size (drawn, unless given), who sits at each seat, and
        blank statistics.

        At least one seat is always the learner, so a hand can never yield no training
        data; every other seat is a pool model with probability `opponent_probability`,
        else another copy of the learner. They stay for `table_hands` hands.
        """
        if num_players is None:
            num_players = self._mix.draw_size(self._rng)
        learner_seat = self._rng.randrange(num_players)
        occupants: list[Opponent | None] = []
        for seat in range(num_players):
            opponent = None
            if (
                seat != learner_seat
                and self._pool is not None
                and self._rng.random() < self._opponent_probability
            ):
                opponent = self._pool.sample(self._rng)
            occupants.append(opponent)
        self._bank.reset_stats(num_players, slot)
        proxies = self._bank.seats(num_players, slot)
        players: list[Player] = []
        for seat, (proxy, opponent) in enumerate(zip(proxies, occupants)):
            if opponent is None:
                players.append(self._learners[seat])
                continue
            # A style is drawn per seat and kept for the table's hands, so the statistics
            # the learner reads fill in over a player who stays the same.
            style = self._styles.draw(self._rng)
            self.opponent_seats += 1
            if style is None:
                players.append(opponent.factory(proxy.player_id, opponent.label, self._rng))
            else:
                self.styled_seats += 1
                players.append(opponent.factory(proxy.player_id, opponent.label, self._rng, style))
        return _TableSession(num_players, occupants, players, self._table_hands)

    def _seat(self, session: _TableSession, proxies: list[SeatProxy]) -> set[int]:
        """Put this table's players in their seats. Returns the seats the learner took."""
        learner_seats: set[int] = set()
        for seat, (proxy, opponent) in enumerate(zip(proxies, session.occupants)):
            proxy.inner = session.players[seat]
            if opponent is None:
                proxy.name = f"RL{seat}"
                learner_seats.add(seat)
            else:
                proxy.name = opponent.label
        return learner_seats

    def collect(
        self, num_hands: int, *, gamma: float = 1.0, lam: float = 0.95, workers: int = 1
    ) -> list[HandTrajectory]:
        """Play `num_hands` hands and return the learner's trajectories, advantages included.

        **With `workers` > 1 the hands are played by forked copies of this process**, whole
        tables at a time (`_play_in_copies`), and only the critic and the advantages are
        computed here, after, on all the hands together. A copy sees the weights this process
        holds at the moment of the fork (so nothing is synchronised) and shares its memory
        until it writes to it, which is why it costs a fraction of a second process; it exits
        when the tables are played. Three consequences: no table outlives an iteration (the
        tables of a serial run carry over), and a table is played alone and to its end, one
        after another in a copy, where the serial collector deals `concurrent_tables` of them
        in turn; at most `ceil(num_hands / table_hands)` copies have anything to do; and the
        streams are reseeded per table, so a fixed seed reproduces a run for whatever
        `workers`."""
        workers = min(workers, -(-num_hands // self._table_hands))
        if workers > 1:
            trajectories = self._play_in_copies(num_hands, workers)
        else:
            trajectories = self._play(num_hands, range(len(self._sessions)))
        self._fill_critic(trajectories)
        for trajectory in trajectories:
            trajectory.advantages, trajectory.returns = compute_gae(trajectory, gamma=gamma, lam=lam)
        return trajectories

    def _play(self, num_hands: int, slots: Sequence[int]) -> list[HandTrajectory]:
        """The hands themselves, on the tables in `slots`, taken in turn."""
        trajectories: list[HandTrajectory] = []
        for _ in range(num_hands):
            # Tables are played in turn, hand by hand; one that has used up its hands
            # is replaced by a new table with new opponents and blank statistics.
            slot = slots[self._turn % len(slots)]
            self._turn += 1
            session = self._sessions[slot]
            if session is None or session.hands_left <= 0:
                session = self._sessions[slot] = self._open_table(slot)
            trajectories.extend(self._play_hand(slot, session))
        return trajectories

    def _play_hand(self, slot: int, session: _TableSession) -> list[HandTrajectory]:
        """One hand at the table in `slot`: the trajectory of every learner seat that acted."""
        session.hands_left -= 1
        num_players = session.num_players
        proxies = self._bank.seats(num_players, slot)
        learner_seats = self._seat(session, proxies)
        self._pending = {}
        rigged = self._danger_rng is not None and self._danger_rng.random() < self._danger_boards
        if rigged:
            self._bank.arrange_next(danger_board(self._danger_rng, num_players, self._danger_texture))
            self.danger_hands += 1
        before, after = self._bank.play_hand(num_players, slot)
        self._record_style(learner_seats)
        expected = (
            expected_deltas(self._bank.last_hand, self._runout_rng, self._allin_runouts)
            if self._pending and self._bank.last_hand is not None
            else None
        )

        trajectories: list[HandTrajectory] = []
        for seat, decisions in self._pending.items():
            if rigged:
                decisions = [d for d in decisions if street_label(d.features) == "river"]
                if not decisions:
                    continue
            reward = (after[seat] - before[seat]) / self._mix.big_blind
            trained = expected[seat] / self._mix.big_blind if expected is not None else reward
            decisions[-1].reward = trained * self._reward_scale
            others = [stack for other, stack in enumerate(before) if other != seat]
            trajectories.append(HandTrajectory(
                seat=seat,
                player_id=proxies[seat].player_id,
                decisions=decisions,
                reward=reward,
                num_players=num_players,
                effective_stack_bb=min(before[seat], max(others)) / self._mix.big_blind,
            ))
        return trajectories

    def _play_in_copies(self, num_hands: int, workers: int) -> list[HandTrajectory]:
        """`num_hands` hands as whole tables, played by `workers` forked copies.

        The parent draws the tables up front -- a size and a seed each, `table_hands` hands
        apiece, the last one shorter -- and the copies take them off a shared counter, the
        biggest first. Tables are the unit, not hands or a fixed share per copy, because a
        hand costs about as many seats as the table has: a copy that drew two nine-handed
        tables would take four times as long as one that drew two heads-up ones, and the
        iteration waits for the slowest. Every table is played to its end, so the sizes of
        the hands played are the sizes drawn, whichever copy gets which."""
        context = multiprocessing.get_context("fork")
        sizes: list[int] = []
        for _ in range(-(-num_hands // self._table_hands)):
            sizes.append(self._mix.draw_size(self._rng))
        hands = [self._table_hands] * len(sizes)
        hands[-1] = num_hands - self._table_hands * (len(sizes) - 1)
        seeds = [self._rng.getrandbits(62) for _ in sizes]
        order = sorted(range(len(sizes)), key=lambda job: -sizes[job] * hands[job])
        workers = min(workers, len(sizes))

        taken = context.Value("i", 0)
        running = []
        for _ in range(workers):
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(
                target=self._play_tables_in_a_copy,
                args=(sender, taken, order, sizes, hands, seeds),
            )
            process.start()
            sender.close()  # the copy holds the other end; EOF here means it died
            running.append((process, receiver))

        by_table: dict[int, list[HandTrajectory]] = {}
        failure: str | None = None
        for process, receiver in running:
            try:
                kind, payload = receiver.recv()
            except EOFError:
                kind, payload = "error", "the copy exited without sending its hands"
            process.join()
            if kind == "error":
                failure = failure or payload
                continue
            played, pooled, by_group, opponent_seats, styled_seats = payload
            by_table.update(played)
            for hand in pooled:
                self._style.add(STYLE_PLAYER, hand)
            for group, group_hands in by_group.items():
                for hand in group_hands:
                    self._style_by_group[group].add(STYLE_PLAYER, hand)
            self.opponent_seats += opponent_seats
            self.styled_seats += styled_seats
        if failure is not None:
            raise RuntimeError(f"a forked collector failed:\n{failure}")
        # In the order the tables were drawn, so which copy played which does not show.
        return [trajectory for table in sorted(by_table) for trajectory in by_table[table]]

    def _play_tables_in_a_copy(self, sender, taken, order, sizes, hands, seeds) -> None:
        """Runs in the forked copy: take tables off the counter until none is left, play
        each from its own seed, and send back what the parent has to keep.

        Nothing is written to the parent's memory from here -- the copy's own changes
        (trackers, counters) die with it -- so the style counts and the seat counters are
        sent explicitly, as only what this copy added."""
        try:
            self._style = StatsTracker(window=STYLE_WINDOW)
            self._style_by_group = {
                group: StatsTracker(window=STYLE_WINDOW) for group in self._style_by_group
            }
            self.opponent_seats = 0
            self.styled_seats = 0
            played: dict[int, list[HandTrajectory]] = {}
            while True:
                with taken.get_lock():
                    position = taken.value
                    taken.value += 1
                if position >= len(order):
                    break
                job = order[position]
                # A new bank and new streams for every table: its content then depends on
                # its seed alone, not on the tables this copy happened to play before.
                self._bank = TableBank(self._mix, self._rng)
                self._bank.reseed(seeds[job])
                self._runout_rng.seed(self._rng.random())
                if self._danger_rng is not None:
                    self._danger_rng.seed(self._rng.random())
                if self._child_setup is not None:
                    self._child_setup(seeds[job])
                session = self._open_table(0, sizes[job])
                trajectories: list[HandTrajectory] = []
                for _ in range(hands[job]):
                    trajectories.extend(self._play_hand(0, session))
                played[job] = trajectories
            sender.send((
                "ok",
                (
                    played,
                    self._style.recent(STYLE_PLAYER),
                    {g: t.recent(STYLE_PLAYER) for g, t in self._style_by_group.items()},
                    self.opponent_seats,
                    self.styled_seats,
                ),
            ))
        except BaseException:  # noqa: BLE001 - reported to the parent, which raises
            sender.send(("error", traceback.format_exc()))
        finally:
            sender.close()

    def _fill_critic(self, trajectories: list[HandTrajectory]) -> None:
        """Give every decision what the critic reads and the value it makes of it.

        Done for all the hands together, after they are played, so the callables run on
        large batches instead of a few decisions at a time; the policy's own value, which
        the model does not compute while playing, is replaced by the critic's."""
        decisions = [decision for trajectory in trajectories for decision in trajectory.decisions]
        for start in range(0, len(decisions), CRITIC_CHUNK):
            chunk = decisions[start : start + CRITIC_CHUNK]
            views = []
            for decision in chunk:
                if decision.critic_view is None:
                    raise ValueError("a decision reached the critic without the cards it needs")
                views.append(decision.critic_view)
            extras = self._critic.equity(views)
            values = self._critic.value([decision.features for decision in chunk], extras)
            for decision, extra, value in zip(chunk, extras, values, strict=True):
                decision.critic_extra = extra
                decision.value = value
