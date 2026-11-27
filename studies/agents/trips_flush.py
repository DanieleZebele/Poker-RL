"""Trips on a board with four cards of one suit: what the best models do, and whether it is right.

    OMP_NUM_THREADS=1 PYTHONPATH=src:studies/agents python studies/agents/trips_flush.py collect \
        --models 5 --hands 100000 --jobs 44 --out checkpoints/studies/trips_flush
    PYTHONPATH=src:studies/agents python studies/agents/trips_flush.py report --out checkpoints/studies/trips_flush

Self-play of the `--models` best-rated models at the training mixture (table sizes and stacks from
`config.toml`'s `[game]`, opponent statistics and memory on, sessions of `--session-hands`), every seat a
model drawn among them for the session. Kept: every turn and river decision of a player whose hand is
three of a kind made with its own cards (a set, a pocket pair matching a board card, or trips, one card
matching a pair on the board), with the board's largest suit count: 4 (the case studied; on the river
exactly 4, five is the board's own flush), 3, or 2 and less (the references).

For each decision: the model's whole distribution over the 11 bins (exact softmax, no sampling), the
action it took, the situation (first to speak or checked to, facing a bet and its size, opponents still
in, effective stack), the truth (every hole card is known in self-play: whether an opponent still in
already beats the trips, the bettor's hand, the hero's share of the pot against the hands still in --
exact on the river, over every river card on the turn) and the chips it ended the hand with. For the
four-suited boards also the **counterfactual**: the same decision asked again with the board's suits
changed so that no flush is possible (ranks, hole cards, history and statistics unchanged), so the
difference is what the four suited cards alone do to the model.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pokerlab.cards.card import Card, Rank, Suit
from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.state import PlayerStatus, Street
from pokerlab.evaluator.evaluator import HandCategory, evaluate
from pokerlab.players.base import Observation, Player

DECK = [Card(rank, suit) for suit in Suit for rank in Rank]
STREETS = {Street.TURN: "turn", Street.RIVER: "river"}
AGGRESSIVE = (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN)
CATEGORY_SHORT = {
    HandCategory.HIGH_CARD: "niente", HandCategory.PAIR: "coppia", HandCategory.TWO_PAIR: "doppia",
    HandCategory.THREE_OF_A_KIND: "tris", HandCategory.STRAIGHT: "scala", HandCategory.FLUSH: "colore",
    HandCategory.FULL_HOUSE: "full", HandCategory.FOUR_OF_A_KIND: "poker", HandCategory.STRAIGHT_FLUSH: "sc.colore",
}


# ---- pure parts: the cards ----------------------------------------------------------------------


def max_suit(board: Sequence[Card]) -> int:
    return max(Counter(card.suit for card in board).values())


def trips_kind(hole: Sequence[Card], board: Sequence[Card]) -> str | None:
    """'set' or 'trips' when the best hand is three of a kind made with the player's own cards."""
    if evaluate([*hole, *board]).category != HandCategory.THREE_OF_A_KIND:
        return None
    on_board = Counter(card.rank for card in board)
    if hole[0].rank == hole[1].rank and on_board[hole[0].rank] == 1:
        return "set"
    if any(on_board[card.rank] == 2 for card in hole):
        return "trips"
    return None  # three of a kind on the board itself


def might_be_trips(hole: Sequence[Card], board: Sequence[Card]) -> bool:
    """A cheap filter before the evaluator: a hole rank on the board at all."""
    ranks = {card.rank for card in board}
    return hole[0].rank in ranks or hole[1].rank in ranks


def recolour(hole: Sequence[Card], board: Sequence[Card], rng: random.Random) -> list[Card] | None:
    """The same board ranks with suits such that no suit appears more than twice, changing as few
    cards as possible (ties broken at random), no card repeated and none equal to a hole card."""
    suits = list(Suit)
    best: list[list[Card]] = []
    best_changes = None
    for assignment in itertools.product(suits, repeat=len(board)):
        if max(Counter(assignment).values()) > 2:
            continue
        cards = [Card(card.rank, suit) for card, suit in zip(board, assignment, strict=True)]
        if len(set(cards)) < len(cards) or any(card in hole for card in cards):
            continue
        changes = sum(1 for a, b in zip(cards, board, strict=True) if a != b)
        if best_changes is None or changes < best_changes:
            best, best_changes = [cards], changes
        elif changes == best_changes:
            best.append(cards)
    return rng.choice(best) if best else None


def share_against(hole: Sequence[Card], board: Sequence[Card], others: Sequence[Sequence[Card]],
                  dead: Sequence[Card]) -> float:
    """The hero's share of the pot against the hands still in: exact on a full board, the mean over
    every possible river card (none of the `dead` ones) on the turn."""
    if len(board) == 5:
        mine = evaluate([*hole, *board])
        theirs = [evaluate([*h, *board]) for h in others]
        best = max(theirs)
        if mine > best:
            return 1.0
        if mine < best:
            return 0.0
        return 1.0 / (1 + sum(1 for t in theirs if t == mine))
    rest = [card for card in DECK if card not in dead]
    return sum(share_against(hole, [*board, card], others, dead) for card in rest) / len(rest)


# ---- pure parts: the situation --------------------------------------------------------------


def live_opponents(observation: Observation) -> list[int]:
    return [s.seat for s in observation.seats if s.seat != observation.my_seat
            and s.status in (PlayerStatus.ACTIVE, PlayerStatus.ALL_IN)]


def last_aggressor(observation: Observation) -> int | None:
    """The seat that made the bet the hero now faces (the last bet/raise/shove of the street)."""
    seat = None
    for record in observation.action_history:
        if record.street == observation.street and record.action_type in AGGRESSIVE:
            seat = record.seat
    return seat


def aggressive_this_street(observation: Observation) -> int:
    return sum(1 for r in observation.action_history
               if r.street == observation.street and r.action_type in AGGRESSIVE)


def actions_earlier(observation: Observation, seat: int) -> str:
    """How the hero got here: did it bet or raise on an earlier street (the aggressor), call, or neither."""
    out = []
    for street in (Street.FLOP, Street.TURN):
        if street == observation.street:
            break
        mine = [r.action_type for r in observation.action_history if r.street == street and r.seat == seat]
        out.append("A" if any(a in AGGRESSIVE for a in mine) else "c" if ActionType.CALL in mine else "x")
    return "".join(out)


def bucket_of(index: int) -> str:
    if index == 0:
        return "fold"
    if index == 1:
        return "check/call"
    if index == 10:
        return "all-in"
    return "raise"


# ---- collecting (torch, imported lazily) -------------------------------------------------------


class _Watcher(Player):
    """Plays through `inner`; at the decisions studied, keeps the distribution and the truth."""

    def __init__(self, inner, label: str, bank, kept: list, pending: list, big_blind: int,
                 rng: random.Random, control_rate: float) -> None:
        super().__init__(inner.player_id, inner.name)
        self.inner, self.label, self.bank = inner, label, bank
        self.kept, self.pending, self.big_blind = kept, pending, big_blind
        self.rng, self.control_rate = rng, control_rate

    def act(self, observation: Observation, legal_actions):
        record = self._study(observation, legal_actions)
        action = self.inner.act(observation, legal_actions)
        if record is not None:
            record["action"] = _action_kind(action)
            record["action_to"] = action.amount / self.big_blind if action.amount else 0.0
            self.kept.append(record)
            self.pending.append((record, observation.my_seat, observation.my_stack))
        return action

    def _study(self, observation: Observation, legal_actions) -> dict | None:
        street = STREETS.get(observation.street)
        if street is None:
            return None
        hole, board = observation.hole_cards, list(observation.community_cards)
        if not might_be_trips(hole, board):
            return None
        kind = trips_kind(hole, board)
        if kind is None:
            return None
        suited = max_suit(board)
        if suited == 5:
            return None
        group = "4" if suited == 4 else "3" if suited == 3 else "0-2"
        if group != "4" and self.rng.random() >= self.control_rate:
            return None
        bb = self.big_blind
        me = observation.my_seat
        opponents = live_opponents(observation)
        holes = self.bank.hole_cards
        to_call = observation.current_bet_to_match - observation.my_current_bet
        probabilities = self.inner.action_probabilities(observation, legal_actions)
        record = {
            "model": self.label, "street": street, "group": group, "kind": kind,
            "board": [str(c) for c in board], "hole": [str(c) for c in hole],
            "board_paired": len({c.rank for c in board}) < len(board),
            "players": len(observation.seats), "opponents": len(opponents),
            "facing": to_call > 0, "to_call_bb": to_call / bb, "pot_bb": observation.pot_size / bb,
            "my_stack_bb": observation.my_stack / bb,
            "eff_bb": min(observation.my_stack + observation.my_current_bet,
                          max((s.stack + s.current_bet for s in observation.seats if s.seat in opponents),
                              default=0)) / bb,
            "raises_street": aggressive_this_street(observation),
            "line": actions_earlier(observation, me),
            "probabilities": probabilities,
        }
        # The truth: every hand still in.
        others = [holes[s] for s in opponents]
        dead = [card for h in holes.values() for card in h] + board
        mine = evaluate([*hole, *board])
        cats = [evaluate([*h, *board]) for h in others]
        record["beaten_now"] = any(c > mine for c in cats)
        record["opp_flush_now"] = any(c.category >= HandCategory.FLUSH and c > mine for c in cats)
        record["opp_best"] = CATEGORY_SHORT[max(cats).category] if cats else None
        record["share"] = share_against(hole, board, others, dead) if others else 1.0
        aggressor = last_aggressor(observation) if to_call > 0 else None
        if aggressor is not None and aggressor in holes:
            theirs = evaluate([*holes[aggressor], *board])
            record["bettor_hand"] = CATEGORY_SHORT[theirs.category]
            record["bettor_beats"] = theirs > mine
            flush_suit = Counter(card.suit for card in board).most_common(1)[0][0]
            record["bettor_suited_card"] = any(card.suit == flush_suit for card in holes[aggressor])
        if group == "4" and probabilities is not None:
            new_board = recolour(hole, board, self.rng)
            if new_board is not None:
                changed = _with_board(observation, new_board)
                record["cf_board"] = [str(c) for c in new_board]
                record["cf_probabilities"] = self.inner.action_probabilities(changed, legal_actions)
        return record


def _with_board(observation: Observation, board: Sequence[Card]) -> Observation:
    from dataclasses import replace

    return replace(observation, community_cards=tuple(board))


def _action_kind(action: Action) -> str:
    return action.action_type.value


@dataclass(frozen=True)
class CollectJob:
    seed: int
    hands: int
    models: tuple[tuple[str, str], ...]  # (label, path)
    weights: tuple[float, ...]
    stack_min_bb: float
    stack_max_bb: float
    small_blind: int
    big_blind: int
    session_hands: int
    control_rate: float
    out: str


def collect_job(job: CollectJob) -> tuple[int, int, float]:
    import torch

    from pokerlab.players.rl_agent import RLAgentPlayer
    from pokerlab.rl.policy import make_policy_fn
    from pokerlab.rl.ppo import build_model_from_checkpoint
    from pokerlab.rl.rollout import TableBank
    from pokerlab.rl.table_mix import TableMix

    torch.set_num_threads(1)
    torch.manual_seed(job.seed)
    policies = []
    for label, path in job.models:
        model, _checkpoint = build_model_from_checkpoint(path)
        model.eval()
        policies.append((label, make_policy_fn(model)))
    mix = TableMix(weights=job.weights, stack_min_bb=job.stack_min_bb, stack_max_bb=job.stack_max_bb,
                   small_blind=job.small_blind, big_blind=job.big_blind)
    rng = random.Random(job.seed)
    bank = TableBank(mix, random.Random(rng.random()))
    kept: list[dict] = []
    played = 0
    start = time.time()
    while played < job.hands:
        size = mix.draw_size(rng)
        pending: list = []
        for proxy in bank.seats(size):
            label, policy = rng.choice(policies)
            inner = RLAgentPlayer(proxy.player_id, proxy.name, policy_fn=policy,
                                  big_blind=mix.big_blind, starting_stack=mix.starting_stack)
            proxy.inner = _Watcher(inner, label, bank, kept, pending, mix.big_blind, rng, job.control_rate)
        bank.reset_stats(size)
        for _ in range(min(job.session_hands, job.hands - played)):
            _before, after = bank.play_hand(size)
            played += 1
            for record, seat, stack in pending:
                record["result_bb"] = (after[seat] - stack) / mix.big_blind
            pending.clear()
    with gzip.open(job.out, "wt") as handle:
        for record in kept:
            handle.write(json.dumps(record) + "\n")
    return played, len(kept), time.time() - start


def collect(args) -> None:
    from duel_power import resolve_model

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    models = []
    for rank in range(1, args.models + 1):
        label, path, rating = resolve_model(f"#{rank}", global_dir=Path("checkpoints/global"), root=Path("checkpoints"))
        models.append((label, str(path)))
        print(f"#{rank} {label} {rating:.1f}", file=sys.stderr)
    (out / "models.json").write_text(json.dumps(models, indent=1))
    rng = random.Random(args.seed)
    per_job = args.hands // args.jobs
    jobs = [CollectJob(rng.randrange(2**31), per_job, tuple(models), tuple(args.table_weights), args.stack_min_bb,
                       args.stack_max_bb, args.sb, args.bb, args.session_hands, args.control_rate,
                       str(out / "raw" / f"part-{args.seed}-{i:03d}.jsonl.gz"))
            for i in range(args.jobs)]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        total_hands = total_kept = 0
        for played, kept, seconds in executor.map(collect_job, jobs):
            total_hands += played
            total_kept += kept
            print(f"  job: {played} mani, {kept} decisioni, {seconds:.0f} s", file=sys.stderr, flush=True)
    print(f"{total_hands:,} mani, {total_kept:,} decisioni", file=sys.stderr)


# ---- the report -------------------------------------------------------------------------------


def load(out: Path) -> list[dict]:
    rows = []
    for part in sorted((out / "raw").glob("*.jsonl.gz")):
        with gzip.open(part, "rt") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def call_is_allin(row: dict) -> bool:
    """The call already puts the whole stack in: the all-in bin is then the same action as the call."""
    return row["facing"] and row["to_call_bb"] >= row["my_stack_bb"] - 1e-9


def mass(row: dict, key: str = "probabilities") -> tuple[float, float, float, float]:
    """fold, check/call, raise (any size short of all-in), all-in -- where the call is itself all-in,
    the all-in bin is counted as the call."""
    p = row[key]
    if call_is_allin(row):
        return p[0], p[1] + p[10], sum(p[2:10]), 0.0
    return p[0], p[1], sum(p[2:10]), p[10]


def choice_of(row: dict) -> str:
    """The action taken, in the three choices: fold, call (check or call), raise (bet, raise or a shove that raises)."""
    action = row["action"]
    if action == "fold":
        return "fold"
    if action in ("check", "call") or (action == "all_in" and call_is_allin(row)):
        return "call"
    return "raise"


def choice_probability(row: dict, choice: str) -> float:
    fold, call, raise_, allin = mass(row)
    return {"fold": fold, "call": call, "raise": raise_ + allin}[choice]


def off_policy_value(rows: Sequence[dict], choice: str) -> tuple[float, float, float]:
    """What always taking `choice` would have won from here, in bb: the results of the decisions that
    took it, weighed by one over the probability the model gave it (the action was drawn from that
    probability, so this is unbiased; self-normalised). Returns the value, its standard error and the
    effective number of decisions behind it."""
    weights, results = [], []
    for row in rows:
        if choice_of(row) != choice:
            continue
        p = choice_probability(row, choice)
        if p < 0.02:
            continue  # a weight above 50 is noise, not evidence
        weights.append(1.0 / p)
        results.append(row["result_bb"])
    total = sum(weights)
    if not weights:
        return float("nan"), float("nan"), 0.0
    value = sum(w * r for w, r in zip(weights, results, strict=True)) / total
    error = (sum(w * w * (r - value) ** 2 for w, r in zip(weights, results, strict=True))) ** 0.5 / total
    return value, error, total * total / sum(w * w for w in weights)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


GROUP_NAMES = {"4": "4 a colore", "3": "3 a colore", "0-2": "max 2 per seme"}


def size_bucket(row: dict) -> str:
    before = row["pot_bb"] - row["to_call_bb"]
    ratio = row["to_call_bb"] / before if before > 0 else 9.0
    if ratio <= 0.5:
        return "<= 1/2 piatto"
    if ratio <= 1.0:
        return "1/2 - 1 piatto"
    return "> 1 piatto"


def call_ev(row: dict) -> float:
    """What calling wins over folding, in bb, on the river heads-up: the share of the final pot
    minus the call (the opponent's cards are known, so the share is the real one)."""
    call = min(row["to_call_bb"], row["my_stack_bb"])
    return row["share"] * (row["pot_bb"] + call) - call


def table_rows(rows: Sequence[dict], key, *, cf: bool, min_count: int) -> list[str]:
    groups: dict = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    out = []
    for name in sorted(groups, key=str):
        at = groups[name]
        if len(at) < min_count:
            continue
        m = [mass(r) for r in at]
        line = (f"  {name!s:48}{len(at):7d} |" + "".join(f"{mean(x[i] for x in m):9.1%}" for i in range(4)))
        if cf:
            with_cf = [r for r in at if r.get("cf_probabilities")]
            if with_cf:
                c = [mass(r, "cf_probabilities") for r in with_cf]
                real = [mass(r) for r in with_cf]
                line += " |" + "".join(f"{mean(x[i] for x in c):9.1%}" for i in range(4))
                line += " |" + "".join(f"{mean(a[i] - b[i] for a, b in zip(real, c, strict=True)):+9.1%}"
                                       for i in range(4))
        out.append(line)
    return out


def header(cf: bool) -> str:
    line = f"  {'':48}{'n':>7} |{'fold':>9}{'chk/call':>9}{'rilancia':>9}{'all-in':>9}"
    if cf:
        line += f" |{'fold':>9}{'chk/call':>9}{'rilancia':>9}{'all-in':>9} |{'d fold':>9}{'d call':>9}{'d rilan':>9}{'d allin':>9}"
    return line


def report(out: Path, *, min_eff: float, min_count: int) -> list[str]:
    rows = load(out)
    models = json.loads((out / "models.json").read_text())
    short = {label: f"#{i}" for i, (label, _path) in enumerate(models, 1)}
    lines = [f"=== Tris su board con 4 carte dello stesso colore: i {len(models)} modelli migliori in self-play ===",
             "modelli: " + ", ".join(f"{short[label]} {label}" for label, _ in models),
             (f"{len(rows):,} decisioni con un tris (set o tris con una carta) al turn o al river; i riferimenti "
              "(board con 3 o meno dello stesso seme) sono un campione del 10%."),
             "le percentuali sono la probabilita' media che il modello da' all'azione (softmax esatta, non l'azione estratta).",
             f"salvo dove detto, solo decisioni con stack effettivo >= {min_eff:g} bb."]
    deep = [r for r in rows if r["eff_bb"] >= min_eff]
    four = [r for r in deep if r["group"] == "4"]
    lines += ["", "n per gruppo (tutti gli stack): " + ", ".join(
        f"{GROUP_NAMES[g]} {s}: {sum(1 for r in rows if r['group'] == g and r['street'] == s):,}"
        for g in ("4", "3", "0-2") for s in ("turn", "river"))]

    def section(title: str) -> None:
        lines.extend(["", f"--- {title} ---"])

    section("1. COSA FA: per strada, situazione e board (a destra: le stesse decisioni con il board ricolorato, senza colore possibile)")
    lines.append(header(True))
    for street in ("turn", "river"):
        for facing in (False, True):
            situation = "contro puntata" if facing else "puo' puntare (check a lui)"
            at = [r for r in deep if r["street"] == street and r["facing"] == facing]
            lines += table_rows(at, lambda r, s=street, t=situation: f"{s} {t}: {GROUP_NAMES[r['group']]}",
                                cf=True, min_count=min_count)
        lines.append("")

    section("2. CONTRO UNA PUNTATA, per dimensione della puntata e numero di avversari (solo 4 a colore)")
    lines.append(header(True))
    for street in ("turn", "river"):
        at = [r for r in four if r["street"] == street and r["facing"]]
        lines += table_rows(at, lambda r, s=street: f"{s} {size_bucket(r)}", cf=True, min_count=min_count)
        lines += table_rows(at, lambda r, s=street: f"{s} {'heads-up' if r['opponents'] == 1 else 'multiway'}",
                            cf=True, min_count=min_count)
        lines += table_rows(at, lambda r, s=street: f"{s} rilanci nella strada: {min(r['raises_street'], 3)}",
                            cf=True, min_count=min_count)
        lines.append("")

    section("3. QUANTO E' FORTE CHI PUNTA (4 a colore; le carte vere, note in self-play)")
    for street in ("turn", "river"):
        at = [r for r in four if r["street"] == street and r["facing"] and r.get("bettor_hand")]
        if len(at) < min_count:
            continue
        hands = Counter(r["bettor_hand"] for r in at)
        lines.append(f"  {street}: {len(at)} puntate; la mano di chi punta: " + ", ".join(
            f"{h} {n / len(at):.0%}" for h, n in hands.most_common()))
        for name, sub in (("1 puntata", [r for r in at if r["raises_street"] == 1]),
                          ("rilancio o piu'", [r for r in at if r["raises_street"] >= 2])):
            if len(sub) >= min_count:
                lines.append(f"    {name:16} n {len(sub):5d}: chi punta batte il tris {mean(r['bettor_beats'] for r in sub):.0%}, "
                             f"ha una carta del seme {mean(r['bettor_suited_card'] for r in sub):.0%}")
        for bucket in ("<= 1/2 piatto", "1/2 - 1 piatto", "> 1 piatto"):
            sub = [r for r in at if size_bucket(r) == bucket]
            if len(sub) >= min_count:
                lines.append(f"    {bucket:16} n {len(sub):5d}: chi punta batte il tris {mean(r['bettor_beats'] for r in sub):.0%}")
    for street in ("turn", "river"):
        at = [r for r in four if r["street"] == street and not r["facing"]]
        if len(at) >= min_count:
            lines.append(f"  {street}, check a lui o primo: un avversario ancora in mano lo batte gia' "
                         f"{mean(r['beaten_now'] for r in at):.0%} (heads-up "
                         f"{mean(r['beaten_now'] for r in at if r['opponents'] == 1):.0%}, multiway "
                         f"{mean(r['beaten_now'] for r in at if r['opponents'] > 1):.0%})")
    ref = [r for r in deep if r["group"] == "0-2" and r["facing"] and r.get("bettor_hand")]
    if ref:
        lines.append(f"  riferimento (max 2 per seme), contro puntata: chi punta batte il tris {mean(r['bettor_beats'] for r in ref):.0%}")

    section("4. E' GIUSTO? River heads-up contro puntata (4 a colore): EV del call contro il fold, con le carte vere")
    lines.append("  EV call = quota vera del piatto finale - il call (bb). 'modello' = (1 - P fold) x EV call (un rilancio contato come call).")
    lines.append(f"  {'':24}{'n':>6}{'P fold':>9}{'EV sempre call':>16}{'EV modello':>12}{'EV migliore dei due':>21}{'call +EV':>10}{'fold quando +EV':>17}")
    river_hu = [r for r in four if r["street"] == "river" and r["facing"] and r["opponents"] == 1]
    for name, sub in [("tutte", river_hu)] + [(b, [r for r in river_hu if size_bucket(r) == b])
                                              for b in ("<= 1/2 piatto", "1/2 - 1 piatto", "> 1 piatto")] + \
            [("set", [r for r in river_hu if r["kind"] == "set"]), ("tris (una carta)", [r for r in river_hu if r["kind"] == "trips"])]:
        if len(sub) < min_count:
            continue
        evs = [call_ev(r) for r in sub]
        folds = [r["probabilities"][0] for r in sub]
        model_ev = mean((1 - f) * e for f, e in zip(folds, evs, strict=True))
        positive = [f for f, e in zip(folds, evs, strict=True) if e > 0]
        lines.append(f"  {name:24}{len(sub):6d}{mean(folds):9.1%}{mean(evs):+16.2f}{model_ev:+12.2f}"
                     f"{max(mean(evs), 0.0):+21.2f}{len(positive) / len(sub):10.0%}{mean(positive):17.1%}")
    lines.append("  riferimento, stessi numeri sui board con max 2 per seme:")
    ref_hu = [r for r in deep if r["group"] == "0-2" and r["street"] == "river" and r["facing"] and r["opponents"] == 1]
    if len(ref_hu) >= min_count:
        evs = [call_ev(r) for r in ref_hu]
        folds = [r["probabilities"][0] for r in ref_hu]
        lines.append(f"  {'tutte':24}{len(ref_hu):6d}{mean(folds):9.1%}{mean(evs):+16.2f}"
                     f"{mean((1 - f) * e for f, e in zip(folds, evs, strict=True)):+12.2f}"
                     f"{max(mean(evs), 0.0):+21.2f}{mean(e > 0 for e in evs):10.0%}")
    lines.append("")
    lines.append("  turn contro puntata (4 a colore): equity vera contro le mani in gioco e quella che serve per il call")
    for name, sub in (("tutte", [r for r in four if r["street"] == "turn" and r["facing"]]),):
        if len(sub) >= min_count:
            need = [min(r["to_call_bb"], r["my_stack_bb"]) / (r["pot_bb"] + min(r["to_call_bb"], r["my_stack_bb"])) for r in sub]
            lines.append(f"  {name}: n {len(sub)}, equity vera media {mean(r['share'] for r in sub):.0%}, "
                         f"quella che serve (pot odds) {mean(need):.0%}, equity sopra le pot odds {mean(r['share'] > n for r, n in zip(sub, need, strict=True)):.0%}, "
                         f"P fold {mean(r['probabilities'][0] for r in sub):.1%}")

    lines.append("")
    lines.append("  per modello (river heads-up contro puntata, 4 a colore):")
    for label, _path in models:
        sub = [r for r in river_hu if r["model"] == label]
        if len(sub) >= min_count:
            evs = [call_ev(r) for r in sub]
            folds = [r["probabilities"][0] for r in sub]
            positive = [f for f, e in zip(folds, evs, strict=True) if e > 0]
            negative = [f for f, e in zip(folds, evs, strict=True) if e <= 0]
            lines.append(f"  {short[label]:24}{len(sub):6d}{mean(folds):9.1%}{mean(evs):+16.2f}"
                         f"{mean((1 - f) * e for f, e in zip(folds, evs, strict=True)):+12.2f}"
                         f"{max(mean(evs), 0.0):+21.2f}{len(positive) / len(sub):10.0%}{mean(positive):17.1%}"
                         f"   fold quando -EV {mean(negative):.1%}")

    section("4b. QUANTO VALE OGNI SCELTA: i risultati veri delle mani, da qui alla fine (bb), stima off-policy")
    lines.append("  'sempre X' = quanto avrebbe vinto prendendo sempre X in queste decisioni (le decisioni che l'hanno presa,")
    lines.append("  pesate per 1 / la probabilita' che il modello le dava); 'modello' = la media di quello che ha fatto davvero.")
    lines.append("  il fold vale 0 per costruzione. Tra parentesi l'errore standard. Piatto medio per scala.")
    for street in ("turn", "river"):
        for facing, choices in ((True, ("fold", "call", "raise")), (False, ("call", "raise"))):
            for hu in (True, False):
                for group in ("4", "0-2"):
                    sub = [r for r in deep if r["street"] == street and r["facing"] == facing and r["group"] == group
                           and (r["opponents"] == 1) == hu]
                    if len(sub) < min_count:
                        continue
                    name = (f"{street} {'contro puntata' if facing else 'puo puntare'} {'HU' if hu else 'multi'} "
                            f"{GROUP_NAMES[group]}")
                    parts = []
                    for choice in choices:
                        label = {"fold": "fold", "call": "call" if facing else "check", "raise": "rilancia" if facing else "punta"}[choice]
                        if choice == "fold":
                            parts.append("fold +0.0")
                            continue
                        value, error, _n = off_policy_value(sub, choice)
                        parts.append(f"{label} {value:+.1f} ({error:.1f})")
                    lines.append(f"  {name:44} n {len(sub):5d} piatto {mean(r['pot_bb'] for r in sub):5.1f} | "
                                 + ", ".join(parts) + f" | modello {mean(r['result_bb'] for r in sub):+.1f}")
        lines.append("")

    section("5. QUANDO PUO' PUNTARE (4 a colore): quanto e come")
    for street in ("turn", "river"):
        at = [r for r in four if r["street"] == street and not r["facing"]]
        if len(at) < min_count:
            continue
        small = mean(sum(r["probabilities"][2:6]) for r in at)
        big = mean(sum(r["probabilities"][6:11]) for r in at)
        cf_at = [r for r in at if r.get("cf_probabilities")]
        cf_small = mean(sum(r["cf_probabilities"][2:6]) for r in cf_at)
        cf_big = mean(sum(r["cf_probabilities"][6:11]) for r in cf_at)
        lines.append(f"  {street}: n {len(at)}; punta piccolo (fino a 1/2 piatto) {small:.0%}, grande (3/4 o piu', all-in) {big:.0%}"
                     f" | ricolorato: piccolo {cf_small:.0%}, grande {cf_big:.0%}")
        for name, sub in (("heads-up", [r for r in at if r["opponents"] == 1]), ("multiway", [r for r in at if r["opponents"] > 1])):
            if len(sub) >= min_count:
                lines.append(f"    {name:9} n {len(sub):5d}: punta {mean(1 - sum(r['probabilities'][:2]) for r in sub):.0%}; "
                             f"esito medio da qui: punta {mean(r['result_bb'] for r in sub if r['action'] in ('bet', 'raise', 'all_in')):+.1f} bb, "
                             f"check {mean(r['result_bb'] for r in sub if r['action'] == 'check'):+.1f} bb; "
                             f"gia' battuto {mean(r['beaten_now'] for r in sub):.0%}")

    section("6. SET CONTRO TRIS CON UNA CARTA, BOARD APPAIATO (4 a colore)")
    lines.append(header(True))
    for street in ("turn", "river"):
        for facing in (False, True):
            at = [r for r in four if r["street"] == street and r["facing"] == facing]
            lines += table_rows(at, lambda r, s=street, f=facing: f"{s} {'contro' if f else 'puo puntare'} {r['kind']}"
                                + (" board appaiato" if r["board_paired"] else ""), cf=True, min_count=min_count)

    section("7. PER MODELLO (4 a colore)")
    lines.append(header(True))
    for street in ("turn", "river"):
        for facing in (False, True):
            at = [r for r in four if r["street"] == street and r["facing"] == facing]
            lines += table_rows(at, lambda r, s=street, f=facing: f"{s} {'contro' if f else 'puo puntare'} {short[r['model']]}",
                                cf=True, min_count=min_count)

    section("8. STACK CORTI (sotto la soglia), 4 a colore")
    lines.append(header(True))
    shallow = [r for r in rows if r["eff_bb"] < min_eff and r["group"] == "4"]
    lines += table_rows(shallow, lambda r: f"{r['street']} {'contro' if r['facing'] else 'puo puntare'}", cf=True,
                        min_count=min_count)
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--models", type=int, default=5)
    c.add_argument("--hands", type=int, default=100_000)
    c.add_argument("--jobs", type=int, default=8)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--session-hands", type=int, default=200)
    c.add_argument("--control-rate", type=float, default=0.25,
                   help="share of the reference decisions (boards with 3 or fewer of a suit) kept")
    c.add_argument("--table-weights", type=float, nargs=8, default=[11, 14, 14, 14, 14, 14, 14, 5])
    c.add_argument("--stack-min-bb", type=float, default=1.0)
    c.add_argument("--stack-max-bb", type=float, default=100.0)
    c.add_argument("--sb", type=int, default=50)
    c.add_argument("--bb", type=int, default=100)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--min-eff", type=float, default=15.0, help="stack effettivo minimo (bb) delle tabelle principali")
    r.add_argument("--min-count", type=int, default=30)
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(args)
    else:
        for line in report(Path(args.out), min_eff=args.min_eff, min_count=args.min_count):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
