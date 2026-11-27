"""Strong hands on dangerous boards: do the models see when their monster is beaten?

    OMP_NUM_THREADS=1 PYTHONPATH=src:studies/agents python studies/agents/danger_spots.py collect \
        --model-specs <label> <label> ... --hands 16000000 --jobs 44 --out checkpoints/studies/danger_spots
    PYTHONPATH=src:studies/agents python studies/agents/danger_spots.py report --out checkpoints/studies/danger_spots

The generalisation of `trips_flush.py`: self-play of the given models at the training mixture (every seat a
model drawn among them for a session of `--session-hands`, statistics and memory on), and every turn and
river decision of a player holding a strong hand made with its own cards -- two pair with both hole cards,
a set or trips, a straight, a flush, a full house -- labelled by what on the board threatens it:

- two pair, trips: a flush with one card (four of a suit), else a straight with one card (four within a
  five-rank window), else a flush with two cards (three of a suit), else nothing of these;
- straight: a flush with one card, else a full house (a paired board), else a flush with two cards;
- flush: a full house (a paired board), else a higher flush with one card (four of a suit and the hero's is
  not the nut), the nut flush on four of a suit, a higher flush with two cards, the nut flush;
- full house: a higher full or quads (the board has two pairs or trips), else an ordinary full.

The labels where nothing threatens are sampled (`KEEP`), so the threatened ones are kept in full. For each
decision the model's whole distribution, the action, the truth (every hole card is known: whether someone
still in already beats the hand, the bettor's hand, the hero's real share of the pot) and the chips it ended
with; on boards with four of a suit, for the hands a recolouring cannot change (not a flush), the same
decision asked again with the suits changed so that no flush is possible. The report adds, offline, how many
of the hands an opponent could hold beat the hero now, and with what.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from trips_flush import (
    CATEGORY_SHORT,
    DECK,
    STREETS,
    actions_earlier,
    aggressive_this_street,
    call_ev,
    last_aggressor,
    live_opponents,
    mass,
    mean,
    off_policy_value,
    recolour,
    share_against,
    trips_kind,
)

from pokerlab.cards.card import Card
from pokerlab.evaluator.evaluator import HandCategory, evaluate
from pokerlab.players.base import Observation, Player

CLASSES = ("doppia coppia", "tris", "scala", "colore", "full")
KEEP = {  # the share of each label kept; the rest is 1
    "nessuno": 0.05, "colore con 2 carte": 0.3, "scala con 1 carta": 0.3,
    "colore nut": 0.05, "colore piu' alto (2 carte)": 0.3, "full normale": 0.1,
}


def straight_need(board: Sequence[Card]) -> int:
    ranks = {int(card.rank) for card in board}
    if 14 in ranks:
        ranks.add(1)
    return 5 - max(len(ranks & set(range(low, low + 5))) for low in range(1, 11))


def strong_class(hole: Sequence[Card], board: Sequence[Card]) -> str | None:
    """The strong hand the player makes with its own cards, or None."""
    hand = evaluate([*hole, *board])
    category = hand.category
    if category == HandCategory.TWO_PAIR:
        on_board = Counter(card.rank for card in board)
        if hole[0].rank != hole[1].rank and all(on_board[card.rank] == 1 for card in hole):
            return "doppia coppia"
        return None
    if category == HandCategory.THREE_OF_A_KIND:
        return "tris" if trips_kind(hole, board) else None
    if category in (HandCategory.STRAIGHT, HandCategory.FLUSH, HandCategory.FULL_HOUSE):
        if len(board) == 5 and hand == evaluate(board):
            return None  # it plays the board
        if not any(card in hole for card in hand.best_five):
            return None
        return {HandCategory.STRAIGHT: "scala", HandCategory.FLUSH: "colore", HandCategory.FULL_HOUSE: "full"}[category]
    return None


def higher_flush_cards(hole: Sequence[Card], board: Sequence[Card]) -> int:
    """For a flush: how many cards of the suit, in nobody's known hand, beat the hero's best card of it."""
    suit = Counter(card.suit for card in board).most_common(1)[0][0]
    mine = max((int(card.rank) for card in hole if card.suit == suit), default=0)
    taken = {int(card.rank) for card in [*board, *hole] if card.suit == suit}
    return sum(1 for rank in range(mine + 1, 15) if rank not in taken)


def danger_label(cls: str, hole: Sequence[Card], board: Sequence[Card]) -> str | None:
    suited = max(Counter(card.suit for card in board).values())
    if suited == 5:
        return None
    flush4, flush3 = suited == 4, suited == 3
    straight1 = straight_need(board) <= 1
    counts = sorted(Counter(card.rank for card in board).values(), reverse=True)
    paired = counts[0] >= 2
    if cls in ("doppia coppia", "tris"):
        if flush4:
            return "colore con 1 carta"
        if straight1:
            return "scala con 1 carta"
        return "colore con 2 carte" if flush3 else "nessuno"
    if cls == "scala":
        if flush4:
            return "colore con 1 carta"
        if paired:
            return "full possibile"
        return "colore con 2 carte" if flush3 else "nessuno"
    if cls == "colore":
        if paired:
            return "full possibile"
        nut = higher_flush_cards(hole, board) == 0
        if flush4:
            return "colore nut su 4 a colore" if nut else "colore piu' alto (1 carta)"
        return "colore nut" if nut else "colore piu' alto (2 carte)"
    if counts[0] >= 3 or (len(counts) > 1 and counts[1] >= 2):
        return "full o poker piu' alto"
    return "full normale"


VULNERABILITY_SAMPLE = 250  # opponent hands drawn per situation (of ~1,000): a share to within ~3 points


def vulnerability(hole: Sequence[Card], board: Sequence[Card], sample: int = VULNERABILITY_SAMPLE
                  ) -> tuple[float, dict[str, float]]:
    """The share of the two-card hands an opponent could hold that beat the hero now, and what they make
    (over `sample` of them drawn at random, the draw fixed by the cards)."""
    rest = [card for card in DECK if card not in hole and card not in board]
    combos = [(a, b) for i, a in enumerate(rest) for b in rest[i + 1:]]
    rng = random.Random(" ".join(str(c) for c in [*hole, *board]))
    if sample < len(combos):
        combos = rng.sample(combos, sample)
    mine = evaluate([*hole, *board])
    beaten: Counter = Counter()
    for first, second in combos:
        theirs = evaluate([first, second, *board])
        if theirs > mine:
            beaten[CATEGORY_SHORT[theirs.category]] += 1
    return sum(beaten.values()) / len(combos), {k: v / len(combos) for k, v in beaten.items()}


# ---- collecting (torch, imported lazily) -------------------------------------------------------


class _Watcher(Player):
    def __init__(self, inner, label: str, bank, kept: list, pending: list, big_blind: int, rng: random.Random) -> None:
        super().__init__(inner.player_id, inner.name)
        self.inner, self.label, self.bank = inner, label, bank
        self.kept, self.pending, self.big_blind, self.rng = kept, pending, big_blind, rng

    def act(self, observation: Observation, legal_actions):
        record = self._study(observation, legal_actions)
        action = self.inner.act(observation, legal_actions)
        if record is not None:
            record["action"] = action.action_type.value
            self.kept.append(record)
            self.pending.append((record, observation.my_seat, observation.my_stack))
        return action

    def _study(self, observation: Observation, legal_actions) -> dict | None:
        street = STREETS.get(observation.street)
        if street is None:
            return None
        hole, board = observation.hole_cards, list(observation.community_cards)
        cls = strong_class(hole, board)
        if cls is None:
            return None
        label = danger_label(cls, hole, board)
        if label is None:
            return None
        keep = KEEP.get(label, 1.0)
        if keep < 1.0 and self.rng.random() >= keep:
            return None
        bb = self.big_blind
        me = observation.my_seat
        opponents = live_opponents(observation)
        holes = self.bank.hole_cards
        to_call = observation.current_bet_to_match - observation.my_current_bet
        probabilities = self.inner.action_probabilities(observation, legal_actions)
        record = {
            "model": self.label, "street": street, "cls": cls, "danger": label, "keep": keep,
            "kind": trips_kind(hole, board) if cls == "tris" else None,
            "board": [str(c) for c in board], "hole": [str(c) for c in hole],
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
        others = [holes[s] for s in opponents]
        dead = [card for h in holes.values() for card in h] + board
        mine = evaluate([*hole, *board])
        cats = [evaluate([*h, *board]) for h in others]
        record["beaten_now"] = any(c > mine for c in cats)
        record["share"] = share_against(hole, board, others, dead) if others else 1.0
        aggressor = last_aggressor(observation) if to_call > 0 else None
        if aggressor is not None and aggressor in holes:
            theirs = evaluate([*holes[aggressor], *board])
            record["bettor_hand"] = CATEGORY_SHORT[theirs.category]
            record["bettor_beats"] = theirs > mine
        if label == "colore con 1 carta" and probabilities is not None:
            new_board = recolour(hole, board, self.rng)
            if new_board is not None:
                from dataclasses import replace

                changed = replace(observation, community_cards=tuple(new_board))
                record["cf_probabilities"] = self.inner.action_probabilities(changed, legal_actions)
        return record


@dataclass(frozen=True)
class CollectJob:
    seed: int
    hands: int
    models: tuple[tuple[str, str], ...]
    weights: tuple[float, ...]
    stack_min_bb: float
    stack_max_bb: float
    small_blind: int
    big_blind: int
    session_hands: int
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
            proxy.inner = _Watcher(inner, label, bank, kept, pending, mix.big_blind, rng)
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
    import torch
    from duel_power import resolve_model

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    models = []
    for spec in args.model_specs:
        label, path, rating = resolve_model(spec, global_dir=Path("checkpoints/global"), root=Path("checkpoints"))
        if Path(spec).is_file():  # a study's checkpoints share their file names: the path tells them apart
            label = f"{path.parent.parent.name}/{path.stem}" if path.parent.name == "students" else str(path)
        version = torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("feature_version")
        models.append((label, str(path), version, rating))
        print(f"{label} v{version} {rating}", file=sys.stderr)
    (out / "models.json").write_text(json.dumps(models, indent=1))
    rng = random.Random(args.seed)
    per_job = args.hands // args.jobs
    jobs = [CollectJob(rng.randrange(2**31), per_job, tuple((m[0], m[1]) for m in models), tuple(args.table_weights),
                       args.stack_min_bb, args.stack_max_bb, args.sb, args.bb, args.session_hands,
                       str(out / "raw" / f"part-{args.seed}-{i:03d}.jsonl.gz"))
            for i in range(args.jobs)]
    total_hands = total_kept = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for played, kept, seconds in executor.map(collect_job, jobs):
            total_hands += played
            total_kept += kept
            print(f"  job: {played} mani, {kept} decisioni, {seconds:.0f} s", file=sys.stderr, flush=True)
    print(f"{total_hands:,} mani, {total_kept:,} decisioni", file=sys.stderr)


# ---- the report -------------------------------------------------------------------------------


def _vulnerability_of(item: tuple[list[str], list[str]]) -> tuple[float, dict[str, float]]:
    hole, board = item
    return vulnerability([Card.parse(c) for c in hole], [Card.parse(c) for c in board])


def load_with_vulnerability(out: Path, jobs: int) -> list[dict]:
    rows = []
    for part in sorted((out / "raw").glob("*.jsonl.gz")):
        with gzip.open(part, "rt") as handle:
            rows += [json.loads(line) for line in handle]
    cache_path = out / "vulnerability.json.gz"
    cache: dict = {}
    if cache_path.exists():
        with gzip.open(cache_path, "rt") as handle:
            cache = json.load(handle)
    keys = sorted({" ".join(r["hole"]) + "|" + " ".join(r["board"]) for r in rows} - set(cache))
    if keys:
        print(f"vulnerabilita' di {len(keys):,} situazioni...", file=sys.stderr, flush=True)
        items = [(k.split("|")[0].split(), k.split("|")[1].split()) for k in keys]
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            for key, value in zip(keys, executor.map(_vulnerability_of, items, chunksize=64), strict=True):
                cache[key] = value
        with gzip.open(cache_path, "wt") as handle:
            json.dump(cache, handle)
    for r in rows:
        r["vuln"], r["beaten_by"] = cache[" ".join(r["hole"]) + "|" + " ".join(r["board"])]
    return rows


ORDER = {
    "doppia coppia": ("colore con 1 carta", "scala con 1 carta", "colore con 2 carte", "nessuno"),
    "tris": ("colore con 1 carta", "scala con 1 carta", "colore con 2 carte", "nessuno"),
    "scala": ("colore con 1 carta", "full possibile", "colore con 2 carte", "nessuno"),
    "colore": ("full possibile", "colore piu' alto (1 carta)", "colore nut su 4 a colore",
               "colore piu' alto (2 carte)", "colore nut"),
    "full": ("full o poker piu' alto", "full normale"),
}


def values(sub: Sequence[dict], choices: Sequence[str]) -> list[str]:
    parts = []
    for choice in choices:
        if choice == "fold":
            continue
        value, error, _n = off_policy_value(sub, choice)
        parts.append(f"{value:+6.1f} ({error:4.1f})")
    return parts


def report(out: Path, *, min_eff: float, min_count: int, jobs: int) -> list[str]:
    rows = load_with_vulnerability(out, jobs)
    models = json.loads((out / "models.json").read_text())
    version = {m[0]: m[2] for m in models}
    names = {m[0]: f"v{m[2]} {m[0].replace('zebele-', '').replace('-agent-', ' ')[-40:]}" for m in models}
    deep = [r for r in rows if r["eff_bb"] >= min_eff]
    lines = [f"=== Mani forti su board pericolosi: {len(models)} modelli in self-play ({len(rows):,} decisioni) ===",
             "modelli: " + "; ".join(f"{names[m[0]]}" + (f" ({m[3]:.0f})" if m[3] is not None else "") for m in models),
             f"stack effettivo >= {min_eff:g} bb; heads-up dove indicato. Le probabilita' sono la softmax esatta.",
             "valori: quanto avrebbe vinto da qui (bb) facendo sempre quella scelta, stimato dai risultati veri delle mani",
             "(le decisioni che l'hanno presa pesate per 1/la sua probabilita'); il fold vale 0. Tra parentesi l'errore standard.",
             "'vulner.' = quota delle mani che un avversario puo' avere che batte gia' la mano (al turn: senza le carte a venire)."]

    def section(title: str) -> None:
        lines.extend(["", f"--- {title} ---"])

    for street in ("river", "turn"):
        section(f"{street.upper()}, HEADS-UP, CONTRO UNA PUNTATA")
        lines.append(f"  {'mano':14}{'pericolo':28}{'n':>6}{'vulner.':>8}{'punta e':>8}{'fold':>7}{'call':>7}{'rilan':>7}"
                     f"{'call vale':>15}{'rilancio vale':>15}{'modello':>9}")
        lines.append(f"  {'':14}{'':28}{'':6}{'':8}{'batte':>8}")
        for cls in CLASSES:
            for label in ORDER[cls]:
                sub = [r for r in deep if r["street"] == street and r["cls"] == cls and r["danger"] == label
                       and r["facing"] and r["opponents"] == 1]
                if len(sub) < min_count:
                    continue
                m = [mass(r) for r in sub]
                v = values(sub, ("call", "raise"))
                lines.append(f"  {cls:14}{label:28}{len(sub):6d}{mean(r['vuln'] for r in sub):8.0%}"
                             f"{mean(r['bettor_beats'] for r in sub if 'bettor_beats' in r):8.0%}"
                             f"{mean(x[0] for x in m):7.0%}{mean(x[1] for x in m):7.0%}{mean(x[2] + x[3] for x in m):7.0%}"
                             f"{v[0]:>15}{v[1]:>15}{mean(r['result_bb'] for r in sub):+9.1f}")
            lines.append("")
        section(f"{street.upper()}, HEADS-UP, PUO' PUNTARE (check a lui o primo)")
        lines.append(f"  {'mano':14}{'pericolo':28}{'n':>6}{'vulner.':>8}{'gia batt':>9}{'punta':>7}{'grande':>7}"
                     f"{'check vale':>15}{'puntare vale':>15}{'modello':>9}")
        for cls in CLASSES:
            for label in ORDER[cls]:
                sub = [r for r in deep if r["street"] == street and r["cls"] == cls and r["danger"] == label
                       and not r["facing"] and r["opponents"] == 1]
                if len(sub) < min_count:
                    continue
                v = values(sub, ("call", "raise"))
                lines.append(f"  {cls:14}{label:28}{len(sub):6d}{mean(r['vuln'] for r in sub):8.0%}"
                             f"{mean(r['beaten_now'] for r in sub):9.0%}"
                             f"{mean(1 - sum(r['probabilities'][:2]) for r in sub):7.0%}"
                             f"{mean(sum(r['probabilities'][6:11]) for r in sub):7.0%}"
                             f"{v[0]:>15}{v[1]:>15}{mean(r['result_bb'] for r in sub):+9.1f}")
            lines.append("")

    section("v3 CONTRO v5: river heads-up contro una puntata (P fold; valore medio di quello che ha fatto, bb; fold quando il call perde / vince)")
    lines.append(f"  {'mano':14}{'pericolo':28}" + "".join(f"{'v' + str(x):>34}" for x in (3, 5)))
    for cls in CLASSES:
        for label in ORDER[cls]:
            cells = []
            for ver in (3, 5):
                sub = [r for r in deep if r["street"] == "river" and r["cls"] == cls and r["danger"] == label
                       and r["facing"] and r["opponents"] == 1 and version[r["model"]] == ver]
                if len(sub) < min_count:
                    cells.append(f"{'-':>34}")
                    continue
                losing = [r["probabilities"][0] for r in sub if call_ev(r) <= 0]
                winning = [r["probabilities"][0] for r in sub if call_ev(r) > 0]
                cells.append(f"{len(sub):6d} fold {mean(r['probabilities'][0] for r in sub):4.0%} "
                             f"{mean(r['result_bb'] for r in sub):+6.1f} bb {mean(losing):4.0%}/{mean(winning):4.0%}")
            if any(c.strip() != "-" for c in cells):
                lines.append(f"  {cls:14}{label:28}" + "".join(cells))
    lines.append("")
    lines.append("  e quando puo' puntare (P punta; valore medio di quello che ha fatto; check vale / puntare vale per versione)")
    for cls in CLASSES:
        for label in ORDER[cls]:
            cells = []
            for ver in (3, 5):
                sub = [r for r in deep if r["street"] == "river" and r["cls"] == cls and r["danger"] == label
                       and not r["facing"] and r["opponents"] == 1 and version[r["model"]] == ver]
                if len(sub) < min_count:
                    cells.append(f"{'-':>34}")
                    continue
                cells.append(f"{len(sub):6d} punta {mean(1 - sum(r['probabilities'][:2]) for r in sub):4.0%} "
                             f"{mean(r['result_bb'] for r in sub):+6.1f} bb        ")
            if any(c.strip() != "-" for c in cells):
                lines.append(f"  {cls:14}{label:28}" + "".join(cells))

    section("PER MODELLO: river heads-up contro una puntata sui pericoli piu' forti (P fold, n)")
    cells_of = [("tris", "colore con 1 carta"), ("tris", "scala con 1 carta"), ("doppia coppia", "colore con 1 carta"),
                ("doppia coppia", "scala con 1 carta"), ("scala", "colore con 1 carta"), ("scala", "full possibile"),
                ("colore", "full possibile"), ("colore", "colore piu' alto (1 carta)")]
    lines.append(f"  {'modello':44}" + "".join(f"{(c[0][:6] + '/' + c[1][:13]):>22}" for c in cells_of))
    for m in models:
        parts = []
        for cls, label in cells_of:
            sub = [r for r in deep if r["model"] == m[0] and r["street"] == "river" and r["cls"] == cls
                   and r["danger"] == label and r["facing"] and r["opponents"] == 1]
            cell = f"{mean(r['probabilities'][0] for r in sub):.0%} ({len(sub)})" if sub else "-"
            parts.append(f"{cell:>22}")
        lines.append(f"  {names[m[0]]:44}" + "".join(parts))

    section("IL BOARD RICOLORATO (4 a colore, senza colore possibile): di quanto cambia il fold, river HU contro puntata")
    for ver in (3, 5):
        for cls in ("doppia coppia", "tris", "scala"):
            sub = [r for r in deep if r["street"] == "river" and r["cls"] == cls and r["danger"] == "colore con 1 carta"
                   and r["facing"] and r["opponents"] == 1 and version[r["model"]] == ver and r.get("cf_probabilities")]
            if len(sub) >= min_count:
                real = [mass(r) for r in sub]
                cf = [mass(r, "cf_probabilities") for r in sub]
                lines.append(f"  v{ver} {cls:14} n {len(sub):5d}: fold {mean(x[0] for x in real):5.0%} (ricolorato "
                             f"{mean(x[0] for x in cf):4.0%}), rilancio {mean(x[2] + x[3] for x in real):5.0%} "
                             f"(ricolorato {mean(x[2] + x[3] for x in cf):4.0%})")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model-specs", nargs="+", required=True, help="etichette, percorsi o #N")
    c.add_argument("--hands", type=int, default=100_000)
    c.add_argument("--jobs", type=int, default=8)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--session-hands", type=int, default=200)
    c.add_argument("--table-weights", type=float, nargs=8, default=[11, 14, 14, 14, 14, 14, 14, 5])
    c.add_argument("--stack-min-bb", type=float, default=1.0)
    c.add_argument("--stack-max-bb", type=float, default=100.0)
    c.add_argument("--sb", type=int, default=50)
    c.add_argument("--bb", type=int, default=100)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--min-eff", type=float, default=15.0)
    r.add_argument("--min-count", type=int, default=30)
    r.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(args)
    else:
        for line in report(Path(args.out), min_eff=args.min_eff, min_count=args.min_count, jobs=args.jobs):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
