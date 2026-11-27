"""Do the models use what they are told about their opponents, and does it pay?

    OMP_NUM_THREADS=1 PYTHONPATH=src:studies/agents python studies/agents/input_usage.py play \
        --heroes <label> <label> ... --sessions 1200 --session-hands 500 --jobs 44 --out checkpoints/studies/input_usage
    PYTHONPATH=src:studies/agents python studies/agents/input_usage.py report --out checkpoints/studies/input_usage

What a model is told about its opponents differs by feature version: version 3 reads each seat's
statistics (the HUD, `engine/stats.py`, 20 numbers a seat); version 5 reads instead a belief about each
seat's cards (`rl/belief.py`, 33 numbers), which its belief network computes from the hand's actions and
from the table's **memory** of that player (its past hands), the memory being what took the HUD's place.

**Does it pay** (`play`): every hero model sits in one seat of a table of frozen anchors (the field its
rating is earned against: old generations and the human clones among them), and the same sessions are
played several times -- the same table size, seats, stacks, cards (`Table` only shuffles with its rng)
and the same torch seed at every hand -- once with the hero as it is and once per ablation:
`hud_blank` (v3: every opponent unknown, as at the first hand of a table), `hud_shuffle` (v3: each
opponent given the statistics of another player seen at random: a HUD present but wrong),
`memory_off` (v5: every opponent read as never seen, the belief from the current hand alone),
`belief_shuffle` (v5: each opponent given the belief vector of another decision of the same street).
The paired difference of the hero's chips, by session, is the ablation's cost; it is also split by how
far into the session the hand is (the HUD and the memory fill in over the hands).

**Do they use it** (`report`, on decisions kept from the intact runs): permutation importance by group
of inputs -- each group (cards, street, pot, field, every seat's base features, the opponents' HUD or
belief, the history, the legal-mask echo) replaced by the same group of another decision at random --
and the mean total-variation distance it causes in the policy, with how often the likeliest action
changes. The HUD/belief group is also blanked (zeros) and its importance split by street.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from pokerlab.rl.features import (
    BELIEF_FEATURES,
    BELIEF_LATENT,
    CARDS_DIM,
    FIELD_SCALARS_DIM,
    HISTORY_DIM,
    MASK_DIM,
    MAX_SEATS,
    POT_SCALARS_DIM_V3,
    SEAT_BASE_FEATURES_V3,
    SEAT_FEATURES_V3,
    SEAT_FEATURES_V5,
    STREET_DIM,
)

ABLATIONS = {3: ("hud_blank", "hud_shuffle"), 5: ("memory_off", "belief_shuffle")}
ABLATION_NAMES = {
    "hud_blank": "HUD tolto (tutti sconosciuti)", "hud_shuffle": "HUD sbagliato (di un altro)",
    "memory_off": "memoria tolta (mai visti)", "belief_shuffle": "belief sbagliato (di un'altra decisione)",
}
STAGES = ((0, 50), (50, 200), (200, 10**9))
STREETS = ("preflop", "flop", "turn", "river")


def groups(version: int) -> list[tuple[str, list[tuple[int, int]]]]:
    """The input groups of a feature vector, as (start, end) index ranges."""
    seat_features = SEAT_FEATURES_V5 if version == 5 else SEAT_FEATURES_V3
    street = CARDS_DIM
    pot = street + STREET_DIM
    field = pot + POT_SCALARS_DIM_V3
    seats = field + FIELD_SCALARS_DIM
    history = seats + MAX_SEATS * seat_features
    mask = history + HISTORY_DIM
    extra = "belief avversari" if version == 5 else "HUD avversari"
    out = [
        ("carte", [(0, CARDS_DIM)]),
        ("strada", [(street, pot)]),
        ("piatto", [(pot, field)]),
        ("campo", [(field, seats)]),
        ("posti: base", [(seats + s * seat_features, seats + s * seat_features + SEAT_BASE_FEATURES_V3)
                         for s in range(MAX_SEATS)]),
        (extra, [(seats + s * seat_features + SEAT_BASE_FEATURES_V3, seats + (s + 1) * seat_features)
                 for s in range(1, MAX_SEATS)]),
        ("storia", [(history, mask)]),
        ("maschera", [(mask, mask + MASK_DIM)]),
    ]
    if version == 3:
        out.insert(6, ("HUD mio", [(seats + SEAT_BASE_FEATURES_V3, seats + seat_features)]))
    return out


# ---- playing (torch, imported lazily) ----------------------------------------------------------


def _ablated_agent_class():
    from pokerlab.players.rl_agent import RLAgentPlayer

    class AblatedAgent(RLAgentPlayer):
        """The model, told something else about its opponents (`ABLATIONS`)."""

        def __init__(self, *args, ablation: str | None, rng: random.Random, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.ablation = ablation
            self.rng = rng
            self.seen_stats: list = []
            self.seen_beliefs: dict = defaultdict(list)

        def features_for(self, observation, legal_actions):
            if self.ablation == "hud_blank":
                observation = replace(observation, seat_stats={})
            elif self.ablation == "hud_shuffle":
                real = dict(observation.seat_stats)
                for vector in real.values():
                    _keep(self.seen_stats, vector, self.rng)
                observation = replace(observation, seat_stats={
                    seat: self.rng.choice(self.seen_stats) if seat != observation.my_seat else vector
                    for seat, vector in real.items()})
            elif self.ablation == "memory_off":
                observation = replace(observation, seat_memory=None)
            return super().features_for(observation, legal_actions)

        def _beliefs_for(self, observation, big_blind):
            real = super()._beliefs_for(observation, big_blind)
            if self.ablation != "belief_shuffle" or not real:
                return real
            pool = self.seen_beliefs[observation.street]
            for vector in real.values():
                _keep(pool, vector, self.rng)
            return {seat: self.rng.choice(pool) for seat in real}

    return AblatedAgent


def _keep(pool: list, item, rng: random.Random, size: int = 20_000) -> None:
    """A uniform sample of everything seen, at most `size` long (reservoir-like)."""
    if len(pool) < size:
        pool.append(item)
    else:
        pool[rng.randrange(size)] = item


@dataclass(frozen=True)
class PlayJob:
    hero: tuple[str, str, int]  # label, path, version
    field: tuple[tuple[str, str], ...]
    sessions: tuple[int, ...]  # one seed each
    session_hands: int
    weights: tuple[float, ...]
    stack_min_bb: float
    stack_max_bb: float
    keep_decisions: float
    out: str


def play_job(job: PlayJob) -> tuple[int, float]:
    import torch

    from pokerlab.players.rl_agent import RLAgentPlayer
    from pokerlab.rl.policy import make_policy_fn
    from pokerlab.rl.ppo import build_model_from_checkpoint
    from pokerlab.rl.rollout import TableBank
    from pokerlab.rl.table_mix import TableMix

    torch.set_num_threads(1)
    start = time.time()
    label, path, version = job.hero
    hero_model, _ = build_model_from_checkpoint(path)
    hero_model.eval()
    variants = (None, *ABLATIONS[version])
    # A policy of its own for every variant: a belief reader keeps state within a hand.
    hero_policies = {variant: make_policy_fn(hero_model) for variant in variants}
    field = []
    for field_label, field_path in job.field:
        model, _ = build_model_from_checkpoint(field_path)
        model.eval()
        field.append((field_label, make_policy_fn(model)))
    mix = TableMix(weights=job.weights, stack_min_bb=job.stack_min_bb, stack_max_bb=job.stack_max_bb)
    agent_class = _ablated_agent_class()
    results = []
    kept_features: list[list[float]] = []
    kept_masks: list[list[bool]] = []
    keep_rng = random.Random(job.sessions[0])
    for seed in job.sessions:
        srng = random.Random(seed)
        size = mix.draw_size(srng)
        hero_seat = srng.randrange(size)
        others = [srng.choice(field) for _ in range(size)]
        deal_seed, stack_seed = srng.random(), srng.random()
        hand_seeds = [srng.randrange(2**31) for _ in range(job.session_hands)]
        row = {"seed": seed, "size": size, "variants": {}}
        for variant in variants:
            bank = TableBank(mix, random.Random(deal_seed), stack_rng=random.Random(stack_seed))

            def keep(record, variant=variant):
                if variant is None and keep_rng.random() < job.keep_decisions:
                    kept_features.append(record.features)
                    kept_masks.append(record.legal_mask)

            for seat, proxy in enumerate(bank.seats(size)):
                if seat == hero_seat:
                    proxy.inner = agent_class(proxy.player_id, proxy.name, policy_fn=hero_policies[variant],
                                              big_blind=mix.big_blind, starting_stack=mix.starting_stack,
                                              on_decision=keep, ablation=variant, rng=random.Random(seed))
                else:
                    proxy.inner = RLAgentPlayer(proxy.player_id, proxy.name, policy_fn=others[seat][1],
                                                big_blind=mix.big_blind, starting_stack=mix.starting_stack)
            bank.reset_stats(size)
            by_stage = [0.0] * len(STAGES)
            for h in range(job.session_hands):
                torch.manual_seed(hand_seeds[h])
                before, after = bank.play_hand(size)
                stage = next(i for i, (low, high) in enumerate(STAGES) if low <= h < high)
                by_stage[stage] += (after[hero_seat] - before[hero_seat]) / mix.big_blind
            row["variants"][variant or "intact"] = by_stage
        results.append(row)
    with open(job.out, "w") as handle:
        json.dump({"hero": label, "version": version, "results": results}, handle)
    if kept_features:
        torch.save({"features": torch.tensor(kept_features, dtype=torch.float16),
                    "masks": torch.tensor(kept_masks, dtype=torch.bool)}, job.out.replace(".json", ".pt"))
    return len(results), time.time() - start


def play(args) -> None:
    import torch
    from duel_power import resolve_model

    from pokerlab.rl.global_arena import discover_benchmark_population

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    heroes = []
    for spec in args.heroes:
        label, path, rating = resolve_model(spec, global_dir=Path("checkpoints/global"), root=Path("checkpoints"))
        version = torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("feature_version")
        if version not in ABLATIONS:
            raise SystemExit(f"{label}: version {version} has no ablation defined")
        heroes.append((label, str(path), version))
        print(f"hero {label} v{version} {rating}", file=sys.stderr)
    field = tuple(sorted((c.label, str(c.path)) for c in discover_benchmark_population(Path("checkpoints"))))
    field = tuple((label, path) for label, path in field if label not in {h[0] for h in heroes})
    print(f"campo: {len(field)} ancore", file=sys.stderr)
    (out / "setup.json").write_text(json.dumps({"heroes": heroes, "field": field, "args": vars(args)}, indent=1,
                                               default=str))
    rng = random.Random(args.seed)
    jobs = []
    per_hero = max(1, args.jobs // len(heroes))
    for hero in heroes:
        seeds = [rng.randrange(2**62) for _ in range(args.sessions)]
        for k in range(per_hero):
            part = tuple(seeds[k::per_hero])
            if part:
                jobs.append(PlayJob(hero, field, part, args.session_hands, tuple(args.table_weights), args.stack_min_bb,
                                    args.stack_max_bb, args.keep_decisions,
                                    str(out / "raw" / f"{hero[0]}-{k:03d}.json")))
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for done, seconds in executor.map(play_job, jobs):
            print(f"  job: {done} sessioni, {seconds:.0f} s", file=sys.stderr, flush=True)


# ---- the report -------------------------------------------------------------------------------


def paired(rows: Sequence[dict], variant: str, stages: Sequence[int], hands: Sequence[int]) -> tuple[float, float]:
    """bb/100 of (variant - intact) over the given stages, with its standard error, sessions as units."""
    total = sum(hands[s] for s in stages)
    diffs = [sum(r["variants"][variant][s] - r["variants"]["intact"][s] for s in stages) * 100 / total for r in rows]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("nan")
    return mean, sd / math.sqrt(n)


def importance_lines(out: Path, label: str, version: int, short: str) -> list[str]:
    import torch

    from pokerlab.rl.ppo import build_model_from_checkpoint

    parts = sorted((out / "raw").glob(f"{label}-*.pt"))
    if not parts:
        return []
    loaded = [torch.load(p) for p in parts]
    features = torch.cat([x["features"] for x in loaded]).float()
    masks = torch.cat([x["masks"] for x in loaded])
    setup = json.loads((out / "setup.json").read_text())
    path = next(h[1] for h in setup["heroes"] if h[0] == label)
    model, _ = build_model_from_checkpoint(path)
    model.eval()
    torch.manual_seed(0)

    def distribution(x):
        rows = []
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                rows.append(torch.softmax(model.policy_logits(x[start:start + 4096], masks[start:start + 4096]), dim=-1))
        return torch.cat(rows)

    base = distribution(features)
    street = features[:, CARDS_DIM:CARDS_DIM + STREET_DIM].argmax(dim=1)
    lines = [(f"  {short} (v{version}), {len(features):,} decisioni: rimescolando un gruppo tra decisioni, "
             "di quanto cambia la policy (TV media) e quanto spesso cambia l'azione piu' probabile")]
    lines.append(f"    {'gruppo':30}{'TV':>8}{'azione':>8}   per strada:" + "".join(f"{s:>9}" for s in STREETS))
    for name, ranges in groups(version):
        perm = torch.randperm(len(features))
        x = features.clone()
        for low, high in ranges:
            x[:, low:high] = features[perm, low:high]
        p = distribution(x)
        tv = 0.5 * (p - base).abs().sum(dim=1)
        changed = (p.argmax(dim=1) != base.argmax(dim=1)).float()
        by_street = " ".join(f"{tv[street == i].mean().item():8.3f}" for i in range(4))
        lines.append(f"    {name:30}{tv.mean().item():8.3f}{changed.mean().item():8.1%}           {by_street}")
        if name in ("HUD avversari", "belief avversari"):
            # Only the content: each seat's vector exchanged with that seat's vector in another
            # decision of the same street where it is present too (a folded seat, or an unknown
            # one, stays as it is).
            x = features.clone()
            for low, high in ranges:
                for i in range(len(STREETS)):
                    present = ((features[:, low:high].abs().sum(dim=1) > 0) & (street == i)).nonzero().squeeze(1)
                    x[present, low:high] = features[present[torch.randperm(len(present))], low:high]
            variants = [(name + " (contenuto)", x)]
            x = features.clone()
            for low, high in ranges:
                x[:, low:high] = 0.0
            variants.append((name + " a zero", x))
            if version == 5:
                # The belief's two parts apart: the range's mean (32 numbers) and its width (the
                # 33rd), each exchanged as the content above, the other part left as it was. A
                # generator of their own, so the draws of every other line stay what they were.
                generator = torch.Generator().manual_seed(1)
                for part_name, (a, b) in (("solo la media", (0, BELIEF_LATENT)),
                                          ("solo l'ampiezza", (BELIEF_LATENT, BELIEF_FEATURES))):
                    x = features.clone()
                    for low, high in ranges:
                        for i in range(len(STREETS)):
                            present = ((features[:, low:high].abs().sum(dim=1) > 0) & (street == i)).nonzero().squeeze(1)
                            source = present[torch.randperm(len(present), generator=generator)]
                            x[present, low + a:low + b] = features[source, low + a:low + b]
                    variants.append((f"belief: {part_name}", x))
            for variant_name, x in variants:
                p = distribution(x)
                tv = 0.5 * (p - base).abs().sum(dim=1)
                changed = (p.argmax(dim=1) != base.argmax(dim=1)).float()
                by_street = " ".join(f"{tv[street == i].mean().item():8.3f}" for i in range(4))
                lines.append(f"    {variant_name:30}{tv.mean().item():8.3f}{changed.mean().item():8.1%}"
                             f"           {by_street}")
    return lines


def report(out: Path) -> list[str]:
    setup = json.loads((out / "setup.json").read_text())
    session_hands = int(setup["args"]["session_hands"])
    hands = [max(0, min(high, session_hands) - low) for low, high in STAGES]
    lines = ["=== Quanto servono HUD (v3), belief e memoria (v5): le stesse sessioni giocate con e senza ===",
             (f"campo: {len(setup['field'])} ancore; sessioni di {session_hands} mani, un posto per l'eroe, "
             "stesse carte, stack, avversari e seme torch a ogni mano."),
             ("differenza = bb/100 dell'eroe con l'input tolto/sbagliato meno quelli con l'input intatto "
             "(negativa: l'input serve). Tra parentesi l'errore standard, sessioni come unita'.")]
    by_hero: dict = defaultdict(list)
    version_of = {}
    for part in sorted((out / "raw").glob("*.json")):
        data = json.loads(part.read_text())
        by_hero[data["hero"]] += data["results"]
        version_of[data["hero"]] = data["version"]
    stage_names = [f"mani {low}-{min(high, session_hands) - 1}" for low, high in STAGES if low < session_hands]
    lines += ["", f"  {'eroe':44}{'ablazione':42}{'sessioni':>9}{'tutte':>16}" + "".join(f"{n:>16}" for n in stage_names)]
    shorts = {}
    for i, (label, _path, version) in enumerate(setup["heroes"], 1):
        rows = by_hero.get(label, [])
        shorts[label] = f"eroe {i}: {label.replace('zebele-', '')[:34]}"
        if not rows:
            continue
        for variant in ABLATIONS[version]:
            mean, error = paired(rows, variant, range(len(stage_names)), hands)
            cells = [paired(rows, variant, [s], hands) for s in range(len(stage_names))]
            lines.append(f"  {shorts[label]:44}{ABLATION_NAMES[variant]:42}{len(rows):9d}{mean:+9.2f} ({error:4.2f})"
                         + "".join(f"{m:+9.2f} ({e:4.2f})" for m, e in cells))
        intact = sum(sum(r["variants"]["intact"]) for r in rows) * 100 / (len(rows) * session_hands)
        lines.append(f"  {'':44}{'(intatto: bb/100 contro le ancore)':42}{'':9}{intact:+9.2f}")
    lines += ["", "--- LO USANO? importanza per permutazione dei gruppi di input ---"]
    for label, _path, version in setup["heroes"]:
        lines += importance_lines(out, label, version, shorts[label])
        lines.append("")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--heroes", nargs="+", required=True, help="etichette, percorsi o #N (versione 3 o 5)")
    p.add_argument("--sessions", type=int, default=1200, help="sessioni per eroe")
    p.add_argument("--session-hands", type=int, default=500)
    p.add_argument("--keep-decisions", type=float, default=0.05, help="quota delle decisioni intatte tenute")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--table-weights", type=float, nargs=8, default=[11, 14, 14, 14, 14, 14, 14, 5])
    p.add_argument("--stack-min-bb", type=float, default=1.0)
    p.add_argument("--stack-max-bb", type=float, default=100.0)
    p.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "play":
        play(args)
    else:
        for line in report(Path(args.out)):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
