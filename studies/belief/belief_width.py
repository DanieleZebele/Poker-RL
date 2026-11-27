"""Is the range's width worth its input? Which summary of a believed range tells a decision the most.

    PYTHONPATH=src:studies/belief python studies/belief/belief_width.py \\
        --run checkpoints/studies/belief/unified/A-all --data checkpoints/studies/belief/data-v3 \\
        --out checkpoints/studies/belief/width

The policy of feature version 5 reads, per opponent, the range's mean in the space of the equity
encoder `phi` (32 numbers) and one number for how wide it is (its entropy over `log 1326`). The
offline study that chose the vector (`belief_equity.py`) used the mean and the 32 standard
deviations instead, and the compression to one number was never measured. Here a run's network
(with its memory: `belief_unified.py`'s `Model`, as play reads it, condition 0) reads self-play
hands, and small networks predict my equity against the opponent's *real* cards (the equity
network's expectation over the cards to come, heads-up on the visible board) from:

- `mano`: my own `phi` (what the policy has without a belief);
- `media`: that and the range's mean;
- `media+ampiezza`: that and the entropy (the production vector);
- `media+sd`: the mean and the 32 standard deviations (the study's vector);
- `media+sd+ampiezza`: both;
- `oracolo`: my `phi` and the opponent's true `phi` (the ceiling).

Each arm twice: alone, and with the street and whether the opponent has acted (`+contesto`), which
the policy reads anyway: part of what the width says ("has not acted yet: any two cards") it would
know without it. Every arm is fitted with several seeds; the report gives the explained variance on
held-out sessions by street, by whether the opponent has acted and by players still in, and, on a
few thousand samples, the equity computed exactly against the believed range (what no summary of
the range can beat).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from belief_data import concatenate
from belief_model import board_planes, build_encoder, range_embedding
from belief_records import STREETS
from belief_train import HELD_OUT_EVERY
from belief_unified import Model, UnifiedData, architecture
from torch import nn

from pokerlab.rl.equity_net import equity_net_from_checkpoint, load_equity_checkpoint

LOG_COMBOS = math.log(1326)


def hole_planes(cards: torch.Tensor) -> torch.Tensor:
    planes = torch.zeros(len(cards), 52, device=cards.device)
    planes.scatter_(1, cards.long(), 1.0)
    return planes


def load_shards(data: Path, shards: int) -> dict[str, np.ndarray]:
    paths = sorted(data.glob("arrays-*.npz"))[:shards] if shards else sorted(data.glob("arrays-*.npz"))
    parts = []
    for path in paths:
        with np.load(path) as loaded:
            if "s_hand" in loaded.files:
                parts.append({key: loaded[key] for key in loaded.files})
    return concatenate(parts)


def load_model(run: Path, device: str) -> tuple[Model, str]:
    saved = torch.load(run / "belief.pt", map_location="cpu", weights_only=False)
    c = saved["config"]
    model = Model(build_encoder(c["equity_model"]), int(c["hidden"]), int(c["gru"]), int(c["rank"]),
                  int(c["state"]), condition=bool(c.get("condition", False)), **architecture(c))
    missing, unexpected = model.load_state_dict(saved["state"], strict=False)
    assert not unexpected and all("encoder" in key for key in missing), (missing, unexpected)
    return model.to(device).eval(), c["equity_model"]


@torch.no_grad()
def features(model: Model, equity, data: UnifiedData, sessions: np.ndarray, keep_every: int,
             exact: int) -> dict | None:
    """Every `keep_every`-th sample of `sessions`, read as play reads it (condition 0)."""
    index, local = data.samples(sessions)
    index, local = index[::keep_every], local[::keep_every]
    if len(index) == 0:
        return None
    condition = torch.zeros(len(index), device=index.device)
    batch = data.batch(index, augment=False, condition=condition)
    inputs, width, _hands = data.memory_inputs(sessions)
    vectors = model.memory.hand_vectors(inputs["tokens"], inputs["lengths"], inputs["shown"], inputs["cards"],
                                        inputs["board"], inputs["result"])
    grid = vectors.new_zeros(inputs["players"], _hands, vectors.shape[1])
    grid[inputs["rows"], inputs["cols"]] = vectors
    states = model.memory.states_before(grid)
    hand, target, observer = data.s_hand[index], data.s_target[index], data.s_observer[index]
    extra = states[inputs["row_of"][local * width + data.player[hand, target]], data.seq[hand, target]]
    out: dict[str, list] = {k: [] for k in ("label", "mine", "theirs", "mean", "sd", "width", "street", "acted",
                                            "live", "exact")}
    for start in range(0, len(index), 2048):
        part = slice(start, start + 2048)
        logits, phi, inverse = model.belief(batch["tokens"][part], batch["lengths"][part], batch["static"][part],
                                            batch["board"][part], batch["known"][part], extra[part])
        log_p = torch.log_softmax(logits, dim=-1)
        p = log_p.exp()
        mean, sd = range_embedding(logits, phi, inverse)
        board = board_planes(batch["board"][part])
        mine, theirs = data.holes[hand[part], observer[part]], data.holes[hand[part], target[part]]
        holes = torch.zeros(len(mine), 9, 52, device=index.device)
        holes[:, 0] = hole_planes(mine)
        holes[:, 1] = hole_planes(theirs)
        mask = torch.zeros(len(mine), 9, dtype=torch.bool, device=index.device)
        mask[:, :2] = True
        out["label"].append(equity(holes, board, mask)[:, 0])
        out["mine"].append(model.belief.encoder(hole_planes(mine), board))
        out["theirs"].append(model.belief.encoder(hole_planes(theirs), board))
        out["mean"].append(mean)
        out["sd"].append(sd)
        out["width"].append((-(p * log_p).sum(dim=-1) / LOG_COMBOS).unsqueeze(1))
        out["street"].append(batch["street"][part])
        out["acted"].append(batch["acted"][part])
        out["live"].append(batch["live"][part])
        values = torch.full((len(mine),), float("nan"), device=index.device)
        for row in range(min(exact - start, len(mine)) if exact > start else 0):
            allowed = (p[row] > 1e-7).nonzero().squeeze(1)
            count = len(allowed)
            h = torch.zeros(count, 9, 52, device=index.device)
            h[:, 0] = hole_planes(mine[row].expand(count, 2))
            h[:, 1] = hole_planes(model.belief.combo_cards[allowed])
            m = torch.zeros(count, 9, dtype=torch.bool, device=index.device)
            m[:, :2] = True
            shares = equity(h, board[row].expand(count, -1), m)[:, 0]
            values[row] = (shares * p[row, allowed]).sum() / p[row, allowed].sum()
        out["exact"].append(values)
    return {k: torch.cat(v) for k, v in out.items()}


def collect(model, equity, data, sessions: np.ndarray, keep_every: int, exact: int, per_step: int = 16) -> dict:
    parts, left = [], exact
    for first in range(0, len(sessions), per_step):
        got = features(model, equity, data, sessions[first : first + per_step], keep_every, left)
        if got is None:
            continue
        left = max(0, left - len(got["label"]))
        parts.append(got)
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def context(d: dict) -> torch.Tensor:
    return torch.cat([nn.functional.one_hot(d["street"].long(), len(STREETS)).float(),
                      d["acted"].float().unsqueeze(1)], dim=1)


ARMS = {
    "mano": lambda d: [d["mine"]],
    "media": lambda d: [d["mine"], d["mean"]],
    "media+ampiezza": lambda d: [d["mine"], d["mean"], d["width"]],
    "media+sd": lambda d: [d["mine"], d["mean"], d["sd"]],
    "media+sd+ampiezza": lambda d: [d["mine"], d["mean"], d["sd"], d["width"]],
    "oracolo": lambda d: [d["mine"], d["theirs"]],
}


def inputs_of(arm: str, d: dict, with_context: bool) -> torch.Tensor:
    parts = ARMS[arm](d) + ([context(d)] if with_context else [])
    return torch.cat(parts, dim=1)


def fit(x: torch.Tensor, y: torch.Tensor, steps: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 1)).to(x.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        pick = torch.randint(len(y), (4096,), device=y.device)
        loss = ((head(x[pick]).squeeze(1) - y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return head.eval()


def explained(prediction: torch.Tensor, label: torch.Tensor, mask: torch.Tensor) -> float:
    residual = ((label[mask] - prediction[mask]) ** 2).mean()
    return float(1 - residual / label[mask].var())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="a belief_unified.py run (its belief.pt)")
    parser.add_argument("--data", type=Path, default=Path("checkpoints/studies/belief/data-v3"))
    parser.add_argument("--shards", type=int, default=24, help="read only the first N shards (0 = all)")
    parser.add_argument("--held-out", action="store_true",
                        help="only the sessions a belief run holds out (number % 10 == 0): for data some "
                        "of the compared networks were trained on")
    parser.add_argument("--keep-every", type=int, default=3)
    parser.add_argument("--train-sessions", type=int, default=1600)
    parser.add_argument("--test-sessions", type=int, default=600)
    parser.add_argument("--exact-samples", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model, equity_path = load_model(args.run, args.device)
    equity = equity_net_from_checkpoint(load_equity_checkpoint(equity_path)).to(args.device).eval()
    data = UnifiedData(load_shards(args.data, args.shards), args.device, ["selfplay"], [])
    rng = np.random.default_rng(0)
    sessions = np.arange(len(data.session_start))
    if args.held_out:
        sessions = sessions[data.session_id % HELD_OUT_EVERY == 0]
    sessions = rng.permutation(sessions)
    train_sessions = np.sort(sessions[: args.train_sessions])
    test_sessions = np.sort(sessions[args.train_sessions : args.train_sessions + args.test_sessions])
    print(f"{len(data.session_start)} sessions loaded ({time.time() - started:.0f}s); "
          f"{len(train_sessions)} to fit the heads, {len(test_sessions)} to test", flush=True)
    train = collect(model, equity, data, train_sessions, args.keep_every, 0)
    test = collect(model, equity, data, test_sessions, args.keep_every, args.exact_samples)
    print(f"{len(train['label'])} training samples, {len(test['label'])} test samples "
          f"({time.time() - started:.0f}s)", flush=True)

    groups = {"tutti": torch.ones_like(test["label"], dtype=torch.bool)}
    for i, street in enumerate(STREETS):
        groups[street.value] = test["street"] == i
    groups["ha agito"] = test["acted"]
    groups["non ancora"] = ~test["acted"]
    groups["ha agito, postflop"] = test["acted"] & (test["street"] > 0)
    groups["2 in mano"] = test["live"] == 2
    groups["3+ in mano"] = test["live"] >= 3

    results: dict = {}
    exact_mask = ~torch.isnan(test["exact"])
    for with_context in (False, True):
        for arm in ARMS:
            name = arm + ("+contesto" if with_context else "")
            x_train, x_test = inputs_of(arm, train, with_context), inputs_of(arm, test, with_context)
            centre, scale = x_train.mean(dim=0), x_train.std(dim=0).clamp_min(1e-6)
            x_train, x_test = (x_train - centre) / scale, (x_test - centre) / scale
            readings = []
            for seed in range(args.seeds):
                head = fit(x_train, train["label"], args.steps, seed)
                with torch.no_grad():
                    prediction = head(x_test).squeeze(1)
                reading = {g: explained(prediction, test["label"], m) for g, m in groups.items()}
                reading["campione esatto"] = explained(prediction, test["label"], exact_mask)
                readings.append(reading)
            results[name] = {g: [r[g] for r in readings] for g in readings[0]}
            print(f"{name:28s} tutti {np.mean(results[name]['tutti']):.4f} "
                  f"(+-{np.std(results[name]['tutti']):.4f})  ({time.time() - started:.0f}s)", flush=True)
    exact_reading = explained(test["exact"], test["label"], exact_mask)

    names = list(results)
    shown = list(groups) + ["campione esatto"]
    lines = ["=== Varianza spiegata dell'equity contro la mano vera: quale riassunto del range serve ===",
             f"rete: {args.run}; dati: {args.data} ({args.shards or 'tutti'} shard), mai visti dalla rete",
             (f"{len(train['label'])} campioni per le teste, {len(test['label'])} di test (sessioni diverse); "
              f"media di {args.seeds} semi, tra parentesi la deviazione standard tra semi (x1000)"),
             "campioni per gruppo: " + ", ".join(f"{g} {int(m.sum())}" for g, m in groups.items()), ""]
    header = f"{'braccio':28s}" + "".join(f"{g[:13]:>14s}" for g in shown)
    lines.append(header)
    for name in names:
        cells = "".join(f"{np.mean(results[name][g]):8.4f}({1000 * np.std(results[name][g]):3.1f})"
                        for g in shown)
        lines.append(f"{name:28s}{cells}")
        if name in ("oracolo", "oracolo+contesto"):
            lines.append("")
    lines.append(f"equity esatta contro il range creduto, sugli stessi {int(exact_mask.sum())} campioni: "
                 f"{exact_reading:.4f}")
    lines.append("")
    lines.append("differenze appaiate per seme (stesso seme, stesse sessioni), tutti / ha agito / ha agito postflop:")
    for suffix in ("", "+contesto"):
        for a, b in (("media+ampiezza", "media"), ("media+sd", "media"), ("media+sd", "media+ampiezza"),
                     ("media+sd+ampiezza", "media+sd")):
            cells = []
            for g in ("tutti", "ha agito", "ha agito, postflop"):
                diff = np.array(results[a + suffix][g]) - np.array(results[b + suffix][g])
                cells.append(f"{diff.mean():+.4f} (+-{diff.std():.4f})")
            lines.append(f"  {a + suffix:28s} - {b + suffix:22s} " + "   ".join(cells))
    report = "\n".join(lines)
    print(report, flush=True)
    (args.out / "report.txt").write_text(report + "\n")
    (args.out / "results.json").write_text(json.dumps({"run": str(args.run), "data": str(args.data),
                                                       "results": results, "exact": exact_reading}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
