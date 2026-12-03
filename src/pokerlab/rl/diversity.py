"""How differently models play, and which ones the pruning can do without (`global_arena._eliminate`).

**A model's signature** is what it would do at a fixed set of decisions, the *probes*: for each,
the square root of its probability of every action bin (`ACTION_DIM`), so two models are as far
apart as their policies are. The distance between two models is the mean over the probes of the
Hellinger distance between their two distributions,

    d(a, b) = mean_probe ( 1 - sum_bin sqrt(p_a * p_b) )            in [0, 1],

0 for two models that play every probe alike. With the signatures as rows it is
`1 - <sig_a, sig_b> / probes`: a matrix product, so the distances of thousands of models are cheap.

- **The probes** are decisions of real hands (`Observation`, legal actions), drawn from sessions of
  the store's models at the training mixture with their statistics on (`studies/agents/
  diversity_study.py probes`), kept in one file for the whole fleet (`[pruning] diversity_probes`).
  A signature means something only against the probes it was taken on, so signatures are kept per
  probe file (`signature_dir`: its fingerprint names the directory). Every model reads a probe at
  its own feature version; one of version 5 with the table's memory empty (every player unseen).
- **Signatures are written once** per model (a published model never changes), as `.npy` files
  under the global directory. Every supervisor starts a process of its own at each generation
  (`python -m pokerlab.rl.diversity`, `main`) that computes the ones missing while its workers
  train, so the store is signed by the time the pruning needs it; the pruning computes what is
  still missing within a cap (`global_arena._eliminate`), the study all at once.
- **A version-5 model's beliefs are the same for every model on the same belief network**: they
  come from the frozen belief network and equity encoder alone, never from the policy, so
  `model_signature` computes them once per probe file and network (`beliefs_key`) and reuses them.
  Measured: a version-5 signature costs ~35 s on its own (the belief at 10,000 decisions), ~1.5 s
  with the beliefs at hand, as a version-3 one.
- **Many models**: above `MAX_NUMBERS` the selection reads every model on the same fixed subset of
  the probes (`probe_subset`), so a worker never holds more than ~200 MB of signatures.
- **Who goes** (`redundant_models`): the pruning keeps the `protect_top` best-rated models whatever
  they play, and among the rest removes, one at a time, the model nearest to any other still
  standing (protected or not), so what is left is as spread out as the count allows; when the
  nearest two are both removable the lower-rated goes. A near-copy of a model in the top 100 is the
  first to go, a model unlike anything else the last.

Pure Python at import: numpy and torch are imported where they are used, so `global_arena` can
import this without either (the torch-free CLIs and the ordinary test suite).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

SIGNATURES_DIRNAME = "signatures"
DEFAULT_PROBES = "diversity/probes-v2.pkl"
DEFAULT_PROTECT_TOP = 100
# Signatures `backfill_signatures` computes when it is not told how many: each is a model loaded
# and asked the probes, ~1.5 s (a version-5 one ~35 s the first time a belief network is met).
BACKFILL_PER_GENERATION = 100


# ---- probes ------------------------------------------------------------------------------


def save_probes(probes: Sequence[tuple[Any, list]], path: str | Path) -> None:
    """`(Observation, legal actions)` pairs, the table's memory left out (it is the table's)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [(replace(observation, seat_memory=None), list(legal)) for observation, legal in probes]
    partial = path.with_name("." + path.name + ".partial")
    partial.write_bytes(pickle.dumps(cleaned, protocol=pickle.HIGHEST_PROTOCOL))
    partial.rename(path)


def load_probes(path: str | Path) -> list[tuple[Any, list]]:
    return pickle.loads(Path(path).read_bytes())


def probes_fingerprint(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def signature_dir(global_dir: str | Path, probes_path: str | Path) -> Path:
    return Path(global_dir) / SIGNATURES_DIRNAME / probes_fingerprint(probes_path)


# ---- signatures (torch) ---------------------------------------------------------------------


def beliefs_key(model: Any) -> str | None:
    """What a model's beliefs depend on: a digest of its belief network and equity encoder, both
    frozen and copied into every version-5 model built on one file. Two models with the same key
    read every probe with the same beliefs, whatever their policies. None without a belief."""
    if getattr(model, "belief_net", None) is None:
        return None
    digest = hashlib.sha1()
    for prefix, module in (("belief", model.belief_net), ("encoder", model.equity_encoder)):
        for name, tensor in module.state_dict().items():
            digest.update(f"{prefix}.{name}:{tuple(tensor.shape)}:{tensor.dtype};".encode())
            digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def model_signature(model: Any, probes: Sequence[tuple[Any, list]], *, big_blind: int,
                    starting_stack: int, batch: int = 512, beliefs_cache: dict | None = None):
    """The model's signature on `probes`: `(len(probes), ACTION_DIM)` float32, the square roots of
    its action probabilities, as it reads each probe at its own feature version.

    `beliefs_cache` (a dict the caller keeps across models of one probe list): a version-5 model's
    beliefs at every probe are looked up there by `beliefs_key`, and computed and kept the first
    time. Without it they are computed afresh, which is most of a version-5 signature's cost."""
    import numpy as np
    import torch

    from pokerlab.rl.action_space import legal_action_mask
    from pokerlab.rl.features import encode_observation

    reader = model.belief_reader()
    known = None
    if reader is not None and beliefs_cache is not None:
        key = beliefs_key(model)
        known = beliefs_cache.get(key)
        if known is None:
            known = beliefs_cache[key] = [reader(observation, big_blind) for observation, _legal in probes]
    rows, masks = [], []
    for index, (observation, legal) in enumerate(probes):
        mask = legal_action_mask(observation, legal)
        if reader is None:
            beliefs = None
        elif known is not None:
            beliefs = known[index]
        else:
            beliefs = reader(observation, big_blind)
        rows.append(encode_observation(observation, big_blind=big_blind, starting_stack=starting_stack,
                                       legal_mask=mask, version=model.feature_version, beliefs=beliefs))
        masks.append(mask)
    found = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            logits = model.policy_logits(torch.tensor(rows[start : start + batch], dtype=torch.float32),
                                         torch.tensor(masks[start : start + batch], dtype=torch.bool))
            found.append(torch.softmax(logits, dim=-1).sqrt())
    return np.asarray(torch.cat(found).numpy(), dtype=np.float32)


def save_signature(directory: Path, label: str, signature) -> None:
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    # Named by the process too: two machines may compute the same signature at once, and a shared
    # partial file would interleave their writes. The rename is atomic either way.
    partial = directory / f".{label}.{_host()}-{os.getpid()}.partial.npy"
    np.save(partial, signature.astype(np.float16))
    partial.rename(directory / f"{label}.npy")


def _host() -> str:
    import socket

    return socket.gethostname().split(".")[0]


def load_signatures(directory: Path, labels: Sequence[str], subset=None) -> dict[str, Any]:
    """The signatures of `labels` that exist, as float32, cut to the probes of `subset` if given
    (`probe_subset`), so only the subset is ever held."""
    import numpy as np

    found = {}
    for label in labels:
        path = directory / f"{label}.npy"
        if path.is_file():
            try:
                signature = np.load(path, mmap_mode="r")
                found[label] = np.asarray(signature if subset is None else signature[subset], dtype=np.float32)
            except (OSError, ValueError):
                continue  # half written by a reader that died: computed again next time
    return found


def backfill_signatures(
    directory: Path,
    probes_path: str | Path,
    candidates: Sequence[tuple[str, Path]],
    *,
    big_blind: int,
    starting_stack: int,
    limit: int | None = BACKFILL_PER_GENERATION,
    seconds: float | None = None,
    on_skip: Callable[[str, str], None] | None = None,
    on_written: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Compute and save the signatures `candidates` `(label, checkpoint)` lack, in their order: at
    most `limit` of them (None: all) and, with `seconds`, none started after that long. A signature
    another process wrote meanwhile is not computed again, and a checkpoint that cannot be loaded
    is reported and skipped. The beliefs are shared between the models (`model_signature`).
    Returns how many were written."""
    missing = [(label, path) for label, path in candidates if not (directory / f"{label}.npy").is_file()]
    if not missing or (limit is not None and limit <= 0):
        return 0
    from pokerlab.rl.ppo import build_model_from_checkpoint

    started = clock()
    probes = load_probes(probes_path)
    beliefs: dict = {}
    written = tried = 0
    for label, path in missing:
        if limit is not None and tried >= limit:
            break
        if seconds is not None and clock() - started >= seconds:
            break
        if (directory / f"{label}.npy").is_file():
            continue  # computed by another machine since the list was made
        tried += 1
        try:
            model, _checkpoint = build_model_from_checkpoint(path, device="cpu")
        except Exception as error:  # noqa: BLE001 - a broken or foreign file is skipped, not fatal
            if on_skip is not None:
                on_skip(label, str(error))
            continue
        save_signature(directory, label, model_signature(model, probes, big_blind=big_blind,
                                                         starting_stack=starting_stack, beliefs_cache=beliefs))
        written += 1
        if on_written is not None:
            on_written(label)
    return written


# ---- distances and selection (numpy) --------------------------------------------------------


def distance_matrix(signatures: Sequence[Any]):
    """`d(a, b)` for every pair of `signatures` (each `(probes, ACTION_DIM)`): `(n, n)` float32."""
    import numpy as np

    stacked = np.stack([s.reshape(-1) for s in signatures]).astype(np.float32)
    probes = signatures[0].shape[0]
    found = 1.0 - (stacked @ stacked.T) / probes
    np.fill_diagonal(found, 0.0)
    return np.clip(found, 0.0, 1.0)


# The most numbers (models x probes x bins) the selection holds at once: above it each model is
# read on a fixed random subset of the probes, as many as fit (10,000 models of 10,000 probes would
# otherwise be 4.4 GB of float32). The distance is a mean over probes, and on the first study two
# halves of 2,000 probes ranked the pairs alike (correlation 0.988), so a subset loses little.
MAX_NUMBERS = 50_000_000


def probe_subset(models: int, probes: int, bins: int, limit: int = MAX_NUMBERS):
    """The probes the selection reads when `models` signatures of `probes` x `bins` are too many:
    None (all of them) when they fit, else a fixed random subset, sorted."""
    import numpy as np

    keep = limit // max(models * bins, 1)
    if keep >= probes:
        return None
    return np.sort(np.random.default_rng(0).choice(probes, size=max(keep, 1), replace=False))


def redundant_models(
    labels: Sequence[str],
    signatures: Sequence[Any],
    *,
    removable: set[str],
    count: int,
    ratings: dict[str, float],
) -> list[str]:
    """Up to `count` of the `removable` labels, in the order they would go: each time, the
    removable model nearest to any other model still standing (protected or not); when that
    nearest model is removable too, the lower-rated of the two (then the label, for a fixed order).

    `labels[i]` has signature `signatures[i]` (`(probes, bins)`, or already cut to the probes of
    `probe_subset`); a label not in `removable` is kept whatever happens and only counts as a
    neighbour. No distance matrix is held: each model's nearest neighbour is found in blocks and
    found again only when its neighbour goes."""
    import numpy as np

    if count <= 0 or not removable or len(labels) < 2:
        return []
    probes = signatures[0].shape[0]
    stacked = np.stack([s.reshape(-1).astype(np.float32) for s in signatures])
    squares = (stacked * stacked).sum(axis=1)
    n = len(labels)
    alive = np.ones(n, dtype=bool)
    can_go = np.array([label in removable for label in labels])

    def nearest_of(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # d = |a - b|^2 / (2 * probes) = 1 - <a, b> / probes (each probe's row has norm 1)
        found_index = np.empty(len(rows), dtype=np.int64)
        found_distance = np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), 1024):
            block = rows[start : start + 1024]
            d = (squares[block, None] + squares[None, :] - 2 * stacked[block] @ stacked.T) / (2 * probes)
            d[np.arange(len(block)), block] = np.inf
            d[:, ~alive] = np.inf
            found_index[start : start + len(block)] = d.argmin(axis=1)
            found_distance[start : start + len(block)] = d.min(axis=1)
        return found_index, found_distance

    nearest, distance = nearest_of(np.arange(n))
    gone: list[str] = []

    def key(i: int) -> tuple[float, str]:
        return (ratings.get(labels[i], 0.0), labels[i])

    while len(gone) < count and (alive & can_go).any() and alive.sum() > 1:
        candidates = np.flatnonzero(alive & can_go)
        best = int(candidates[int(distance[candidates].argmin())])
        other = int(nearest[best])
        victim = other if can_go[other] and key(other) < key(best) else best
        alive[victim] = False
        gone.append(labels[victim])
        stale = np.flatnonzero(alive & (nearest == victim))
        if stale.size:
            nearest[stale], distance[stale] = nearest_of(stale)
    return gone


def probe_sample(probes: Sequence[Any], count: int, seed: int = 0) -> list[Any]:
    """`count` of `probes` (all if fewer), the same ones for a given seed."""
    if count >= len(probes):
        return list(probes)
    return random.Random(seed).sample(list(probes), count)


# ---- the supervisor's backfill (`python -m pokerlab.rl.diversity`) ---------------------------

# How often the backfill reports how far it has got, in signatures.
REPORT_EVERY = 50


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute the signatures the store's models lack, for the pruning by diversity "
        "(started by every poker-loop supervisor at each generation)."
    )
    parser.add_argument("--root", type=Path, default=Path("checkpoints"),
                        help="the directory holding models/ (the loop's --global-root)")
    parser.add_argument("--global-dir", type=Path, default=Path("checkpoints/global"))
    parser.add_argument("--probes", type=Path, default=Path(DEFAULT_PROBES))
    parser.add_argument("--limit", type=int, default=None, help="at most this many signatures (default: all)")
    parser.add_argument("--seed", type=int, default=None,
                        help="the order the models are taken in (default: random, so machines running "
                        "at once mostly compute different ones)")
    parser.add_argument("--nice", type=int, default=0, help="lower this process's priority by this much")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.nice:
        try:
            os.nice(args.nice)
        except OSError:
            pass
    if not args.probes.is_file():
        print(f"firme: nessun file di probe in {args.probes}, niente da calcolare", flush=True)
        return 0
    import torch

    from pokerlab.rl.global_arena import discover_population
    from pokerlab.rl.table_mix import TableMix

    torch.set_num_threads(1)
    candidates = [(c.label, c.path) for c in discover_population(args.root)]
    random.Random(args.seed).shuffle(candidates)
    directory = signature_dir(args.global_dir, args.probes)
    missing = sum(1 for label, _path in candidates if not (directory / f"{label}.npy").is_file())
    print(f"firme: {len(candidates)} modelli nello store, {missing} senza firma; cartella {directory}",
          flush=True)
    started = time.monotonic()
    done = [0]

    def written(_label: str) -> None:
        done[0] += 1
        if done[0] % REPORT_EVERY == 0:
            print(f"firme: {done[0]} calcolate in {(time.monotonic() - started) / 60:.1f} min", flush=True)

    mix = TableMix()
    count = backfill_signatures(
        directory, args.probes, candidates, big_blind=mix.big_blind, starting_stack=mix.starting_stack,
        limit=args.limit, on_written=written,
        on_skip=lambda label, why: print(f"firme: saltato {label}: {why}", flush=True),
    )
    print(f"firme: fatto, {count} calcolate in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
