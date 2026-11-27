"""The policy given its equity against every opponent's believed range -- a study, nothing in `src/` uses it.

The test against a bot that shoves every hand (`checkpoints/studies/allin_bot/`) found the #1's
belief reading the shover right within ten hands (a range as wide as a random hand) and its policy
sorting its own hands well by equity, but calling from the wrong threshold: below 0.40 at 10-25 bb,
around 0.56 at 100 bb, where 0.45-0.50 is right. The policy is given my card encoder and the
range's mean and width; the comparison of the two it has to learn. Here it is handed the result: per
opponent slot (1-8, relative to me as the seat blocks are), my heads-up equity against the range the
belief holds, sum over the 1326 combos of p(combo) x equity(my hand vs combo).

The equity against each combo is the equity network's own (`[network] equity_model`, its encoder
over the two players, then its head), with each player's token computed with the suits in
canonical order from that player's cards and the board (the order the policy's encoder uses), not
the order of the whole deal the network was trained with: an approximation, measured below
(`check`). The combos' tokens are the belief reader's own per-board encoder pass (kept before its
layer norm), so the cost is the network's two-token encoder and head over 1326 rows per opponent.

A network reads them through `K` more inputs in the first layer of each trunk, inserted before the
encoder's latent (policy) and the equities (critic), with zero weights: widened, it plays exactly as
before (`widen`). The features carry the numbers after the legal mask. A widened checkpoint keeps
`obs_dim` and is told apart by the width of `trunk.0.weight`; `install()` makes
`build_model_from_checkpoint` widen such a network before loading it, so `rate_and_publish.py`,
the shover test and `pi_distill.py` play it when run through `run.py`.

    PYTHONPATH=src:studies/pi_distill:studies/range_equity python studies/range_equity/run.py \\
        studies/pi_distill/pi_distill.py --range-equity ...   (see run.py)
"""
from __future__ import annotations

import math
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

K = 8  # opponent slots 1..8
CACHE = 50_000


def _equity_net(path: str | Path):
    from pokerlab.rl.equity_net import equity_net_from_checkpoint, load_equity_checkpoint

    net = equity_net_from_checkpoint(load_equity_checkpoint(path))
    net.eval().requires_grad_(False)
    if net.arch != "attn":
        raise SystemExit("range equity: only the attn equity network is supported")
    return net


class RangeEquity:
    """`(my raw token (32,), combos' raw tokens (1326, 32), p (n, 1326))` -> my equity against
    each of the n ranges. The per-combo equities are remembered by (my cards, board)."""

    def __init__(self, path: str | Path) -> None:
        self.net = _equity_net(path)
        self.cache: OrderedDict = OrderedDict()

    def against_combos(self, key, mine: Tensor, combos: Tensor) -> Tensor:
        found = self.cache.get(key)
        if found is not None:
            return found
        with torch.inference_mode():
            tokens = torch.stack([mine.expand(combos.shape[0], -1), combos], dim=1)
            joint = self.net.norm(self.net.encoder(tokens))
            share = torch.softmax(self.net.head(joint).squeeze(-1), dim=-1)[:, 0]
        if len(self.cache) >= CACHE:
            self.cache.popitem(last=False)
        self.cache[key] = share
        return share


_RANGE_EQUITY: dict[str, RangeEquity] = {}


def range_equity(path: str | Path) -> RangeEquity:
    key = str(path)
    if key not in _RANGE_EQUITY:
        _RANGE_EQUITY[key] = RangeEquity(path)
    return _RANGE_EQUITY[key]


# ---- the network -------------------------------------------------------------------------------


def _insert_columns(linear: nn.Linear, at: int, count: int) -> nn.Linear:
    wide = nn.Linear(linear.in_features + count, linear.out_features, device=linear.weight.device)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:, :at] = linear.weight[:, :at]
        wide.weight[:, at + count:] = linear.weight[:, at:]
        wide.bias.copy_(linear.bias)
    return wide


def widen(model, count: int = K) -> None:
    """`count` more inputs before the latent (policy trunk) and the equities (critic trunk),
    weights zero: the network plays exactly as before."""
    from pokerlab.rl.features import CARDS_DIM

    if getattr(model, "range_equity", 0):
        return
    at = model.obs_dim - CARDS_DIM
    model.trunk[0] = _insert_columns(model.trunk[0], at, count)
    model.value_trunk[0] = _insert_columns(model.value_trunk[0], at, count)
    model.range_equity = count


def pad_state(state: dict, obs_dim: int, count: int = K) -> dict:
    """A checkpoint's state for a widened network: zero columns where `widen` puts them."""
    from pokerlab.rl.features import CARDS_DIM

    at = obs_dim - CARDS_DIM
    state = dict(state)
    for key in ("trunk.0.weight", "value_trunk.0.weight"):
        w = state[key]
        state[key] = torch.cat([w[:, :at], w.new_zeros(w.shape[0], count), w[:, at:]], dim=1)
    return state


def widened_by(checkpoint: dict) -> int:
    from pokerlab.rl.features import CARDS_DIM

    expected = checkpoint["obs_dim"] - CARDS_DIM + checkpoint["equity"]["latent"]
    return checkpoint["model"]["trunk.0.weight"].shape[1] - expected


def pad_checkpoint(source: str | Path, target: str | Path, count: int = K) -> None:
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if widened_by(checkpoint):
        raise SystemExit(f"{source} is already widened")
    checkpoint["model"] = pad_state(checkpoint["model"], checkpoint["obs_dim"], count)
    checkpoint["optimizer"] = None
    torch.save(checkpoint, target)


# ---- the patches ---------------------------------------------------------------------------------


def _replace_everywhere(module, name: str, new) -> None:
    original = getattr(module, name)
    setattr(module, name, new)
    for other in list(sys.modules.values()):
        if other is not None and getattr(other, name, None) is original:
            setattr(other, name, new)


def install(equity_path: str | Path = "equity_evaluator/distill-lat32_h256_h1.pt",
            train_module=None, widen_new: bool = False) -> None:
    """Patch the belief reader (keep each decision's ranges), the agent's features (append the
    equities when its model is widened), the checkpoint loader (widen what was saved widened) and,
    with `widen_new`, `train.build_network` (every network built is widened)."""
    from pokerlab.players.rl_agent import RLAgentPlayer
    from pokerlab.rl import belief as belief_module
    from pokerlab.rl import ppo
    from pokerlab.rl.equity_net import canonical_suits
    from pokerlab.rl.features import card_index
    from pokerlab.rl.policy import PokerActorCritic

    if getattr(install, "done", False):
        return
    install.done = True
    reader_class = belief_module.BeliefReader
    net_class = belief_module.BeliefNet

    original_query = net_class.query_of

    def query_of(self, summary, static, board, memory):
        queries = original_query(self, summary, static, board, memory)
        self._last_queries = queries
        return queries

    net_class.query_of = query_of

    def _combos(self, board):
        found = self._boards.get(board)
        if found is None:
            if len(self._boards) >= belief_module.BOARD_CACHE_SIZE:
                self._boards.pop(next(iter(self._boards)))
                self._raw.pop(next(iter(self._raw)))
            planes = belief_module.card_planes(torch.tensor([list(board) or [-1]], device=self.device))
            own, shared = canonical_suits(self._combo_planes.unsqueeze(1), planes.expand(belief_module.NUM_COMBOS, -1))
            with torch.no_grad():
                raw = self.encoder.phi(torch.cat([own.squeeze(1), shared], dim=-1))
            phi = functional.layer_norm(raw, (self.encoder.latent,))
            scores = (self.model.belief.combo_features(phi).T / math.sqrt(self.model.belief.rank)).contiguous()
            found = (phi, scores)
            self._boards[board] = found
            self._raw[board] = raw
        self._last_board = board
        return found

    # `_boards` is one cache shared by every reader on the same weights (`belief.shared_board_cache`),
    # so `_raw`, filled and emptied beside it, is shared the same way.
    raw_caches: dict[int, dict] = {}

    def reader_init(original):
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self._raw = raw_caches.setdefault(id(self._boards), {})
        return init

    reader_class.__init__ = reader_init(reader_class.__init__)
    reader_class._combos = _combos

    original_call = reader_class.__call__

    def call(self, observation, big_blind, oracle=None):
        vectors = original_call(self, observation, big_blind, oracle)
        if vectors and getattr(self, "range_equity_path", None):
            board = self._last_board
            _, scores = self._boards[board]
            known = [card_index(c) for c in observation.hole_cards] + list(board)
            with torch.inference_mode():
                logits = (self.model.belief._last_queries @ scores).masked_fill(
                    self._holds[known].any(dim=0), belief_module.MASK_FILL)
                p = torch.softmax(logits, dim=-1)
            self._last_ranges = (observation, list(vectors), p, board)
        return vectors

    reader_class.__call__ = call

    original_reader = PokerActorCritic.belief_reader

    def belief_reader(self, device="cpu"):
        reader = original_reader(self, device)
        if reader is not None and getattr(self, "range_equity", 0):
            reader.range_equity_path = str(equity_path)
            reader.range_equity_count = self.range_equity
        return reader

    PokerActorCritic.belief_reader = belief_reader

    original_features = RLAgentPlayer.features_for

    def features_for(self, observation, legal_actions):
        features, mask = original_features(self, observation, legal_actions)
        reader = self._beliefs
        count = getattr(reader, "range_equity_count", 0) if reader is not None else 0
        if not count:
            return features, mask
        extra = [0.0] * count
        last = getattr(reader, "_last_ranges", None)
        if last is not None and last[0] is observation:
            _, targets, p, board = last
            calc = range_equity(reader.range_equity_path)
            hole = tuple(sorted(card_index(c) for c in observation.hole_cards))
            raw_combos = reader._raw[board]
            planes = belief_module.card_planes(torch.tensor([list(hole)], device=reader.device))
            board_planes = belief_module.card_planes(torch.tensor([list(board) or [-1]], device=reader.device))
            own, shared = canonical_suits(planes.unsqueeze(1), board_planes)
            with torch.no_grad():
                mine = reader.encoder.phi(torch.cat([own.squeeze(1), shared], dim=-1))[0]
            shares = calc.against_combos((hole, board), mine, raw_combos)
            values = (p @ shares).tolist()
            seats = list(observation.seats)
            my_index = next(i for i, s in enumerate(seats) if s.seat == observation.my_seat)
            slot_of = {s.seat: (i - my_index) % len(seats) for i, s in enumerate(seats)}
            for seat, value in zip(targets, values):
                slot = slot_of[seat]
                if 1 <= slot <= count:
                    extra[slot - 1] = value
        return features + extra, mask

    RLAgentPlayer.features_for = features_for
    # `act` encodes through `features_for`? It builds the features itself in this build: route it.
    original_act = RLAgentPlayer.act
    if "features_for(observation, legal_actions)" not in _source(original_act):
        raise SystemExit("range equity: RLAgentPlayer.act no longer goes through features_for")

    original_build = ppo.build_model_from_checkpoint

    def build_model_from_checkpoint(path, *, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        count = widened_by(checkpoint)
        if not count:
            return original_build(path, device=device)
        ppo.check_compatible(checkpoint, str(path))
        model = PokerActorCritic(
            **ppo.checkpoint_shape(checkpoint),
            equity=checkpoint["equity"],
            feature_version=checkpoint["feature_version"],
            critic=ppo.critic_of(checkpoint),
            belief=checkpoint.get("belief"),
        )
        widen(model, count)
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, checkpoint

    _replace_everywhere(ppo, "build_model_from_checkpoint", build_model_from_checkpoint)

    if widen_new:
        if train_module is None:
            raise ValueError("widen_new needs the train module")
        original_network = train_module.build_network

        def build_network(args, mix):
            model = original_network(args, mix)
            widen(model)
            print(f"range equity: rete allargata di {K} ingressi (pesi a zero)", flush=True)
            return model

        train_module.build_network = build_network


def _source(function) -> str:
    import inspect

    return inspect.getsource(function)


# ---- the check -----------------------------------------------------------------------------------


def check(equity_table: str | Path, equity_path: str | Path = "equity_evaluator/distill-lat32_h256_h1.pt") -> None:
    """Preflop, a uniform range over the combos my cards leave: the mean of the per-combo equities
    against the Monte Carlo equity against a random hand (`allin_bot/equity.json`), per class."""
    import json

    from pokerlab.rl.belief_inputs import COMBO_CARDS
    from pokerlab.rl.equity_net import canonical_suits, encoder_config, load_encoder_weights, load_equity_checkpoint
    from pokerlab.rl.equity_net import EquityEncoder

    table = json.loads(Path(equity_table).read_text())
    saved = load_equity_checkpoint(equity_path)
    encoder = EquityEncoder(**encoder_config(saved))
    load_encoder_weights(encoder, saved)
    calc = range_equity(equity_path)
    combo_planes = torch.zeros(1326, 52)
    cards = torch.tensor(COMBO_CARDS)
    combo_planes[torch.arange(1326), cards[:, 0]] = 1
    combo_planes[torch.arange(1326), cards[:, 1]] = 1
    empty = torch.zeros(1326, 52)
    own, shared = canonical_suits(combo_planes.unsqueeze(1), empty)
    with torch.no_grad():
        raw = encoder.phi(torch.cat([own.squeeze(1), shared], dim=-1))
    ranks = "23456789TJQKA"
    errors = []
    for index, (a, b) in enumerate(COMBO_CARDS):
        ra, rb = a % 13, b % 13
        hi, lo = max(ra, rb), min(ra, rb)
        cls = ranks[hi] * 2 if hi == lo else ranks[hi] + ranks[lo] + ("s" if a // 13 == b // 13 else "o")
        shares = calc.against_combos(((a, b), ()), raw[index], raw)
        free = ~((cards == a) | (cards == b)).any(dim=1)
        errors.append((float(shares[free].mean()) - table[cls], cls))
    absolute = [abs(e) for e, _ in errors]
    print(f"preflop, equity contro una mano casuale: rete - Monte Carlo, media {sum(e for e, _ in errors)/len(errors):+.4f}, "
          f"errore assoluto medio {sum(absolute)/len(absolute):.4f}, massimo {max(absolute):.4f}")
    worst = sorted(errors, key=lambda e: -abs(e[0]))[:8]
    print("  peggiori: " + ", ".join(f"{c} {e:+.3f}" for e, c in worst))


if __name__ == "__main__":
    check(sys.argv[1])
