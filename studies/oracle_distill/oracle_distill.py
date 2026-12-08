"""Distilling a model trained with the oracle into a model without it -- a study, nothing in `src/`
uses it.

The **teacher** is a published model of feature version 5 trained with oracle guiding: its beliefs
about the opponents were `(1 - s) * range + s * true hand` (`--belief-oracle-mode mix`). Here it is
frozen and fed, at every decision of the learner, the same decision with the oracle at
`--teacher-share` (the true cards come from the table, as in training), given the way
`--teacher-mode` says (`mix`, the way it was trained, or `tilt`: every opponent's range narrowed
towards its true hand to `1 - share` of its width, a range the belief network could give, so the
teacher knows more than a player but not the cards). The **student** is a fresh
network of the teacher's shape that reads only the real beliefs (`--belief-oracle 0`) and plays its
own hands (on-policy distillation: the teacher labels the states the student meets). Its update is
production PPO with the policy term weighted by `--ppo-weight` plus `beta` x KL(teacher || student),
`beta` falling linearly from `--beta` to 0 over `--beta-iterations` (0: held).

    OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=src:studies/pi_distill:studies/oracle_distill \\
        python studies/oracle_distill/oracle_distill.py --teacher T.pt --teacher-share 0.81 --beta 1 \\
        --save-at 50 100 --save-dir D/students -- <poker-train flags>

Without `--teacher` the run is production PPO (the control), still saved at `--save-at`.
Nothing reaches the shared store or ledger (`pi_distill.SHARED_WRITERS`/`ARENA_WRITERS` refused).

Every iteration with a teacher prints an `oracolo-distill` line, over the whole batch before the
update: beta, KL(T||S) overall and by street, how often the two likeliest actions agree, and the
entropy of each.

`value`: how much the oracle is worth to the teacher itself. It plays sessions against the frozen
anchors once per share (`--shares`, given as `--mode` says), the same sessions (table size, seat, opponents, cards, stacks)
for every share; bb/100 per share and the paired difference from the first.

`ratings FILE.json ...`: `rate_and_publish` results by arm and iteration (`<arm>-s<seed>/students/
student-iNNNN.pt`), against the arm `base`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from pokerlab.players.rl_agent import RLAgentPlayer
from pokerlab.rl.action_space import legal_action_mask
from pokerlab.rl.belief_inputs import NEAR_COMBOS
from pokerlab.rl.features import CARDS_DIM, STREET_DIM, card_index, encode_observation
from pokerlab.rl.ppo import (
    PPOConfig,
    TrainingBatch,
    _mean_and_sd,
    build_model_from_checkpoint,
    clipped_objective,
    grad_norm,
    save_checkpoint,
    shrink_and_perturb,
)

STREETS = ("preflop", "flop", "turn", "river")


@dataclass
class Settings:
    teacher: Path | None = None
    teacher_share: float = 0.0  # the oracle share the teacher is fed
    teacher_mode: str = "mix"  # how it is fed: `mix` or `tilt` (belief_inputs.ORACLE_MODES)
    # the control: the teacher is fed the oracle at its share, but every opponent's "true" hand is a
    # random one of the cards the learner cannot see, drawn once per hand (redrawn only if the board
    # takes one of its cards): the same kind of vectors, no information about the real cards
    teacher_placebo: bool = False
    beta: float = 0.0
    beta_iterations: int = 0  # beta falls linearly to 0 over these iterations; 0 holds it
    ppo_weight: float = 1.0
    save_at: tuple[int, ...] = ()
    save_dir: Path | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.teacher_share <= 1.0:
            raise ValueError("the teacher's share is in [0, 1]")
        if self.teacher_mode not in ("mix", "tilt"):
            raise ValueError("the teacher's oracle mode is mix or tilt")
        if self.teacher_placebo and self.teacher_share <= 0:
            raise ValueError("a placebo oracle needs a teacher share above 0")
        if self.beta < 0 or self.beta_iterations < 0 or self.ppo_weight < 0:
            raise ValueError("beta, its iterations and the PPO weight must not be negative")
        if self.beta > 0 and self.teacher is None:
            raise ValueError("a KL to the teacher needs --teacher")
        if self.save_at and self.save_dir is None:
            raise ValueError("save_at needs a save_dir")


def beta_at(settings: Settings, iteration: int) -> float:
    """The KL weight of the `iteration`-th update (1-based): `beta` at the first, falling
    linearly to 0 at iteration `beta_iterations + 1`, or held with 0 iterations."""
    if settings.beta_iterations <= 0:
        return settings.beta
    return settings.beta * max(0.0, 1.0 - (iteration - 1) / settings.beta_iterations)


def forward_kl(teacher_probs: Tensor, student_logits: Tensor) -> Tensor:
    """KL(teacher || student) per row. The student's logits are masked with a large finite
    negative and the teacher gives a masked bin exactly 0, which then adds nothing."""
    log_s = torch.log_softmax(student_logits, dim=-1)
    return (torch.xlogy(teacher_probs, teacher_probs) - teacher_probs * log_s).sum(dim=-1)


def street_of(features: Tensor) -> Tensor:
    return features[:, CARDS_DIM : CARDS_DIM + STREET_DIM].argmax(dim=-1)


@dataclass
class State:
    settings: Settings
    teacher_fn: object | None = None
    teacher_model: nn.Module | None = None
    checked: bool = False
    iteration: int = 0


STATE: State | None = None

_DECK = tuple(range(52))


def placebo_holes(true_holes: dict[int, tuple[int, int]], my_seat: int, seen: set[int],
                  previous: dict[int, tuple[int, int]] | None, rng: random.Random) -> dict[int, tuple[int, int]]:
    """Random hands in place of the opponents' true ones (card indices): mine stays, every other
    seat keeps its hand from `previous` (the same hand) unless the cards seen now take one of its
    cards, and is otherwise dealt two cards nobody visible or fake holds."""
    fake = {my_seat: true_holes[my_seat]}
    taken = set(seen) | set(true_holes[my_seat])
    for seat in sorted(true_holes):
        if seat == my_seat:
            continue
        kept = (previous or {}).get(seat)
        if kept is not None and not (set(kept) & taken):
            fake[seat] = kept
            taken |= set(kept)
    for seat in sorted(true_holes):
        if seat in fake:
            continue
        a, b = rng.sample([c for c in _DECK if c not in taken], 2)
        fake[seat] = (a, b)
        taken |= {a, b}
    return fake


def _oracle_holes(player: RLAgentPlayer, observation, state: State) -> dict[int, tuple[int, int]]:
    holes = {seat: (card_index(a), card_index(b)) for seat, (a, b) in player._deal_holes().items()}
    if not state.settings.teacher_placebo:
        return holes
    key = tuple(sorted(holes.items()))  # the deal, so one hand keeps its fake hands
    previous = getattr(player, "_placebo_holes", None) if getattr(player, "_placebo_key", None) == key else None
    seen = {card_index(c) for c in (*observation.hole_cards, *observation.community_cards)}
    # seeded by the deal and the cards seen: reproducible, different in every hand and every forked
    # copy (one rng in the parent would deal the same sequence in all of them), and no function of
    # the real cards a network could learn
    rng = random.Random(f"{key}|{sorted(seen)}")
    fake = placebo_holes(holes, observation.my_seat, seen, previous, rng)
    player._placebo_key, player._placebo_holes = key, fake
    return fake


def teacher_probabilities(player: RLAgentPlayer, observation, legal_actions, state: State) -> list[float]:
    """The teacher's distribution over the bins at this decision of the learner: the same
    observation, encoded at the learner's version with the learner's normalisers, the beliefs
    computed by the learner's own reader (the same belief network: checked at the start) with the
    oracle at the teacher's share."""
    mask = legal_action_mask(observation, legal_actions)
    big_blind, starting_stack = player._normalisers(observation)
    beliefs = None
    if player._beliefs is not None:
        oracle = None
        if state.settings.teacher_share > 0:
            oracle = (
                state.settings.teacher_share,
                _oracle_holes(player, observation, state),
                state.settings.teacher_mode,
                (NEAR_COMBOS,),
            )
        beliefs = player._beliefs(observation, big_blind, oracle)
    features = encode_observation(
        observation,
        big_blind=big_blind,
        starting_stack=starting_stack,
        legal_mask=mask,
        version=player._feature_version,
        beliefs=beliefs,
    )
    return state.teacher_fn.distribution(features, mask)


def _patched_act(original):
    def act(self, observation, legal_actions):
        state = STATE
        # Only the learner of a training collector has both: the pool's models and every rated
        # seat have neither.
        if state is None or state.teacher_fn is None or self._oracle is None or self._deal_holes is None:
            return original(self, observation, legal_actions)
        probs = teacher_probabilities(self, observation, legal_actions, state)
        callback = self._on_decision

        def tagged(record):
            record.teacher_probs = probs
            callback(record)

        self._on_decision = tagged
        try:
            return original(self, observation, legal_actions)
        finally:
            self._on_decision = callback

    act.oracle_patched = True
    return act


def _wrapped_build_batch(original):
    def build_batch(trajectories, *, device="cpu"):
        batch = original(trajectories, device=device)
        if STATE is not None and STATE.teacher_fn is not None:
            # the rows of `build_batch`, in its order (it zips the same three lists)
            rows = [
                decision.teacher_probs
                for trajectory in trajectories
                for decision, _a, _r in zip(trajectory.decisions, trajectory.advantages, trajectory.returns)
            ]
            batch.teacher_probs = torch.tensor(rows, dtype=torch.float32, device=device)
        return batch

    return build_batch


def check_teacher(student: nn.Module, teacher: nn.Module) -> None:
    """The student must read what the teacher read: the same version, the same card encoder
    and the same belief network (whose reader computes the oracle's vectors for the teacher)."""
    if student.feature_version != teacher.feature_version:
        raise ValueError(f"student reads version {student.feature_version}, teacher {teacher.feature_version}")
    for name in ("equity_encoder", "belief_net"):
        a, b = getattr(student, name, None), getattr(teacher, name, None)
        if (a is None) != (b is None):
            raise ValueError(f"{name}: present in only one of student and teacher")
        if a is None:
            continue
        sa, sb = a.state_dict(), b.state_dict()
        if sa.keys() != sb.keys() or any(not torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa):
            raise ValueError(f"{name}: the student's is not the teacher's (pass the teacher's files)")


def diagnostics(model, batch: TrainingBatch) -> dict:
    kls, agree, h_t, h_s, streets = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(batch), 8192):
            sl = slice(start, start + 8192)
            logits = model.policy_logits(batch.features[sl], batch.masks[sl])
            teacher = batch.teacher_probs[sl]
            kls.append(forward_kl(teacher, logits))
            agree.append((logits.argmax(-1) == teacher.argmax(-1)).float())
            h_t.append(-torch.xlogy(teacher, teacher).sum(-1))
            h_s.append(torch.distributions.Categorical(logits=logits).entropy())
            streets.append(street_of(batch.features[sl]))
    kl, street = torch.cat(kls), torch.cat(streets)
    return {
        "kl": float(kl.mean()),
        "agree": float(torch.cat(agree).mean()),
        "h_teacher": float(torch.cat(h_t).mean()),
        "h_student": float(torch.cat(h_s).mean()),
        "kl_by_street": {name: float(kl[street == i].mean()) for i, name in enumerate(STREETS) if (street == i).any()},
    }


def format_line(iteration: int, beta: float, before: dict) -> str:
    by_street = " ".join(f"{name} {value:.3f}" for name, value in before["kl_by_street"].items())
    return (
        f"oracolo-distill {iteration:4}: beta {beta:.3f} kl(T||S) {before['kl']:.4f} [{by_street}]"
        f"  accordo {before['agree']:.3f}  H(T) {before['h_teacher']:.3f} H(S) {before['h_student']:.3f}"
    )


def distill_update(state: State, model, optimizer, batch: TrainingBatch, config: PPOConfig) -> dict[str, float]:
    """`ppo.ppo_update` with the policy term weighted by `ppo_weight` (the entropy bonus with it)
    plus `beta` x KL(teacher || student). Without a teacher it is the production update."""
    s = state.settings
    state.iteration += 1
    iteration = state.iteration
    beta = beta_at(s, iteration) if state.teacher_fn is not None else 0.0
    teacher_on = state.teacher_fn is not None
    before = diagnostics(model, batch) if teacher_on else {}

    advantages = batch.advantages
    raw_mean = float(advantages.mean())
    raw_std = float(advantages.std()) if len(batch) > 1 else 0.0
    if config.normalize_advantages and len(batch) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
              "clip_fraction": 0.0, "teacher_kl": 0.0}
    steps = 0
    policy_norms: list[float] = []
    critic_norms: list[float] = []
    full = len(batch) - len(batch) % config.minibatch_size
    stop = full if full else len(batch)

    for _ in range(config.epochs):
        permutation = torch.randperm(len(batch), device=batch.features.device)
        for start in range(0, stop, config.minibatch_size):
            index = permutation[start : start + config.minibatch_size]
            logits = model.policy_logits(batch.features[index], batch.masks[index])
            returns = batch.returns[index]
            values, critic_losses = model.critic_terms(batch.features[index], batch.critic_extra[index], returns)
            distribution = torch.distributions.Categorical(logits=logits)
            log_ratio = distribution.log_prob(batch.actions[index]) - batch.old_log_probs[index]
            ratio = log_ratio.exp()
            policy_loss = -clipped_objective(ratio, advantages[index], config.clip_epsilon, config.dual_clip).mean()
            value_loss = critic_losses.mean()
            entropy = distribution.entropy().mean()
            loss = (
                s.ppo_weight * (policy_loss - config.entropy_coefficient * entropy)
                + config.value_coefficient * value_loss
            )
            teacher_kl = forward_kl(batch.teacher_probs[index], logits).mean() if teacher_on else None
            if teacher_on and beta > 0:
                loss = loss + beta * teacher_kl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            policy_norms.append(float(nn.utils.clip_grad_norm_(model.policy_parameters(), config.policy_max_grad_norm)))
            critic_norms.append(grad_norm(model.critic_parameters()))
            optimizer.step()
            if config.shrink_perturb:
                shrink_and_perturb(model, config.shrink_perturb)

            with torch.no_grad():
                totals["policy_loss"] += float(policy_loss)
                totals["value_loss"] += float(((values - returns) ** 2).mean())
                totals["entropy"] += float(entropy)
                totals["approx_kl"] += float(((ratio - 1) - log_ratio).mean())
                totals["clip_fraction"] += float(((ratio - 1).abs() > config.clip_epsilon).float().mean())
                if teacher_kl is not None:
                    totals["teacher_kl"] += float(teacher_kl)
            steps += 1

    stats = {name: value / max(steps, 1) for name, value in totals.items()}
    stats["grad_norm_policy"], stats["grad_norm_policy_sd"] = _mean_and_sd(policy_norms)
    stats["grad_clipped_policy"] = sum(n > config.policy_max_grad_norm for n in policy_norms) / max(steps, 1)
    stats["grad_norm_critic"], stats["grad_norm_critic_sd"] = _mean_and_sd(critic_norms)
    stats["grad_steps"] = float(steps)
    stats["adv_mean"] = raw_mean
    stats["adv_std"] = raw_std
    if teacher_on:
        print(format_line(iteration, beta, before), flush=True)
    if iteration in s.save_at:
        s.save_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(s.save_dir / f"student-i{iteration:04}.pt", model, iteration=iteration)
    return stats


def install(settings: Settings, train_module, arena_module=None) -> State:
    """Load the teacher (before any fork, so the collector's copies share it) and replace, in
    `pokerlab.rl.train`, the update, `build_batch`, the critic's factory (to check the student
    against the teacher once it exists) and every writer of the shared store and ledger."""
    global STATE
    from pi_distill import ARENA_WRITERS, SHARED_WRITERS

    from pokerlab.rl.policy import make_policy_fn

    state = State(settings)
    if settings.teacher is not None:
        teacher, _ = build_model_from_checkpoint(settings.teacher, device="cpu")
        teacher.eval()
        state.teacher_model = teacher
        state.teacher_fn = make_policy_fn(teacher, device="cpu")
    STATE = state

    original_critic_fns = train_module.make_critic_fns

    def make_critic_fns(model, equity_net, **kwargs):
        if state.teacher_model is not None and not state.checked:
            check_teacher(model, state.teacher_model)
            state.checked = True
        return original_critic_fns(model, equity_net, **kwargs)

    def refused(name):
        def writer(*args, **kwargs):
            print(f"studio: {name} non eseguito (niente nello store né nel registro condiviso)", flush=True)
            return (0, 0) if name == "run_elo_fill_in" else None

        return writer

    for name in SHARED_WRITERS:
        setattr(train_module, name, refused(name))
    if arena_module is not None:
        for name in ARENA_WRITERS:
            setattr(arena_module, name, refused(name))
    train_module.make_critic_fns = make_critic_fns
    train_module.build_batch = _wrapped_build_batch(train_module.build_batch)
    train_module.ppo_update = lambda model, optimizer, batch, config: distill_update(state, model, optimizer, batch, config)
    if not getattr(RLAgentPlayer.act, "oracle_patched", False):
        RLAgentPlayer.act = _patched_act(RLAgentPlayer.act)
    return state


# ---- value: what the oracle is worth to the teacher ----------------------------------------------


def _value_session(task):
    """One session, played once per share from the same seeds: the teacher's bb won in each."""
    from pokerlab.rl.policy import make_policy_fn
    from pokerlab.rl.rollout import TableBank

    index, spec = task
    torch.set_num_threads(1)
    mix = spec["mix"]
    rng = random.Random(spec["seed"] * 1_000_003 + index)
    size = mix.draw_size(rng)
    hero_seat = rng.randrange(size)
    opponents = rng.sample(spec["anchors"], size - 1)
    deal_seed, stack_seed, torch_seed = rng.random(), rng.random(), rng.randrange(2**31)
    cache = _value_session.cache
    for path in opponents:
        if path not in cache:
            model, _ = build_model_from_checkpoint(path, device="cpu")
            cache[path] = make_policy_fn(model, device="cpu")
    results = {}
    for share in spec["shares"]:
        bank = TableBank(mix, random.Random(deal_seed), stack_rng=random.Random(stack_seed))
        proxies = bank.seats(size)
        others = iter(opponents)
        for seat in range(size):
            if seat == hero_seat:
                proxies[seat].inner = RLAgentPlayer(
                    "hero", "hero", policy_fn=_value_session.teacher_fn, big_blind=mix.big_blind,
                    starting_stack=mix.starting_stack, deal_holes=lambda bank=bank: bank.hole_cards,
                    oracle=lambda share=share: (share, spec["mode"], (NEAR_COMBOS,)),
                )
            else:
                proxies[seat].inner = RLAgentPlayer(
                    f"a{seat}", f"a{seat}", policy_fn=cache[next(others)], big_blind=mix.big_blind,
                    starting_stack=mix.starting_stack,
                )
        torch.manual_seed(torch_seed)
        deltas = bank.play_session(size, spec["hands"])
        results[str(share)] = deltas[hero_seat] / mix.big_blind
    return {"index": index, "size": size, "bb": results}


_value_session.cache = {}
_value_session.teacher_fn = None


def value_main(argv: list[str]) -> int:
    import multiprocessing

    from pokerlab.rl.policy import make_policy_fn
    from pokerlab.rl.table_mix import TableMix

    parser = argparse.ArgumentParser(prog="oracle_distill.py value")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shares", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--mode", choices=("mix", "tilt"), default="mix")
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("checkpoints/benchmark"))
    parser.add_argument("--table-weights", type=float, nargs=8, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    teacher, _ = build_model_from_checkpoint(args.model, device="cpu")
    teacher.eval()
    _value_session.teacher_fn = make_policy_fn(teacher, device="cpu")
    spec = {
        "mix": TableMix(weights=tuple(args.table_weights)),
        "seed": args.seed,
        "shares": args.shares,
        "mode": args.mode,
        "hands": args.hands,
        "anchors": sorted(str(p) for p in args.benchmark_dir.glob("*.pt")),
    }
    results = []
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for n, result in enumerate(pool.imap_unordered(_value_session, [(i, spec) for i in range(args.sessions)]), 1):
            results.append(result)
            if n % 10 == 0 or n == args.sessions:
                print(f"{n}/{args.sessions} sessioni | " + format_value(results, args.shares, args.hands), flush=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"model": str(args.model), "shares": args.shares, "mode": args.mode,
                                     "hands": args.hands,
                                     "sessions": sorted(results, key=lambda r: r["index"])}, indent=1))
    return 0


def format_value(results: list[dict], shares: list[float], hands: int) -> str:
    """bb/100 per share (mean over sessions +- se), and each share's paired difference from the first."""
    def per100(values):
        n = len(values)
        mean = sum(values) / n * 100 / hands
        se = (sum((v * 100 / hands - mean) ** 2 for v in values) / (n - 1)) ** 0.5 / math.sqrt(n) if n > 1 else float("nan")
        return mean, se

    parts = []
    first = str(shares[0])
    for share in shares:
        key = str(share)
        mean, se = per100([r["bb"][key] for r in results])
        part = f"quota {share:g}: {mean:+.1f} +- {se:.1f}"
        if key != first:
            diff, dse = per100([r["bb"][key] - r["bb"][first] for r in results])
            part += f" (vs {shares[0]:g}: {diff:+.1f} +- {dse:.1f})"
        parts.append(part)
    return "; ".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", type=Path, default=None)
    parser.add_argument("--teacher-share", type=float, default=0.0)
    parser.add_argument("--teacher-mode", choices=("mix", "tilt"), default="mix")
    parser.add_argument("--teacher-placebo", action="store_true")
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--beta-iterations", type=int, default=0)
    parser.add_argument("--ppo-weight", type=float, default=1.0)
    parser.add_argument("--save-at", type=int, nargs="*", default=[])
    parser.add_argument("--save-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "value":
        return value_main(argv[1:])
    if argv and argv[0] == "ratings":
        from pi_distill import format_ratings, group_ratings

        results = [r for f in argv[1:] for r in json.loads(Path(f).read_text())]
        print(format_ratings(group_ratings(results)))
        return 0
    split = argv.index("--") if "--" in argv else len(argv)
    args = build_parser().parse_args(argv[:split])
    rest = argv[split + 1 :]
    settings = Settings(
        teacher=args.teacher,
        teacher_share=args.teacher_share,
        teacher_mode=args.teacher_mode,
        teacher_placebo=args.teacher_placebo,
        beta=args.beta,
        beta_iterations=args.beta_iterations,
        ppo_weight=args.ppo_weight,
        save_at=tuple(args.save_at),
        save_dir=args.save_dir,
    )
    from pokerlab.rl import global_arena, train

    install(settings, train, global_arena)
    print(f"oracolo-distill: {settings}", flush=True)
    sys.argv = ["poker-train", *rest, "--no-global-elo"]
    train.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
