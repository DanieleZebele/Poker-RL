# pokerlab — notes for future Claude Code sessions

## What this project is

A No-Limit Texas Hold'em engine built as the foundation for a future
reinforcement-learning poker project. Five sections:

1. **Game engine** (`src/pokerlab/engine/`, `cards/`, `evaluator/`) — **implemented and tested.**
   Configurable players (2-9), stacks, blinds; full betting logic including
   side pots and the min-raise/short-all-in edge case; JSONL hand history.
2. **Players** (`src/pokerlab/players/`) — **implemented and tested.**
   `GuiPlayer` (the human at the GUI) and `RLAgentPlayer`. Every non-human seat
   is a trained model given by `model:<path>` (`cli/play.py::build_players`,
   `discover_trained_models`); with no spec given they cycle through the
   best-rated models found across every machine's pool, and with no trained
   model on disk seating a non-human seat raises a clear error. There is no
   terminal player and no `poker-play` command any more (both removed, with
   `rl/env.py`, as unused); `cli/play.py` is what is left: the model discovery
   and seat building the GUI uses.
3. **RL training** (`src/pokerlab/rl/`, `players/rl_agent.py`) —
   **implemented and tested.** Observation encoding, discrete action space +
   legal-action mask, `RLAgentPlayer`, trajectory collection with GAE, a
   PyTorch actor-critic, self-play PPO with an opponent pool, checkpointing,
   evaluation in bb/100, and the `poker-train`
   CLI. Requires the `rl` extra. See "RL" below.
4. **Live table vision** (`src/pokerlab/vision/`) — **implemented.** Screen
   capture (`mss`), a mouse-drag region selector, zones saved to
   `vision_data/regions.json`, a screen of its own ("Collect vision data" on the
   main menu) that collects labelled crops, and recognisers for cards, the
   dealer button, seat states, bets, the pot and stacks that fill the spot
   screen. Requires the `vision` extra (opencv-python/numpy/mss). See "Vision"
   below.
5. **GUI for live testing** (`src/pokerlab/gui/`, `players/gui.py`) —
   **implemented.** A Tkinter desktop app (`poker-gui`): a setup screen
   (players/stack/blinds/hands/bot selection, offering trained models the
   same way the CLI does) and a table screen (seats, board, pot, hole cards,
   action buttons, hand-by-hand log). See "GUI" below.

## Key architectural decisions (and why)

- **Chips are always `int`, never `float`.** Pot-splitting with floats risks
  rounding drift that breaks the "total chips in play never changes"
  invariant. That invariant is directly tested (see Testing below) and is
  the single most valuable regression guard in this codebase.
- **The hand evaluator (`evaluator/evaluator.py`) is hand-rolled, not a
  library.** This was an explicit user choice over using `treys`. It brute-
  forces every 5-card combination out of 5-7 cards (`itertools.combinations`)
  rather than using lookup tables, trading a little speed for something
  easy to verify by hand. Treat any future change to this file with extra
  caution and re-run `tests/unit/test_evaluator.py` (18 cases covering the
  wheel straight, kickers, and best-5-of-7 selection) before trusting it.
- **Hand history is JSON Lines**, one hand per line, with a `schema_version`
  field from day one specifically so the schema can evolve later (e.g. once
  an RL data pipeline needs new fields) without breaking old log files.
  Serialization is hand-written in `history.py` (not `dataclasses.asdict`),
  because `asdict` recursively flattens `Card` (a dataclass) into
  `{rank, suit}` dicts instead of the compact `"Ah"` string form — this bit
  once already, see `_to_jsonable`'s docstring.
- **`Player.act(observation, legal_actions) -> Action` is the only
  extension point.** `Table` never branches on what kind of `Player` it's
  talking to. This is *the* reason a `GuiPlayer` or a future `RLAgentPlayer`
  can be added later as a new file in `players/` without touching
  `engine/` at all — the engine only ever calls `act()`.
- **`Observation` (in `players/base.py`) is a plain, JSON-friendly dataclass,
  not a tensor.** Encoding it into a model-ready array is deliberately left
  to `rl/features.py`, not baked into the engine.
- **The min-raise / short-all-in-doesn't-reopen-betting rule** is
  implemented via two pieces of `HandState`: `to_act` (who still needs to
  respond to the current bet level) and `raise_barred` (who has already
  responded and therefore may only call/fold, not re-raise, until a genuine
  full raise clears the bar). This is the trickiest rule in the engine; see
  `engine/betting.py::_handle_new_bet_level` and the four dedicated tests in
  `tests/unit/test_betting_legal_actions.py` before changing betting logic.
- **Big blind option**: `compute_legal_actions` branches on
  `current_bet_to_match == 0` (offer BET, a fresh open) vs. `> 0` (offer RAISE
  off the BB's own posted bet). Gating on `to_call == 0` would be wrong: preflop,
  when everyone just calls around to the BB, `to_call == 0` but
  `current_bet_to_match > 0`, and the BB must still be able to raise. Regression
  test: `test_big_blind_option_can_raise_when_everyone_just_called`. If a "why
  can't seat X raise here" report comes up, check this exact branch first.
- **The betting ends as soon as nobody is left to bet against**
  (`table._nobody_left_to_bet_against`, checked after every action, not only when a round
  starts): at most one player with chips, and it has nothing to call. A fold can leave one
  player with chips mid-round; asking it to act anyway let it fold for free (FOLD is always
  legal, only the models mask it), and a layer of the pot that only folded players had paid
  into had nobody left to win it -- `compute_pots` dropped it and chips vanished. Now that
  player goes to showdown and wins that layer, and `compute_pots` raises on a layer nobody
  can win instead of dropping it. Regression tests in `test_full_hand_flow.py` (the hand
  that lost 60 chips, and a fuzz with only random players on stacks redrawn every hand,
  which the older fuzz -- half always-call bots -- never built).
- **Antes (`GameConfig.ante`, `betting.post_antes`), used only by the spot screen.** Every
  player pays it before the blinds, from the small blind round, into `total_committed` but
  **not** `current_bet`: dead money, so the big blind is still the bet to call and the pots
  (side pots included) are built with it. A stack the ante takes is all-in for it. Each is
  logged as `ActionType.POST_ANTE` with `amount` 0 (the street's bet after it, as for every
  record), so its chips are `stack_before - stack_after`: `features.committed_by_seat` adds
  them that way (still summing to `pot_size`), and `engine/stats.py` drops the records (an
  ante left in reads as a first action and opens steal/3-bet chances). `FORCED_ACTIONS`
  (blinds and antes) is what "not a decision" means to the readers of a hand. Training and
  every rated session play with 0, so no `FEATURE_VERSION` bump; the models have never seen
  a pot that starts full. It does not follow a `BlindSchedule`. Tests in
  `tests/integration/test_antes.py` (a fuzz with stacks below the ante included).
- **Blinds that go up (`engine/config.py::BlindSchedule`, `Table(blind_schedule=)`).** Every
  `every` hands the blinds are multiplied by `factor` and rounded up. Level `k` is
  `ceil(initial * factor ** k)` from the *initial* blinds, not from the last rounded ones:
  rounding up at every step would compound and 1/2 at 1.2 would race ahead (the float noise in
  `100 * 1.2 = 120.00000000000001` is rounded off first, or it would become 121). With
  `factor >= 1` the two blinds stay in order. `Table.config` keeps the session's first blinds,
  `current_blinds()` the next hand's, and each hand's `HandHistory`, `on_hand_started` info and
  `Observation.big_blind` carry its own. **A player that normalises by the blind must read it
  from the observation**: `RLAgentPlayer._normalisers` divides by the hand's big blind and keeps
  the starting-stack constant in proportion (so the model still reads stacks and bets in big
  blinds, its unit), pinned by `test_a_model_keeps_reading_in_big_blinds_when_the_blinds_go_up`.
  Used by the GUI's setup screen; training and every rated session play at constant blinds.
- **Engine code never imports from `players/`** (one lazy, function-local
  import in `table.py` is the deliberate exception, to avoid a real import
  cycle) — keeps `engine/` reusable by RL/vision/GUI without dragging in
  CLI or terminal-input concerns.

## Test-only opponents

Engine-level tests (`test_full_hand_flow.py` and others) fuzz correctness (chip
conservation, action legality) against cheap, deterministic opponents:
`make_random_legal_bot`/`make_always_call_bot` in `tests/support.py`. They are
test-only and decoupled from anything product-facing.

## RL (`rl/`, `players/rl_agent.py`)

Target algorithm is **self-play PPO** (actor-critic). Requires the `rl` extra
(`pip install -e ".[rl]"`).

- **The network's shape is four numbers, set from `config.toml`'s `[network]`**
  (`hidden`, `num_layers`, `head_hidden`, `head_layers`; flags of the same names in
  `poker-train` and `poker-loop`, which forwards them to every worker, resolved when
  the generation starts). Policy and critic each have a trunk of `num_layers` blocks of
  `Linear -> LayerNorm -> ReLU`, `hidden` wide; **each head is `head_layers` such blocks,
  `head_hidden` wide, then its output `Linear`** (11 logits; 1 value). Every network is
  built on an equity encoder (see "The equity network" below), so the policy and the
  critic share nothing trainable. A batch-1 forward runs only the policy's half: measured
  at 1024/5/256/3 (the shipped file) it is ~1580 us and 5.7M parameters, against ~395 us at
  the code's default 512/3/256/0, so read the cost before raising the shape.
  Checkpoints record all four and the encoder's shape, `build_model_from_checkpoint`
  rebuilds at the recorded shape (so models of different shapes coexist at a table), and
  a checkpoint without the head keys or the encoder is refused by `check_compatible`
  with a clear message. **Parents are chosen among the models of the worker's own
  network, the same feature version included** (`inheritance_plan(accept_path=)`, see "Every worker inherits weights"), so after
  the shape in the file changes the workers start from scratch until the store holds a model
  of the new shape, and then inherit from it: the new shape's lineage grows on its own, and
  its rating is judged among the best of *its* shape. A parent that still turns out to have
  another shape (a hand-run `poker-train --resume`) is thrown away by the worker
  (`train.parent_shape_mismatch`, "parent has a different network ... starting from
  scratch", `args.resume` turned off, so no sweep observation is written). **With
  `inherit_weights` off (the fleet since 2026-11-26) the trunks' width and depth are sweep axes**
  (`hidden`, `num_layers`, `train.SHAPE_AXES`, since 2026-12-02, the user's choice): a parent gives
  only its settings, so it need not share the shape (`same_network_filter(None, ...)` checks only
  the encoder, the feature version and the belief), and a step stays in `loop._HP_BOUNDS` (128-1024
  wide, 1-6 deep) -- the one bounded axis, because parents are chosen by rating and not by rating
  per CPU second, and a large model costs every worker that seats it as an opponent, which the
  optimizer's cost term never sees. With weights inherited the shape is held (`held=`). The heads
  and `residual` stay the fleet's. A parent whose trunks were of the other kind (residual or plain:
  `train.trunk_residual`) gives every setting but its shape, which starts from `[network]`
  (`hyperparameter_plan(residual=)`), and its observation leaves the shape out on both sides, a
  step of 0 (`train.parent_step_axes`).
- **One policy network, not one per street.** The street arrives as a one-hot
  input feature; there is a single policy trunk and head, and a single critic. Four independent per-street networks were explicitly rejected: preflop
  sees ~100% of decisions and the river 10-15%, so splitting the data four ways
  starves the street where mistakes cost most, and — the decisive argument for
  PPO — the reward is terminal-only, so GAE bootstraps `V(s_{t+1})` *across*
  street boundaries; four critics would make that bootstrap hop between
  approximators with independently drifting value scales. A shared trunk with
  four heads is a strict superset that can be added later without retraining
  the trunk; only do it if diagnostics show per-street entropy or value
  collapse. Note there is deliberately no separate street embedding table —
  with a one-hot input, the trunk's first `Linear` *is* that table.
- **`features.py` and `action_space.py` are pure Python** (`list[float]` /
  `list[bool]`, no numpy, no torch). This is the load-bearing decision: it puts
  the highest-bug-density code inside the normal test suite with zero new
  dependencies, and it is why `players/rl_agent.py` can be imported eagerly by
  `players/__init__.py` without dragging torch into the core install. **torch is
  imported in exactly one module, `rl/policy.py`.** A regression here is easy to
  catch: `import pokerlab.players` must leave `torch` out of `sys.modules`.
- **The encoding is versioned: new models are built at `FEATURE_VERSION` 3 (`OBS_DIM` 660), and
  version 4 (`OBS_DIM_V4` 1222) is still served** -- back to 3 on 2026-10-19, by the user's choice:
  version 4 was never shown to play better, and its 221 models in the store (all zebele's) keep
  sitting as opponents until the pruning takes them; nothing builds it. The names without a suffix
  (`OBS_DIM`, `SEAT_FEATURES`, ...) are the built version's layout, version 4's carry `_V4`
  (`features.SUPPORTED_VERSIONS`, `observation_dim(version)`;
  `encode_observation(..., version=)`). A model carries its version (`PokerActorCritic.feature_version`,
  recorded in the checkpoint); `make_policy_fn` puts it on the policy function and `RLAgentPlayer`
  encodes with it (`feature_version=` overrides), so models of different versions sit at one
  table, each fed its own vector: the pool stays full, the anchors keep their ratings. The
  version-3 code is untouched and pinned by `tests/unit/test_rl_features.py` (its constants are
  the `_V3` names); version 4 is in `test_rl_features_v4.py`. `check_compatible` accepts any
  supported version at that version's dimension; `load_checkpoint` refuses to load weights of one
  version into a network of another, and **a parent must read the same version**
  (`same_network_filter`, `parent_shape_mismatch`: a worker whose store holds only v3 models starts
  from scratch and its v4 lineage grows next to them). New models are built at the newest version.
  The layout is the sum of named per-section constants, so it cannot silently drift. Cards are
  **6 binary 4x13 planes** (hole, flop, turn, river, whole board, hole∪board): a street not yet dealt
  is an all-zero plane, which solves the 0/3/4/5-board-cards problem for free and keeps the door
  open to a `Conv2d` over `(6, 4, 13)` with no change to `encode_observation`. Cards then the
  street come first in every version (`CARDS_DIM`, `STREET_DIM`: the model's equity encoder and
  `value_diagnostics` read them by offset), the legal-action mask is last.
  Seats are indexed **relative to me** (slot 0 is always me), so the encoding is
  invariant to absolute seat numbering.
  - **Version 4: one scale for every amount.** Every quantity in chips is `_amount`: big blinds
    through `log1p` over a fixed 1000 bb (a 1 bb stack 0.10, a 100 bb stack 0.67, a 900 bb pot
    0.98), where version 3 mixed three units (the starting stack, the big blind, the pot) with a
    clip at 1 that made a 3x-pot bet the same number as a pot-sized one and 4 of the 24 SPR
    features constant at 1 preflop. A quantity with no unit (pot odds, stack-to-pot ratios, the
    min-raise over the pot) is `_squash`, `r / (r + scale)`, which never saturates. The scalars are 17
    (nine amounts, six ratios, two flags) instead of 24, and **version 4 does not read the starting
    stack at all** (`encode_observation` still takes it, for version 3): no `feature_stack_bb`
    constant to carry for a model that is only played at a table. The effective stack is given twice,
    against the shortest and against the deepest live opponent (one all-in opponent used to zero
    the only one there was).
  - **Version 4: the actions are a sequence.** The last `SEQUENCE_LENGTH` (20) actions, 28
    numbers a row (`_action_sequence`), oldest first and **right-aligned** (the most recent action
    always sits in the same place; padding rows are all zero, and a flag says a row is real):
    action type (fold, check, call, bet, raise, all-in, forced post), the actor's slot relative to
    me, the street, the chips it put in and the street total it took the actor to (each as an
    `_amount` and as a share of the pot before it), **what it faced** (the bet it had to meet, over
    the pot before), whether it left the actor all-in and how deep (stack over the pot after).
    Blinds and antes are rows. A hand is median 12 actions, max ~25: the 40 per-street aggregates
    stay for what falls out of the window. This is what the aggregates lost (order inside a street,
    who did what, each bet's size); a shove is a row of its own, where `_history_aggregates` never
    counted an all-in as aggression.
  - **Version 4: every seat says whether it still has to respond** (`_seats_to_act`, the tenth
    base feature of a seat block): derived from the street's records, the engine's `to_act` without
    its `raise_barred` refinement (a short all-in raise reopens it for the callers here). It
    answers "who is still to speak behind me", which nothing in version 3 did. Pinned by a fuzz: a
    seat that is asked to act is always in the set.
  - **Cost, measured** (6 seats, 2,362 decisions): encoding 61 -> 98 us a decision (a forward is
    ~1.6 ms); the vector nearly doubles, 660 -> 1222 Python floats, so the compact-array note under
    "A worker's memory is handed back" gets more pressing; the first `Linear` of the policy goes
    from 380 to 942 inputs and the critic's from 357 to 919, about +1.1M parameters on the
    shipped shape. **Whether it plays better is not measured**: it needs an ablation at equal
    compute against version 3.
- **Version 5: a belief about every opponent's cards, in place of the opponent statistics**
  (`OBS_DIM_V5` 777; built when `feature_version = 5` in `[network]`, shipped at 3). Version 3's
  layout with each seat's 20 statistics replaced by `BELIEF_FEATURES` = 33 numbers: the mean, in
  the equity encoder's space, of the range of hole cards the model believes that seat holds, and
  how wide the range is (its entropy over `log 1326`); zero for me and for a folded seat. Computed
  at every decision by the **belief network** (`rl/belief.py`, `BeliefReader`; trained apart in
  `studies/belief`, see its section), from the hand's actions, the seat's position and stack, the
  board, the cards I see (which nobody else holds) and the table's **memory** of that player.
  - **Frozen, in the model, from one file**: `[network] belief_model` (`belief_evaluator/
    belief-memory-v4.pt` since 2026-11-26, v3 from 2026-11-18; both trained on our models and on real
    hands, see "Belief on models and on real players" and "A belief for the store of today"; exported by
    `studies/belief/belief_export.py`) is copied
    into every version-5 network built (`train.build_network`, `PokerActorCritic(belief=)`: weights in
    `belief_net`, shape and the file's fingerprint in `model.belief` and the checkpoint), like the
    equity encoder: a published model is self-contained. It must have been trained on
    `equity_model` (`check_network_arguments` compares the files). `check_compatible` refuses a
    version-5 checkpoint without one, `load_checkpoint` one built on another file, and a parent is one
    only with the same fingerprint (`same_network_filter`, `parent_shape_mismatch`).
  - **The memory is the table's** (`rl/belief_inputs.py::MemoryTracker`, `Table(memory_tracker=)`,
    `Observation.seat_memory`): what a player did is the table's finished hands; each belief network
    reads them with its own memory network (keyed by fingerprint, so models of one file share it),
    lazily, when one of its models first asks in the next hand -- a table with no version-5 model
    pays a list append. A view is the memory as it stood before its hand (`MemoryView`), and asking
    one after a later hand was read raises. `TableBank` gives every table one and starts it afresh
    with the statistics (`reset_stats`), so in training it lives as long as a table's players and in
    a rated session as long as the session. Where there is no tracker (GUI, spot screen, search,
    `duel_power`) every player reads as never seen. Identity is the `player_id`.
  - **Oracle guiding, training only, off** (`--belief-oracle`, `--belief-oracle-iterations`, in
    `[training]`, forwarded by `poker-loop`): the learner's beliefs become `(1 - s) * range + s * true
    hand` (the true hand's `phi` and a width of 0) with `s` falling linearly to 0 over the iterations
    (`train.belief_oracle_at`, `SelfPlayCollector.oracle_share`); the true cards come from `deal_holes`.
    PPO trains on the vectors that acted, since they are in the features. **How** they are given is
    `--belief-oracle-mode` (`belief_inputs.ORACLE_MODES`, `BeliefReader`): `mix` (the default, every
    vector mixed as above), `swap` (with probability `s` an opponent is read as its true hand for the
    whole hand, else as its range; drawn once per opponent and hand) and `near` (with probability `s`
    its range is kept to the `NEAR_COMBOS` (64) combos nearest its true hand in `phi`, renormalised: a
    range that knows roughly what it holds), as many combos as `--belief-oracle-near` says: one count, or
    four, one per street (preflop, flop, turn, river; `belief_inputs.near_combos`). `tilt` (2026-12-04, the
    user's choice: an oracle whose vectors look like real ones) reweighs every opponent's range
    `p(c) * exp(-lam * |phi(c) - phi(true)|^2)` with the smallest `lam` that brings its width to `(1 - s)` of the
    range's (`belief.tilted_ranges`: a grid on log lam, then bisection; the width is not monotone in lam), so
    every vector is a range the belief network could give, narrowed towards the true hand, and the share falls
    for every opponent at once. Preflop the combos of the same hand in other suits share its `phi`, so the range
    cannot narrow below them (width ~0.35 for an offsuit hand): its mean is then the true hand's. ~1.4 ms a
    decision for the learner while the oracle is on (3 opponents). **Not measured** against `near`. **The share and the
    length are sweep axes** (`HP_AXES`, starting at 0.5 and 500 iterations in `[starting-point]`, the
    user's choice of 2026-11-18, mode `mix`): each lineage inherits and perturbs them, and every run,
    an inheriting one included, starts its own oracle afresh. **E8** (`checkpoints/studies/belief_ppo/e8`, belief v3, from
    scratch, 3 seeds, s 0.5 falling to 0 at iteration 20, bb/100 against the anchors on the same 300
    sessions at i10/i20/i30/i40): none -83.8/-16.9/-3.8/-3.2, `mix` -38.6/-5.0/-3.3/+2.6, `near`
    -62.7/-3.6/+2.5/+1.9, `swap` -85.4/-18.9/-1.0/-4.7. Paired with the same seed's no-oracle run at
    i40: `mix` +6/+8/+3, `near` +3/+11/+2 (every seed ahead at i20, i30 and i40; `near` the steadiest
    between seeds, +-0.4 at i40), `swap` -16/+13/-1 (nothing). Giving each opponent's true hand whole,
    to some opponents only, does not teach what the vectors mean; a vector that is always partly
    true (`mix`) or always a narrower but plausible range (`near`) does, and its edge outlives the
    oracle by 20 iterations. Measured only from scratch: in the fleet every inheriting run would
    restart the oracle on a trained model, which is not measured.
    **E9** (`e9/`, how much, how long, how narrow; E8's setup but `ppo_epochs` 2 from the file, not 5):
    mix 0.25/0.5/0.75 over 20 iterations, 0.5 over 40, near 16/64/256 and per street (256-32, 32-256),
    a control `off` (`--belief-oracle 0`, `run-off.sh`; the arm named `none` passed no flag and took the
    file's 0.5 over 500, so it is an oracle held all run). **Unreadable as a ranking of the variants**:
    with 2 epochs a run from scratch sits for a while losing ~3 bb a hand before it starts to learn, and
    when it starts is luck (iteration 7-12 for every arm of seed 71, 8-32 for seeds 72 and 73 whatever
    the arm), so at i20 and i40 the result is mostly how long ago that was. On seed 71, where every arm
    started together, **every oracle arm is ahead of `off` by +8 to +12 bb/100 at i40** (+44 to +62 at
    i20; `off` started at 12, the oracle arms at 7-9), and the variants are not told apart. Pass
    `--belief-oracle 0` for a control: the file's starting point is not off.
    **E10** (`e10/`, 2026-11-25, from the #1 of version 5, `zebele-slaves-9-gen0022-w00-agent-20261123-115107`,
    rated 2082, resumed with the fleet's settings, 200 iterations, 2 seeds; bb/100 against the anchors on
    the same 300 sessions, parent +34.4): `off` 31.5 at i100 / 30.0 at i200, `sched` (0.5 falling to 0 at
    i100) 27.7 / 31.2, **`fixed15` (0.15 held all run) 26.0 / 21.8**, -8 at i200 paired by seed with `off`
    (-9.8 and -6.6) and getting worse the longer it is held: a policy trained on beliefs partly true
    learns to lean on them, and at the table they never are. **An oracle must reach 0 well before a model
    is published.** From a trained parent the falling one costs while it is on (i100 -3.7 against `off`)
    and is level with `off` once it is gone: it pays from scratch (E8, E9), not on an inherited model.
    Every arm ends below the parent (as in P3). The fleet's lineages had drifted to
    `belief_oracle_iterations` 1098 on some workers, above the run's 1000 iterations: their final model
    is published with the oracle still on.
    **E11** (`e11/`, 2026-12-07/08, from scratch with the fleet's settings of that day: version 5, belief v4,
    residual 512x3, lr 1e-4 annealed, 2 epochs, styles, a 200-model pool drawn once per seed; 20,000 hands
    an iteration, 300 iterations, 3 seeds; students rated against the anchors from 1500 on the same 300
    sessions): `tilt` 0.5 falling to 0 at i150 against `off`. bb/100 at i25/50/75/100/150/200/250/300:
    tilt -5.2/+7.7/+12.2/+18.0/+22.0/+25.6/+23.4/+25.6, off -21.3/+2.3/+6.4/+7.4/+13.4/+12.5/+19.0/+20.3;
    paired by seed tilt - off +16.0/+5.4/+5.9/+10.5/+8.5/+13.1/+4.4/+5.3 (+-1.7 at i300), **every seed
    ahead at every reading** (24 of 24). The oracle arm reaches at i150 (+22.0) what `off` reaches at i300
    (+20.3), and in wall time too (~16.5 h against ~23.5 h, the six runs side by side on one machine,
    though an iteration costs ~25% more while the oracle is on), and keeps ~+5 for 150 iterations after
    it is gone. `off` was still rising at i300, tilt flat from i200: whether `off` catches up is not
    measured. **E12** (`e12/`) is E11 in pure self-play (`--opponent-probability 0 --pool-models 0`).
  - **What the network is fed is what it was trained on**: the tokens are one function for the study
    and for play (`belief_inputs.action_tokens`; `studies/belief/belief_records.py` imports it), and
    the export drops the study's statistics columns, which multiplied zeros: on a real test session the
    production reader's ranges equal the study network's within 2e-6.
  - **Cost, measured** (one core, the training mixture, every seat the shipped shape): 7.7 ms a hand
    at version 3, 15.9 at version 5 (2.1x), ~0.8 ms a decision of which the GRU over the hand's tokens
    (run only over the tokens that came since the last question, `_summaries`), the context MLP and
    the 1326-combo softmax; the combos' features are remembered per board (`BOARD_CACHE_SIZE`). In a
    fleet still mostly version 3 only the learner's seats pay it.
  - **That cache is one per process, shared by every reader on the same weights**
    (`belief.shared_board_cache`, keyed by `combo_weights_fingerprint`: a digest of the encoder and
    the belief network's `class_embedding`/`psi`, so readers share it only when they compute the same
    numbers). It used to be one per reader, and there is a reader per `policy_fn` (the learner has
    one per seat in a rated pass, every pool model one): full, a reader's cache is ~31 MB of tensors
    (~51 MB resident), a 9-handed session of 1,000 hands grew a process by ~400 MB, and a forked
    copy of a rated pass kept the caches of every model it had seated. With 30 copies per worker
    that was ~20 GB per worker in validation, which is what froze slaves-8 on 2026-11-27 (two of its
    three workers in validation at once). Pinned in `test_rl_belief.py`. **Whether it plays better is not
    measured.**
- **`encode_observation` takes `big_blind` and `starting_stack` as keyword
  arguments** because `Observation` deliberately carries no table config. Do
  *not* try to recover the blind from the `POST_BLIND` records: a short blind
  posts less than the big blind. `legal_mask` is a *required* argument (echoing
  it into the input helps the value head) — a default would silently produce
  different features at training and inference time.
- **Field size is encoded twice, on purpose**: as aggregate counts (live,
  still-actionable, and all-in opponents, plus the static table size) and as the
  per-seat slots (9 base features each; plus 20 optional statistics slots), which say *which* seats folded and where they sit relative
  to me. Both are recomputed from the live `Observation` at every decision, so a
  hand naturally tightens and loosens as players fold.
- **Positional value does not follow the seating order from the button**, and
  getting this wrong is easy: postflop action opens on the small blind and
  closes on the button, so the seat *before* the button is second-best while the
  small blind is worst. Ranking by distance clockwise from the button is
  inverted for every seat except the button itself (it scores the cutoff 0.00
  and the big blind 0.60), so the feature ranks by how many seats act after me;
  regression test:
  `test_position_feature_follows_postflop_action_order`.
- **`committed_by_seat` (in `features.py`) rebuilds per-hand totals from the
  action log**, because `SeatPublicInfo` only exposes the *current street's*
  bet. It works because the engine logs `ps.current_bet` *after* the action, so
  the max per (seat, street) summed over streets is the hand total. There is a
  direct test that these sum back to `Observation.pot_size`.
- **11 discrete action bins**: fold, check/call, min-raise, 25/33/50/75/100/150/
  200% pot, all-in. Two rules matter. First, **BET vs RAISE is read off
  `legal_actions`, never inferred from `to_call == 0`** — that is exactly the
  big-blind-option trap documented above, and there is a mirrored regression
  test for it. Second, **out-of-range bins are masked, never clamped**: clamping
  up duplicates the min-raise and clamping down duplicates the shove, and two
  bins meaning one action split the policy's probability mass over a choice that
  does not exist. Colliding raise levels (common in small pots) are deduplicated
  the same way, lowest bin wins. `FOLD` is masked when `to_call == 0` (folding
  for free is strictly dominated) behind `mask_dominated_folds=True`.
- **A raise can be sized by every raise bin's probability** (`raise_sizing` in `config.toml`,
  `--raise-sizing bin|weighted`, the user's choice of 2026-11-17; shipped `bin`). With `weighted`,
  which bin is drawn is unchanged (so the policy raises with the summed probability of the raise
  bins), but a drawn min-raise or pot-fraction bin raises to the mean of the open raise bins' levels
  weighted by their probabilities (`action_space.weighted_raise_to`, a mean of legal levels and so
  legal); the all-in stays a bin of its own, and so do fold and call. **Only when the models play**:
  every rated session, the pool's opponents, the shards, the GUI's bots (which read the key from
  `config.toml`) and the spot screen's drawn action. The learner a collector trains always uses
  bins (`make_policy_fn(raise_sizing="bin")` in `SelfPlayTrainer`), because PPO credits the drawn
  bin: with a weighted size the outcome no longer depends on which raise bin was drawn and the sizes
  could not be learnt. It is a process setting (`action_space.set_raise_sizing`, set by each CLI
  from the flag, inherited by forked copies, handed to shards), so it reaches every player without a
  parameter in every function that builds one. `PolicyDecision.probabilities` carries the
  distribution when it is needed. **Measured** (`studies/agents/sizing_study.py`, the #1 of the
  ranking in one seat, the same hands twice, 4,000 sessions of 100 hands, `checkpoints/studies/
  sizing`): weighted - bin = +0.8 +- 1.6 bb/100 against the anchors and -1.0 +- 1.1 against the
  store's top 50, nothing at any table size; the raises barely change (median size over the pot
  0.75 -> 0.74 and 0.50 -> 0.58), since the models put almost all of a raise's probability on one
  bin. Switching it on changes how every rating is earned, by about nothing.
- **Training collects trajectories through `Player.act()`, not through a Gym
  `step()`** (`rl/rollout.py`). PPO needs `(s, a, logp, V, r, done)` tuples, not
  a `step()`; `Table` drives hands synchronously and `RLAgentPlayer.on_decision`
  reports each decision as it happens. Zero threads, zero duplicated betting
  logic. For throughput the answer is N `Table` instances in N worker processes,
  not control-flow trickery.
- **Reward is terminal-only, in big blinds**, `γ = 1.0`, `λ ≈ 0.95`. No potential-
  based shaping: rewarding "won the pot" teaches nit play and rewarding
  hand-strength EV leaks information the agent must not condition on. Chips stay
  `int` inside the engine — the float conversion happens only in `rl/`.
  **Episode = one hand**, and `SelfPlayCollector` redraws every seat's stack for
  every hand (see "Tables: sizes and stacks") because `Observation` has no memory
  of earlier hands, so a multi-hand episode would not be Markov w.r.t. the
  features.
- **Gotcha, encoded as a test**: mask logits with a large *finite* negative
  (`MASK_FILL = -1e9`), never `-inf`. With `-inf`, `Categorical.entropy()`
  computes `0 * -inf = NaN` whenever only one action is legal — which happens
  routinely in poker.
- **A chopped pot legitimately leaves every stack unchanged**, so "a played hand
  must move chips" is *not* a valid invariant (it cost one wrong test
  assertion). The real invariants are chip conservation and per-hand rewards
  summing to zero.
- **The reward scale is not cosmetic** (`SelfPlayCollector.reward_scale`, wired
  from `TrainConfig.reward_scale`, defaulting to `big_blind / starting_stack`,
  where `starting_stack` is the *deepest* stack of the mixture: 1/100).
  With an unscaled big-blind reward and stacks up to 100 bb, value targets span
  ±100, the squared value loss sits in the thousands and — against a policy
  loss of order 0.01 — the critic's gradient is all the network ever sees
  (`value_loss` climbs unscaled and stays near ~1 scaled).
  `HandTrajectory.reward` stays in big blinds for reporting;
  `DecisionRecord.reward` carries the scaled training signal. **One constant for
  every table size and every stack depth, on purpose**: the reward stays in big
  blinds, the same unit as the bb/100 every result is measured in, and a
  per-hand scale (dividing by the seat's own stack, say) would re-weight deep and
  short hands in the gradient away from that objective. Whether the spread of the
  target is balanced across sizes is *measured, not assumed* — see "Value
  diagnostics" below (1.7x across table sizes on the first v2 run). If you ever change the stack range or the blinds and
  training stalls, check this first.
- **A hand whose betting closed before the river is trained on its expected result**
  (`rl/allin_reward.py`, `--allin-runouts`, `allin_runouts` in `config.toml` `[training]`,
  20; 0 = the chips that moved). Once nobody can bet, the rest of the board is luck and
  no decision follows, so the mean result over `allin_runouts` boards (every dealt hole
  card out of the deck, settled by the engine's own `compute_pots`/`distribute_pots`,
  side pots included) is an unbiased stand-in for the one board that came. Measured on
  80,000 hands of the gen-3 models: 31% of hands close before the river (23.5% preflop,
  20% heads-up up to 50% at 8-9 seats); on the learner's preflop decisions those hands
  carry 96% of the value target's variance and the expectation removes 74% of it (sd 19.2
  -> 9.7 bb; flop 43%, turn 26%) -- the luck no critic can predict, which is why the
  explained variance on the preflop sat near 0. **Training only**: `HandTrajectory.reward`,
  train/100 and every rated result are the real chips. Cost: the evaluator, +12% CPU on
  collection at 20 runouts (+5% at 10, +31% at 50). The `valore` diagnostics read the
  new target, so their explained variance jumps when it is switched on: do not compare
  readings across the change. Pinned in `tests/unit/test_rl_allin_reward.py`.
- **The critic is a classifier (HL-Gauss), on since 2026-11-16** (`critic_bins` in `config.toml`
  `[network]`, 101; `--critic-bins`, forwarded by `poker-loop`; 0 = the scalar critic on the squared
  error). The head gives 101 logits over bins uniform in symlog of the value (`unit` one big blind
  in the reward's scale, support from -1.05 to `max_players - 1 + 0.05` deepest stacks,
  `train.critic_support`), the value is the softmax's mean over the bins' centres and the loss the
  cross-entropy against a Gaussian 0.75 bins wide on the target (`policy.hl_gauss_targets`,
  `CRITIC_SIGMA_RATIO`). Why: offline it explains more of the held-out return than the squared
  error in every group, worth ~1.6x the data, and 25-201 bins are equal (see the study section
  "Critic as a classifier"). **Not a reset**: the policy does not depend on the critic, the parent
  filter ignores it, and `load_checkpoint` carries over everything but the critic's output layer,
  which starts at "the value is 0" (`reset_critic_output`; the log says "the critic's output layer
  starts afresh"), so the first children of scalar-critic parents run a few iterations with a critic
  that knows nothing. The checkpoint records `critic`. The logged `value` stays the squared error
  of the softmax's mean, comparable across the change. Pinned in `tests/unit/test_rl_hl_critic.py`.
  - **How the output layer starts matters, and it was wrong for the first hours** (fixed
    2026-11-16, `CRITIC_OUTPUT_INIT` 2): `reset_critic_output` used to zero the weights and set the
    biases to the log of the narrow HL-Gauss target of 0, floored at 1e-6, which put almost every
    logit at -13.8. With Adam's steps that barely moves: in PPO the explained variance stayed 0.00
    on every street at iteration 10 (the scalar critic: 0.18 preflop, 0.50-0.57 later), and offline
    the same network explained 0.006 after 400 steps against 0.24 from PyTorch's own start. Now the
    weights are PyTorch's and the biases `-|z|` (a bin's centre in symlog): the value starts near
    +1 big blind and every logit is within reach. The offline study never saw this because it built
    its own network. **A classifier checkpoint without `critic_output_init` was saved by a run whose
    critic began the old way**, and `load_checkpoint` starts its output layer afresh as for a parent
    with another critic (the log line says "output started the old way"); the fleet published none
    before the fix, but its first generation on the classifier trained with the stuck start.
  - **In PPO, against the scalar critic** (from scratch, 10,000 hands an iteration, explained
    variance at iteration 20, mean of the seeds): scalar (6 runs of the distillation study's base
    arms, with the stake weighting) preflop 0.21, flop 0.48, turn 0.43, river 0.57; classifier with
    the working start (3 runs) 0.26, 0.48, 0.44, 0.45. Better on the preflop, which is most of the
    decisions, level on flop and turn, worse on the river. Not yet measured: strength.
- **The critic in hindsight, off** (`--critic-runout`, `TrainConfig.critic_runout`,
  `SelfPlayCollector(critic_runout=)`; forwarded by `poker-loop`). The table's `on_hand_started`
  carries `runout`, the five community cards the hand will have (the deck is shuffled once and
  burns nothing: `Deck.peek`), `TableBank.runout` keeps it, and with the switch on a learner's
  `DealView` has all five as its board (`deal_view(..., runout)`, which refuses a runout that does
  not continue the visible cards), so the critic's equities say who wins a showdown. A baseline may
  read anything the action does not change, and the cards to come qualify. **Measured worse as it
  is** (`studies/pi_distill` E4, iteration 10, 3 seeds): explained variance preflop 0.10-0.12
  against 0.17-0.23 with the equities on the board as it stands (flop 0.27-0.35 against
  0.38-0.42). Why: a hand closed before the river is trained on its mean over `allin_runouts`
  boards, not on the board that came, and those hands carry most of the preflop target's variance;
  the equity now is what that mean follows, and the switch replaces it. **With `allin_runouts` 0
  it does not help either** (E5): the critic in hindsight then explains far more of the real
  result (preflop 0.40-0.56 against 0.08-0.15 without it) and the students learn no faster (level
  with the same setup without the runout at every reading), while dropping the runouts' mean costs
  30-50 bb/100 up to iteration 20 (production's `allin_runouts` 20 is the one that pays). A critic
  that explains more is not a policy that learns faster here. **Both equities side by side do not
  help either** (E6: the critic explains the most of any arm, preflop 0.30-0.34 and flop
  0.47-0.58, and the students end -7.6 +- 5.0 bb/100 against production at iteration 40, level or
  worse at every reading), and neither do 100 all-in runouts in place of 20 (-2.2 +- 2.1, and the
  collection costs ~28% more).
- **The critic's loss is not weighed and its gradient is not clipped** (both removed on
  2026-11-16, with the classifier). It used to weigh each decision's squared error by its chips at
  stake to a swept power (`critic_stack_power`, inverse-variance across stacks, since the target's
  sd grows ~stake^0.7) and clip its gradient to a swept `critic_max_grad_norm`. The weighting was
  about a squared error's scale, which the cross-entropy does not have, and offline the classifier
  unweighted explained the short stacks better than the squared error weighted
  (`studies/critic_loss`); the clip was tuned on the squared error, and under Adam a steady cut
  barely changes a step. `--critic-stack-power`, `--critic-max-grad-norm`,
  `DecisionRecord.stake_bb`, `features.chips_at_stake` and `TrainingBatch.stakes` are gone; a
  parent's metadata may still carry the two keys and nothing reads them. Only the policy's
  gradient is clipped (`policy_max_grad_norm`); the critic's norm is measured (`ppo.grad_norm`).
- **Value diagnostics** (`rl/value_diagnostics.py`, pure Python):
  `poker-train` prints three `valore per tavolo:` / `valore per stack (bb):` /
  `valore per strada:` lines
  on the first iteration and every `VALUE_DIAGNOSTICS_EVERY` (10), each group with
  the sd of its target (the GAE return, in the critic's unit), the explained
  variance of the values the policy collected with, and its decisions, plus the
  spread (widest sd over the narrowest, groups under `MIN_DECISIONS` left out).
  Stack groups are by *effective* stack (`HandTrajectory.effective_stack_bb`: own
  stack or deepest opponent, whichever is smaller) at `<10`/`10-30`/`30+` bb. Street
  groups are the decision's own street, read off the one-hot after the card planes
  (`street_label`): they are there for the explained variance, not the scale -- on the
  river the critic is given every player's exact equity and should explain much of
  the target, on the preflop most of it is cards still to come, so a low explained
  variance overall with a high one on the river is the problem's nature, and a low
  one on the river is the critic failing to learn. The
  lines start with `valore` so the status parsers, which read only `iter ` lines,
  are unaffected. The format and its parser (`parse_value_line`) live in the same
  module, so they cannot drift.
  - **Read off the first v2 run** (565 worker logs, generations 4-8, the last reading of
    each, medians with quartiles): by table size the target's spread is **1.7x**
    (1.4-2.1x), under the ~2x that would call for a scale per size, so the single
    `reward_scale` stays; by stack it is **5.7x** (5.1-6.5x), which the stake weighting of the
    time was for (removed with the classifier critic). Explained variance by street: preflop 0.09, flop 0.36, turn 0.50,
    river 0.73, so the critic learns where it is given the cards. The weak spot is the
    `<10` bb group (0.03, a quarter of the workers negative): see the TODO.
  - **Why the reward scale is one constant and not per hand.** A from-scratch self-play
    study (4 constants x 3 seeds, 300 iterations, duplicate-deck league, scratch script
    not kept) found no variant stronger than the rest: the spread between seeds of one
    variant (up to ~12 bb/100) was larger than between variants, and a constant 25x apart
    did not move strength. A per-hand scale (`reward / effective stack`) was the only one
    whose critic had non-negative explained variance on every stack group, and it changes
    what the objective weighs, so it was not adopted.
  - **No chart in a worker's panel has more than three lines** (`MAX_LINES` in the
    dashboard page): a larger set is split over several charts, each titled with what it
    holds (the target by table size is three charts, 2-4, 5-7, 8-9), and the legend is a
    wrapping row of its own under the title with `min-width: 0` on the grid items, so
    nothing runs out of its box at any width. **The panel sits in a table cell, and the
    worker table's `td` is `white-space: nowrap; text-align: right`, which the panel
    inherits unless `tr.panelrow td` resets it** -- a test page that puts the charts
    outside a table does not show this, so check any layout change inside one.
  - **The dashboard shows it** in a worker's expanded panel, after the training curves:
    explained variance by street and target sd by street (two charts each, preflop/flop
    and turn/river, every street keeping its shade), target sd by stack, target sd by
    table size, explained variance by stack, and the two spreads against a 2x line. `monitor.WorkerHistory` carries
    them as sparse `[iteration, value]` pairs (a reading every 10 iterations, anchored
    to the `iter` line printed just before it), empty for a log that predates the
    lines. `--status` does not show it.
- **PPO reuses the mask stored at rollout time** (`DecisionRecord.legal_mask`),
  it does not recompute it. Recomputing or omitting it would measure
  `pi_new/pi_old` against a different distribution than the one that acted, and
  the gradient would be silently wrong.
- **The run's own past selves are not in the training field.** A frozen snapshot
  of the learner is a copy of the network being trained, so it drifts with it
  and anchors nothing, which is precisely the job the fixed pool exists to do;
  every seat it took would be a seat *not* facing an independently trained
  model. Every opponent seat faces a previously trained model from the store.
  A parent whose metadata carries axes `perturb_hyperparameters` does not know
  is fine: it reads the axes of `HP_AXES`, so an unknown key costs nothing.
- **`OpponentPool` fills the seats the learner is not in**, drawing **uniformly**
  from the previously trained pool models it was given (`extra_opponents`, see
  `train.py::registry_opponents`). With none available (an empty store, the very
  first run ever), `OpponentPool.sample` returns `None` and every seat goes to
  the learner — plain self-play is the graceful starting point, not a special
  case. If a curriculum over opponent strength is ever wanted, it belongs in
  `SelfPlayTrainer`, by choosing which pool models to draw from per phase.
  Seats are swapped between hands through `SeatProxy` rather than by rebuilding
  the `Table`, which would reset the button and stacks. Exactly one seat is always the learner, so a hand can
  never yield zero training data.
- **Two kinds of saved model, and the distinction matters.**
  `checkpoints/agent.pt` (`--checkpoint`) is the *live* one: weights plus
  optimizer state, **overwritten every save**, and what `--resume` reads.
  `checkpoints/models/<machine>-[<prefix>-]agent-<runid>.pt` is a *published*
  model in the one shared store: **written once, never modified, and only one per
  run** — the run's **final** checkpoint. When training ends `main()` writes the
  run's **scratch** file (`--scratch-dir/agent-<runid>.pt`, plus a `.json` sidecar
  holding the rating and iteration), rewrites it once with the benchmark outcomes,
  and then the scratch copy is **published**
  (`global_store.publish_model`: a dotted `.partial` copy renamed into place, so a
  reader on another machine never sees half a checkpoint) and registered in the
  global ranking at the rating the learner measured. Publishing once at the end
  is what makes a label mean one set of weights forever — overwriting a model that
  already has a rating history would blend two different networks into one Elo.
  The one exception is the **snapshot** (`--snapshot-every N`, `snapshot_every` in `[benchmark]` of
  `config.toml`, 0 = off): every N iterations (not the last, which is the final model) a run copies
  its weights, plays `--snapshot-benchmark-sessions` rated sessions against the frozen anchors
  (`train.publish_snapshot`, the same `rate_against_benchmark` as the final model's pass, started
  from the learner's rating and session count *at that moment*) and publishes the copy as a model
  of its own, label `<final label>-i<iteration>`, at the rating that earned. Each label is still
  one set of weights forever. **What the anchors said becomes the learner's rating**
  (`SelfPlayTrainer.adopt_rating`; not its session count, not its optimizer): the next snapshot,
  and the final model's pass, start from the rating the previous snapshot earned and not from the
  validation's number, so the run's rating is one chain. The session count that sets the K stays
  the learner's own (its validation sessions, not the snapshots' passes): carrying it too would
  drive the K down to ~0.1 after a few snapshots, and a rating built on sessions of earlier, weaker
  networks would then lag the weights as they improve. A snapshot has no population pass, no sweep observation and no anchor promotion: those are the
  final model's. With no anchors to rate it, it is not published (never at the pool's number). The
  file sits in the scratch directory as `snapshot-*.pt`, a name the loop's sweep does not publish,
  and is deleted whether or not it was published, so a worker that dies mid-pass leaves nothing that
  could enter the ranking on an unearned rating. The metadata carries `snapshot_iteration` and
  `run_label`. Cost: the pass plays `snapshot_benchmark_sessions` x 1,000 hands per snapshot (500
  sessions = 0.5M hands, ~19 snapshots over 2,000 iterations), and the store grows by that many
  near-duplicate models per run, which `pick_parents` can draw as parents like any other.
- **Early stopping on the snapshots** (`rl/early_stop.py`, `--early-stop-patience`,
  `--early-stop-min-iterations`, `[training]` of `config.toml`: 5 and 800 since 2026-11-26, with
  `iterations` raised to 3000 as the cap; forwarded by `poker-loop`; 0 = off). Each snapshot's bb/100
  against the anchors is a reading; a run stops when `patience` readings in a row have not beaten the
  best earlier one, never before the minimum nor before the oracle ends (`effective_min_iterations`).
  The snapshot that stops the run is **not** published: its weights are the final model, which the run
  publishes next with its own pass (started from the rating that snapshot earned), so one set of
  weights has one label. The published model records `early_stop` (patience, minimum, stopped, best
  bb/100 and its iteration). Why patience and not a slope: consecutive 1,000-session snapshots at a
  plateau differ by ~2 bb/100 (sd), so a slope over a few points is noise. **Measured on the curves in
  the worker logs**: the 39 from-scratch version-3 runs of October (2,000 iterations) rose from +7.5 at
  i100 to +13.0 at i1000 and gained +1.4 bb/100 in the next 1,000; on the 16 that reached i1900, patience
  3/4/5/6 would have lost 1.8/1.4/0.7/0.4 bb/100 against running on and saved 41/35/21/11% of the
  iterations. The 20 from-scratch version-5 runs of 2026-11-18/21 (oracle 0.5 over ~500) went -7.2,
  +2.5, +12.0, +17.3, +18.7 at i100/300/500/700/900 and were still rising at their cap of 1,000 (+4.9
  from i500-600 to i800-900, 18 of 20); none would have stopped. Their snapshot at i700 correlates 0.90
  with the final result, i500 0.75. **The loop is still by generations**: a worker that stops early
  fills the wait with Elo passes, it does not start a new run.
  If a run dies before it can publish, the loop's sweep publishes the scratch
  file from the sidecar (see "Continuous training loop"). The name carries the
  machine (`--machine`) and, from `poker-loop`, the generation and worker
  (`--archive-prefix gen0155-w07`), so two hosts can never collide. **The run id
  is only second-resolution**, so genuinely concurrent runs of `poker-train` on
  one machine need distinct `--archive-prefix` *and* `--scratch-dir` (the parallel
  -sweep recipe below does this), or the later one finds its name taken and its
  model is not published. Both `checkpoints/` subtrees are gitignored.
- **The published checkpoint is the run's *last*, not its best-rated.** This is
  deliberate and counter-intuitive. The in-run `learner_rating` comes from a few
  thousand hands against the run's own drawn pool, a noisy measurement, while
  training improving the model is a reliable prior: selecting on the rating
  throws away part of the improvement the later checkpoint carries. The general
  principle: **a reliable prior beats an unreliable measurement of the right
  quantity.** Swap it only for a measurement good enough to also catch the runs
  where the later model genuinely is worse — the benchmark bb/100 is the
  candidate, being deterministic and scored against models never seated in
  training. Pinned by
  `test_a_run_publishes_its_last_checkpoint_not_its_best_rated`.
- **Elo is applied pairwise** (`pairwise_elo_delta`): a session's participants
  are scored against each other from their chip deltas, win/loss/draw, and the
  per-pair changes are divided by the number of opponents faced — otherwise
  table size would silently rescale K and a 6-handed session would move ratings
  five times as far as a heads-up one. Every update reads the ratings as they
  stood *before* the session, so the result does not depend on iteration order.
  A draw is not a degenerate case here: a chopped pot genuinely leaves two
  stacks equal. **The ranking criterion is deliberately not bb/100**: a single
  evaluation has a spread of hundreds of bb/100 on one fixed model, so ranking
  on it would rank the luckiest; ratings instead *accumulate* one result
  per rated session until they reflect strength rather than one draw from a
  heavy-tailed distribution.
- **Every training run draws its own opponents** from the shared store
  (`rl/training_pool.py::draw_training_pool`), so workers do not all train against
  the same field — runs are diverse by construction, not by accident. The draw
  mixes two sources for `--pool-models` (20) seats: **top** (`--pool-top-share`,
  50%, uniformly from the `--pool-top-n` = 100 best-rated models) and **random**
  (every remaining seat, uniformly from the whole store, which keeps weak and odd
  opponents — never-rated newcomers included — in the mix and stops the field
  being only the current elite); it reaches a newcomer in proportion to how many
  there are rather than by reserving seats for them. The random source is also
  what makes a short top source harmless: with nothing rated yet the top share has
  nobody to draw and the pool still comes out full; with fewer models than seats it
  is short and `fill_slots` cycles it. Seeded by
  `--seed`, so a given seed reproduces its draw. The ranking it reads is the
  `registry.json` snapshot (one file; see "Continuous training loop"),
  because every worker of a generation draws at the same moment.
- **The drawn opponents are frozen reference points, in memory only.** The draw
  becomes an in-memory `PoolRegistry` (`build_training_registry`) whose members are
  *copies* marked `frozen=True`: `evaluate_against_pool` scores the learner
  against them, and `record_session_with_ratings` never moves a frozen member's
  rating, so **a training run never edits anyone else's rating** and nothing it
  does to the registry is ever saved (there is no `registry.save()` in `main()`).
  Only the learner's rating moves (`SelfPlayTrainer.learner_rating`). That rating
  — measured against opponents on the global scale — is what
  `rate_against_benchmark` starts from and therefore feeds the number a published
  model enters the global ranking with. At a flat K a session moves a rating by
  only a few points and the learner would sit near the baseline whatever its
  bb/100, so it is rated through `DEFAULT_K_SCHEDULE` on its own session count,
  which is what makes the number mean something inside a run — see "K follows a
  staircase".
  - **It starts at the parent's rating, not at 1500, and at the one the ledger holds
    *now*, not the one the parent was published with.** `launch_worker` reads the
    parent's member file (`global_store.read_member`) and passes `--initial-rating`;
    the parent has been rated since it was published, which is the better estimate.
    A parent the ledger no longer knows (pruned, never rated) passes nothing and the
    worker falls back to `train.inherited_rating`, the resumed checkpoint's
    `publish_rating` metadata, then `pool_rating`, then the baseline; so does a
    hand-run `poker-train --resume`. The sweep log's `parent_rating` is the same
    number (the learner's starting rating), so a step's gain is measured against the
    parent's rating at launch. A child is its parent plus some
    training, not an unknown quantity, so starting at 1500 would spend the run's
    first rated sessions re-discovering where its own lineage already sits. The
    *session count* still starts at zero, and the two together are exactly what
    the schedule's gain expects: a starting point worth something, and no claim to
    having earned it.
  The live learner is never itself a member: it changes every
  iteration, so persisting it would rate a moving target, and that is exactly why
  its K has to be handed to the registry rather than looked up. With an *empty* store
  (the very first run) there is nobody to evaluate against: the run is plain
  self-play against the current policy, skips evaluation, and still saves and
  publishes.
- **`evaluate_against_pool()` produces the learner's rating.** It plays
  `--eval-sessions` (**10**) rated sessions of `--session-hands` (**1000**) hands
  each, re-drawing the opponents from the pool and re-seating the learner before
  every one. At `--eval-every 100` over a 1000-iteration run that is **100 rated
  sessions**, which then continue into the pass against the frozen anchors on one
  count. **Every session has a `Table` and a seed of its own** (below, "Rated sessions can be
  played by forked copies"): its button starts where every table's does, which favours nobody
  since the learner's seat and the opponents are drawn at random. (It used to be one `Table`
  across the whole pass, so the button kept rotating; the difference is at most one hand of
  position per session.)
  - **A pass is a session count, full stop** (`--eval-sessions`), not a hand
    count that has to be a multiple of a block size: how many rated results a
    pass produces is what a reader wants to know.
  - **There is one session length, `--session-hands` (`session_hands` in
    `config.toml`, 1,000 by default), and every program that plays a rated session
    reads it from the same flag**: validation, the pass against the anchors, the
    population and fill-in passes, both arenas, and the shards `play_sharded`
    launches (which get it as an explicit flag). The flag is registered by
    `table_mix.add_table_arguments`, the constant is `table_mix.DEFAULT_SESSION_HANDS`,
    and `test_one_parameter_sets_the_session_length_everywhere` pins that every
    parser carries the same default. The Elo scale is *defined* by how often a
    session of that length picks the stronger model, so changing it changes the
    scale: do it with a fleet reset.
  - **What the validation rating is not.** It is measured against *live* models
    whose own ratings carry error, and it rates a moving target: the weights change
    between passes, so a session played at iteration 100 scored a network that no
    longer exists. That is why the validation is deliberately the *smaller* half
    of a run's rated sessions — 100 against 500 — and why the published rating is
    earned against the pinned anchors; the more sessions come from the validation
    phase, the more of the final rating is a measurement of a moving target.
  - **Session length is the only lever that moves the Elo equilibrium.** Elo sees
    only the *sign* of a chip delta: at a few dozen hands the stronger side
    finishes ahead barely more often than not, so the rating equilibrates close
    to the pool instead of where the strength deserves, and a lower K shrinks the
    jitter around that equilibrium and cannot touch it. Exactly the argument on
    `table_mix.DEFAULT_SESSION_HANDS`.
  - **`--eval-every` (100)**: ten passes a run, ~10% of a run's time. What the
    interval buys is *rated sessions in the count* (100 is what the schedule's
    gain was sized against). **`run.sh` must not override it**: an explicit flag
    beats a default, so a pinned value would quietly keep the fleet on a
    different cadence; see the note on `--hands` under "Every worker inherits weights".
  - **The last iteration always evaluates**, whatever the interval. Without it
    a run whose iteration count is not a multiple of
    `--eval-every` ends with no final reading at all — and that reading is also
    the rating the model is published with whenever the benchmark pass cannot
    run.
- **`fill_slots(n)` always returns exactly `n` seat fillers**: the ranked models,
  then the models again by cycling once there are fewer than `n`. A repeat is the
  same `Opponent` object seated twice — it weights that model more heavily in the
  draw and does not create a second copy of the weights (`registry_opponents`
  loads each distinct member once).
- **`pool_registry.py` is pure Python — no torch**, the same load-bearing
  argument as `features.py`/`action_space.py`: the Elo arithmetic and the code that
  decides *who plays and who is removed* belong in the ordinary test suite with no
  extra dependency, and `rl/training_pool.py` and `rl/global_store.py` follow suit.
  The torch glue that turns a member back into an `Opponent` lives in `train.py`
  as `registry_opponents`. Tests: `tests/unit/test_rl_pool_registry.py`,
  `test_rl_training_pool.py` (no torch) plus the pool section of `test_rl_ppo.py`.
- **`FEATURE_VERSION` (in `features.py`) must be bumped whenever the *meaning*
  of a feature changes, even when `OBS_DIM` does not**, and the old version is kept in
  `SUPPORTED_VERSIONS` rather than rejected (see the versioned encoding above). The position fix
  reordered what slot 340 means while keeping the vector exactly as long, so a dimension check
  alone would have happily loaded a model that reads the wrong thing from every slot. Checkpoints
  record `feature_version` and `obs_dim`; `check_compatible` refuses a version this build does not
  serve and a dimension that is not that version's. Checkpoints also record `hidden`/`num_layers`, so
  `build_model_from_checkpoint` can rebuild an archived agent at whatever shape and version
  it was trained with.
- Rough health indicators for a run (re-check them when the encoder or the
  reward scale changes): `value` around 1 and flat, `kl` well under 0.05 per
  iteration, a moderate `clip` fraction, and `entropy` drifting slowly down
  (ln 11 ≈ 2.4 is the uniform-over-all-bins ceiling). A climbing value loss or a
  `kl` above ~0.05 per iteration means the step size is too large.
- **The entropy bonus is a curve over a run, and its three numbers are sweep axes**
  (`ppo.entropy_coefficient_at`, `train.entropy_settings`, `[starting-point]` in `config.toml`:
  `entropy_anneal_start`, `entropy_anneal_final`, `entropy_anneal_iterations`).
  It falls geometrically from the start to the final value over the first N iterations *of a
  worker's own run*, then stays there; N = 0 is no annealing, the bonus being the final value
  throughout. Every worker restarts the curve, an inheriting one included, so a child starts at the
  high end however trained its parent is -- but the start, the end and N are the worker's own,
  inherited from its parent and perturbed like every axis (`HP_AXES`); the file is where a worker
  with no parent starts. N = 0 stays 0 under any multiplier (`_HP_ZERO_IS_OFF_AXES`): switching
  annealing on is the file's decision. `--entropy-coef` no longer exists (a constant bonus is
  N = 0); a parent's metadata may still carry the old key and nothing reads it. Pinned in `test_rl_ppo.py`
  (`test_the_entropy_bonus_falls_geometrically...`, `test_every_iteration_updates_with...`).
- **The learning rate falls over a run too** (`ppo.learning_rate_at`, `--lr-anneal-iterations`,
  `--lr-anneal-final`, `[starting-point]` in `config.toml`). All three numbers are sweep axes: the
  worker's own `lr` is where *its* curve starts, `lr_anneal_final` the *absolute* rate it ends at,
  reached geometrically over the first `lr_anneal_iterations` iterations *of the run*, then flat;
  N = 0 is a constant rate (the worker's `lr`) and stays 0 under the sweep. A worker whose swept `lr` ends up below the final
  value would see its rate rise toward it: nothing clamps that. `train_iteration` writes the rate into the optimizer's param groups before each
  update. The recorded `lr` (metadata, `iperparametri:`, the sweep's observations) is the starting
  one, so a lineage's drift in `lr` keeps its meaning. Pinned in `test_rl_ppo.py`.
- **Hands can be collected by forked copies of the worker** (`--collect-workers N`,
  `collect_workers` in `[fleet]`, default 1 = none; `SelfPlayCollector.collect(workers=)`,
  `_play_in_copies`). The parent draws the iteration's tables up front (`ceil(hands /
  table_hands)` of them: a size and a seed each, `table_hands` hands apiece, the last one
  shorter), N `fork`ed copies take them off a shared counter, biggest first, play each to its
  end and send back the trajectories and their style counts through a pipe; the critic, GAE and
  the PPO update stay in the parent. Whole tables are the unit because a hand costs about as
  many seats as the table has: a fixed share of hands per copy was tried first and a copy that
  drew two nine-handed tables took four times as long as one with two heads-up ones (1.7x
  with 4 copies at 1,024 hands); with tables taken from a queue it is ~3x with 4 copies at
  4,096 hands. Measured memory: a copy adds ~120-135 MB while it runs and exits with its
  tables, and shares the rest (torch, the models) copy-on-write with the parent. Rules:
  **CPU only** (a CUDA context does not survive a fork: `SelfPlayTrainer` refuses it), the
  copy reseeds python's streams from the table's seed and torch's through
  `child_setup` (`train._prepare_collector_copy`, also `torch.set_num_threads(1)`), no table
  outlives an iteration (the serial collector's carry over), tables are played one after
  another in a copy instead of `concurrent_tables` in turn, and at most `ceil(hands /
  table_hands)` copies have work. Tests: the last block of `test_rl_rollout.py` and the two
  at the end of `test_rl_ppo.py`.
- **The hands and the PPO update can run on different devices** (`--update-device`,
  `update_device` in `[fleet]`: `same` = as `--device`, the default; `auto` = the GPU if the
  machine has one, else as `--device`; or `cpu`/`cuda`). With `device = "cpu"` and
  `update_device = "cuda"` a worker plays on the CPU (a batch-1 decision is no faster on a GPU)
  and trains and runs the critic on the GPU. `SelfPlayTrainer` keeps the *master* network on
  `update_device` (optimizer, critic, `trainer.model`, what is loaded and saved) and a *copy*
  that plays on `device` (`trainer.play_model`), refreshed after every update
  (`sync_play_model`, also called after `load_checkpoint`); on one device they are the same
  object. Anything that plays hands takes `play_model`, because `make_policy_fn` moves the
  network it is given. `save_checkpoint` writes CPU tensors, so a model published by a GPU
  worker loads anywhere. Each worker on a GPU opens its own CUDA context. Tested with
  `cpu`/`cpu:0` as the two devices in `test_rl_ppo.py`; **not run on a real GPU yet**.
- **The opponent pool is drawn again every `pool_refresh_every` iterations** (`--pool-refresh-every`,
  `[opponent-pool]` in `config.toml`, 10 in the shipped file; 0 = once, at the start, as before).
  A refresh is a whole new `draw_training_pool` over the store and the ranking *as they are now*,
  with the worker's own `pool_top_share` and `pool_top_n` (two swept axes, so each lineage keeps
  its own); `train.refreshed_opponents` loads only the models not already in memory (one drawn
  again keeps its object, the ones that left are freed), `SelfPlayTrainer.refresh_opponents` swaps
  the collector's pool (`SelfPlayCollector.set_pool`: the tables already open keep their players,
  the next ones sit the new ones) and the in-memory registry the validation scores against. The
  learner's rating and session count are the trainer's and carry over. It reprints `pool rating:
  media ...` so the dashboard's `pool` column follows the field the run faces now. Cost measured:
  loading 20 models is ~1.5 s, against 30-50 s an iteration. A refresh does not touch a model's
  weights or any rating; it only changes who is drawn to sit opposite.
  - **Or every N hands, inside the iteration** (`--pool-refresh-hands`, `pool_refresh_hands` in
    `[opponent-pool]`, 10,000 since 2026-12-07, the user's choice; 0 = off; forwarded by
    `poker-loop`; it takes the place of `pool_refresh_every`, which is then ignored).
    `SelfPlayTrainer.train_iteration(refresh=)` collects the iteration's hands in blocks of at most
    N (`train.hand_blocks`: as few as possible, sizes within one of each other, so no small
    leftover block keeps 30 copies waiting on 3 tables) and calls `refresh` before every block but
    the run's first; each block is its own `collect` (its own forks), and the critic and GAE are per
    hand, so nothing else changes. One line an iteration, `pool refreshed: K draws of P in this
    iteration ..., M distinct models`, then `pool rating:` over every model faced. **Why**: a large
    `pool_models` is paid in memory -- every model is held by the worker and touched by every forked
    copy that seats it. `pool_models = 500` (with `hands` 67,600 and 30 copies) put a worker at
    11-16 GB and 22-30 GB with its copies, and on 2026-12-07 the OOM killer took one of vm9's
    workers; with 20 models redrawn every 10,000 hands a worker and its 30 copies measured 4.5 GB and
    an iteration of 26,000 hands still faced 51 distinct models. **A supervisor started before the
    key existed refuses the file at its next generation** (unknown key: "tengo i valori
    precedenti") and keeps its old values: restart it (`./run.sh kill`, `./run.sh start`).
- **Rated sessions can be played by forked copies too** (`--session-workers N`,
  `session_workers` in `[fleet]`, default 1; `rl/forking.py::run_in_copies`). It covers every
  phase that plays sessions for a rating: the validation (`evaluate_against_pool`), the pass
  against the anchors (`rate_against_benchmark(workers=)`) and the cross-machine Elo passes,
  end-of-run and fill-in (`play_global_sessions(fork_workers=)`, via `run_population_sessions`).
  In each, **who sits where and the seed of every session are drawn first, in the parent**;
  the sessions are then played (here, or by N copies taking them off a shared counter) from a
  fresh `TableBank` and `torch_seeded(seed)`; and the parent applies the ratings **in order**
  afterwards, because the rating is the only part that depends on the order. So the result is
  *identical* whatever the number of copies (pinned by `test_forked_copies_*` in
  `test_rl_ppo.py`, `test_rl_benchmark.py`, `test_rl_global_arena.py`). The benchmark loads a
  slice of anchors once, in the parent, and the copies share it copy-on-write. Measured on 16
  sessions of 300 hands: 54 s -> 8 s with 8 copies (6.5x), same chips and rating. The progress
  callbacks keep their meaning (a step per session; the benchmark's arrive in bursts after each
  slice). **CPU only**, like the collection. The `workers` of `play_sharded`/`poker-elo
  --workers` (subprocesses that each reload every model) is another thing and unchanged.
  `benchmark_arena` takes `--session-workers` too (`session_workers` in `[fleet]`, so the file's 30
  applies): each batch of `arena_checkpoint_sessions` goes to `play_global_sessions(fork_workers=)`,
  the anchors loaded once per batch and shared; it wins over its own `--workers` (shards) when both
  are above 1, refuses `--device cuda`, and the startup projection drops the shard-load term.
  `poker-elo` takes `--session-workers` too (each draw's sessions go to `run_population_sessions(
  fork_workers=)`; wins over its `--workers`, refuses cuda). Its draw is `tiered_draw` with `draw_tiers`, the end-of-run pass's own.
- **A worker's memory is handed back at the end of every iteration** (`rl/memory.py::
  release_free_memory`: `gc.collect()` and glibc `malloc_trim(0)`, Linux only; also at the end
  of the validation, of each benchmark slice and of an Elo pass). Why: each decision carries a
  list of ~660 Python floats (~20 KB), so an iteration builds and drops hundreds of MB; glibc
  keeps most of those pages in its free lists, and fragmentation keeps them from merging, so
  the resident size drifted up ~20 MB an iteration (1,091 -> 1,310 MB in 12 iterations, with
  300-500 MB of it free memory `malloc_trim` hands back) -- on a machine running many workers
  that is what fills it. With the release the size at the end of an iteration is flat at
  ~870 MB and the number of Python objects stops growing once the style windows
  (`STYLE_WINDOW`, 20,000 seat-hands per group) are full, around 36 iterations of 1,024 hands.
  The peak inside an iteration is the same; the cost of the release is a few tenths of a
  second per iteration. **The bigger fix, not done**: keep a decision's features as a compact
  array (`array('f')`, 2.6 KB) instead of a list of Python floats, which would cut the batch
  ~8x; it touches `features.py`'s pure-list contract, `build_batch` and the pickling of the
  forked copies.
- **Every PPO minibatch has exactly `minibatch_size` decisions** (`ppo_update`): when the batch is
  not a multiple of it, the remainder that would make a smaller last minibatch is left out of that
  epoch (each epoch shuffles again, so it is a different handful each time). A batch smaller than
  one minibatch is used whole. `minibatch_size` counts *decisions*, not hands (~10 a hand at the
  default mixture), so a run's steps are about `epochs x floor(hands x 10 / minibatch_size)`.
- **A decision at the table is asked for the lean way** (`policy.make_policy_fn`, 2026-11-16).
  Measured at the shipped shape (512/3/256/1), one core: a decision cost 688 us, of which the
  network's arithmetic (trunk and head) is ~180 us, memory-bound (3.4 MB of weights read per
  decision: NumPy is no faster, and C would not be either); the rest was overhead. The policy
  function now puts the suits in canonical order in plain Python (`canonical_cards`, pinned equal
  to `equity_net.canonical_suits`), remembers the frozen card encoder's output by those cards
  (`ENCODER_CACHE_SIZE`; the preflop has 169 of them), builds one tensor, and draws from the
  normalised logits exactly as `Categorical` does (`multinomial` with replacement), so the
  probabilities, the actions and the log-probabilities are the same as before, draw for draw
  (pinned by tests; a seeded iteration prints the same line). ~320 us a decision, and an
  iteration of 3,000 hands on one core 39.3 -> 29.5 s. It no longer calls `model.forward`: a
  hook that wants to see a policy play watches its trunk. **Rejected: batching the decisions of
  concurrent tables** (`BatchGate`-style): it pays only within one network (8 decisions at once:
  ~110 us each), the forked copies play their tables one after another, and two thirds of the
  decisions are the pool's opponents, different networks; stacking their weights to evaluate
  them together cost ~590 us a decision against ~160, since every network's weights are copied.
  What it would still buy is ~5% of an iteration, not worth threads in every copy.
- **The critic's equity inputs are written with indexed assignments, not seat by seat**
  (`policy.deal_tensors`, used by `make_critic_fns.equity`): one assignment per tensor from flat
  (row, seat, card) lists. The seat-by-seat loop was ~7 s of pure Python per iteration at 66,000
  decisions, serial in the parent whatever the device (measured 15-20 s for `_fill_critic` before,
  ~5 s after, on 8,000 hands with 24 forks and a CPU critic). What is left of the serial part of an
  iteration is the features' list-to-tensor conversion (twice: the critic's value and
  `build_batch`) and the unpickling of the forks' lists; see the compact-array note above.
- **Settings from the literature** (2026-11-19; `poker-train` flags, studied in
  `checkpoints/studies/policy_size/`; the last three are off in the fleet, nothing in `config.toml` sets them):
  - `--residual 1` (`PokerActorCritic(residual=)`, `ResidualBlock`): each trunk is a `Linear` into `hidden`,
    `num_layers` blocks `x + Linear(ReLU(Linear(LayerNorm(x))))` and a final LayerNorm (SimBa, Lee et al.
    2025: with these a larger network pays, with a plain MLP it can hurt), **the policy's and the critic's
    alike**; the heads stay plain. Recorded in the checkpoint
    (`residual`, a fifth key of `PokerActorCritic.shape` and `checkpoint_shape`; a checkpoint without it is
    0) and part of what makes a parent the same network (`same_network_filter`, `parent_shape_mismatch`,
    which take a shape without the key as plain). **On in the fleet since 2026-12-02** (`[network]
    residual = 1`, the user's choice, forwarded by `poker-loop` with the rest of `network_shape`). A
    block has two `Linear`, so `num_layers` blocks are about twice the weights of as many plain layers
    (512 x 1 block = 512 x 3 plain). **Cost, measured** (2026-12-02, one thread, version 5, median of 8
    interleaved rounds on a loaded zebele): against 512 x 3 plain, residual 512 x 1 / x 2 / x 3 cost a
    batch-1 forward 1.01 / 1.56 / 2.09x, a whole decision at the table (the belief and the engine
    included) 1.01 / 1.03 / 1.16x, a PPO step of 10,000 decisions 0.96 / 1.52 / 2.07x. The rated passes
    pay the decision's ratio; the update, serial in the parent while the hands are spread over the
    forks, pays the step's.
  - `--dual-clip C` (`PPOConfig.dual_clip`, `ppo.clipped_objective`): with a negative advantage the
    surrogate is bounded below at `C * advantage` (Ye et al. 2020; AlphaHoldem's "trinal clip"), C > 1.
  - `--shrink-perturb B` (`PPOConfig.shrink_perturb`, `ppo.shrink_and_perturb`): after every step each
    trainable `Linear` of policy and critic moves B of the way to a fresh initialisation of itself (soft
    shrink and perturb, against the loss of plasticity of a network trained on and on: Juliani & Ash 2024
    for PPO). `--inherit-shrink L`: once, on `--resume`, the weights become L x themselves + (1 - L) x a
    fresh initialisation.
  - `studies/pi_distill/pi_distill.py`'s update honours the first two the same way (it is what the studies
    run).
- **P1: a larger policy does not pay, from scratch** (`checkpoints/studies/policy_size/p1/`, 2026-11-19; feature
  version 5, belief v3, 100 iterations of 10,000 hands, lr 3e-4, 5 epochs, 3 seeds; students rated against the
  anchors from 1500 on the same 300 sessions). bb/100 at i25/i50/i75/i100, mean of the seeds: `small`
  256/2/128/1 -10.1/+1.1/+6.2/+8.8, `base` 512/3/256/1 (the fleet's) -13.8/-4.4/+6.4/+7.6, `wide` 1024/3/256/1
  -2.5/-5.7/+10.2/+10.3, `deep` 512/6/256/1 -21.7/+7.2/+9.0/+10.1, `large` 1024/5/256/3 -132.5/+0.1/+5.8/+2.8.
  At i100, paired by seed against `base`: small +1.2 +- 3.0, wide +2.6 +- 3.0, deep +2.5 +- 3.7, large -4.8 +- 4.6:
  nothing above the noise, and `large` learns slower (its training reward over the first 20 iterations is -250
  to -330 bb/100 against -50 to -100 for the rest, one seed at -395 against the anchors at i25) and costs ~3x
  the time. One million hands a run, from scratch: whether a larger network pays over a fleet lineage's tens
  of millions is not measured.
- **P2: the literature's tricks, from scratch** (`p2/`, 2026-11-19/20; P1's setup and seeds, so P1's `base` is the
  control, paired by seed; oracle `mix` 0.5 falling to 0 at i50). bb/100 at i25/i50/i75/i100, and the paired
  difference from `base` at i100: `res` (residual trunks at the base shape) -6.6/+5.1/+3.4/+9.3, +1.6 +- 0.2;
  `res-large` (residual at 1024/5/256/3) +2.1/+9.1/+9.5/+10.6, +2.9 +- 3.0; `dualclip` 3 -12.3/+3.0/+3.5/+8.0,
  +0.4 +- 1.6; `entfloor` (entropy 0.005 -> 0.001) -15.3/+4.6/+5.9/+7.4, -0.3 +- 2.8; `enthigh` (0.01 constant)
  -15.0/-0.2/+6.3/+10.0, +2.3 +- 0.9. **The residual blocks fix what made `large` slow**: at i25 `res-large`
  leads `base` by +15.9 +- 5.4 where plain `large` trailed it (one seed at -395), and leads it at i50 too
  (+13.5 +- 1.8); by i75 everyone has caught up and nothing is more than ~3 bb/100 ahead at i100. `res-large`
  costs ~2-3x the time of the base shape. Nothing here is worth a reset on its own; if the policy is ever made
  larger, make it residual.
- **P3: plasticity in an inherited lineage, and fine-tuning the #1** (`p3/`, 2026-11-20). The parent is the best
  version-3 model (`zebele-slaves-9-gen0016-w02-agent-20261116-174906-i0900`, rated 2074 in the ledger), resumed
  as a fleet worker with `config.toml`'s `[starting-point]` (20,000 hands an iteration, lr 1e-4 annealed), 200
  iterations (4M hands), 3 seeds; parent and students on the same 300 sessions from 1500. Parent +27.8 bb/100;
  at i50/i100/i150/i200 `none` 27.7/26.7/26.7/24.8, `soft` shrink and perturb (1e-5 a step) 26.9/25.2/26.0/24.5,
  `oneshot` (0.9 x weights + 0.1 x fresh, once) 26.7/26.1/25.0/24.5: the two remedies are level with `none` at
  every reading (-0.3 +- 0.6 and -0.3 +- 0.4 at i200), so **no loss of plasticity shows in 200 iterations**.
  What does show: **every one of the nine runs ends below the parent**, ~-3 bb/100 against the anchors after
  4M hands (within +-1.5 of each other). Training the #1 on against the pool (80% from the top 100) does not
  make it stronger against the anchors; whether it makes it stronger against the pool is not measured.
- **One gradient-norm clip, the policy's** (`ppo.py`): `policy_max_grad_norm` (the old
  `max_grad_norm`) on the policy's trunk and head, an axis of the sweep starting from
  `config.toml` `[starting-point]`; the critic's has none since 2026-11-16 (see above). A parent
  published before an axis existed is read from the `settings` its metadata recorded
  (`train.recorded_axes`): what the fleet ran it with, which is what it trained with; only one
  with the axis in neither place makes its child start from the file (`sampled-fallback`). A
  sweep observation written before an axis existed has it on neither side and counts as a step
  of 0 on it (`fit_estimate`); one with the axis on one side only is left out. The two networks
  share no weight, so the policy's clip never touches the critic.
- **The gradients are measured, not assumed** (`rl/grad_log.py`): every iteration
  `poker-train` prints `gradienti: policy media … sd … tagliati …% soglia … | critico media
  … sd … [N passi]` -- per network, the norm over the iteration's minibatch steps (the
  policy's before its cut) and its sd, and for the policy the share of steps above its
  threshold. The dashboard draws them. A line from before 2026-11-16 carries `tagliati …
  soglia …` after the critic's sd too; it is read and those two numbers dropped.
  **Read them against Adam, not SGD**: Adam divides each parameter's step by a running
  RMS of its own gradient, so a cut by a factor that is about the same on every step
  cancels out and does not lower the effective learning rate; what a cut changes is the
  steps whose factor differs from the usual one (an outlier minibatch is shrunk
  relative to the rest), which is why the sd is drawn next to the mean.
- Tests: `tests/unit/test_rl_action_space.py`, `test_rl_features.py`,
  `test_rl_rollout.py`, `test_rl_opponent_pool.py` need no extra dependencies;
  `test_rl_policy.py` and `test_rl_ppo.py` open with
  `pytest.importorskip("torch")`. `test_rl_ppo.py` includes the
  gradient-direction check (a positive advantage must raise the taken action's
  probability, a negative one must lower it) — that is the test that would
  catch a sign error in the surrogate. The real gate is
  `tests/integration/test_rl_env_flow.py` — 2-9 players × 5 seeds with every
  seat an `RLAgentPlayer` on a uniform-over-unmasked policy, asserting no
  `IllegalActionError` ever (the action-mapping analogue of chip conservation),
  chip conservation, and zero-sum rewards.

- **The equity network is mandatory (`[network] equity_model`, `--equity-model PATH`).** There is
  no network without it and no compatibility path: `PokerActorCritic(equity=...)` is a required
  argument, `poker-train` and `poker-loop` refuse to start with `equity_model` empty or missing
  (the supervisor at startup, through `check_network_arguments`, so it never launches workers that
  would die), `SelfPlayTrainer` and `SelfPlayCollector` require a critic, and a checkpoint saved
  without an encoder is refused. The path is relative to the project root, which is where
  `run.sh` runs from. The policy reads an equity network's per-player encoder in place of the
  card planes, and the critic, a network of its own, reads every player's equity in place of them. The equity network
  (`studies/equity_net`; the checkpoint lives in `equity_evaluator/`) is copied into
  `rl/equity_net.py`, because `src/` cannot import from `studies/`. It imports torch but is only
  imported from `rl/policy.py`, `rl/ppo.py` and `rl/train.py`, so `import pokerlab.players` still
  leaves torch out.
  - **The observation does not change** (`OBS_DIM`, `FEATURE_VERSION`): the model slices what it
    needs out of the card planes (the first `CARDS_DIM` = 312 features: hole, flop, turn, river,
    whole board, hole + board). Models built on different encoders cannot exchange weights
    (`load_checkpoint` raises, `parent_shape_mismatch` reports the parent as another network and a
    worker starts from scratch). **Changing the file is a fleet reset**, like a change of shape.
  - **Policy**: `trunk([features after the cards | encoder(own hole, board)])`. The encoder is the
    equity network's `phi` alone, frozen, its weights inside the model's own state so a published
    model is self-contained (`PokerActorCritic.equity` records its shape). It sees no other
    player's cards. The suits are put in canonical order from this player's own cards and the
    board (the network was trained with an order decided by the whole deal, which a player cannot
    know: a distribution shift, not measured), and the output is layer-normalised without
    parameters. **The policy therefore no longer sees the individual board cards, only the
    encoder's 32 numbers** -- if the policy plays worse, look there first.
  - **Critic**: a separate trunk (`value_trunk`, same shape as the policy's) over `[features after
    the cards | EQUITY_SLOTS = 9 equities]`, in the order of the observation's seats (slot 0 is the
    deciding player), 0 for a seat that has folded. A shared trunk cannot do this: it would have to
    read the cards. The equities need every player's hole cards, so they exist only while
    training: `forward(..., critic_extra=None)` returns value 0 and runs nothing of the critic,
    which is what a playing model does. Policy and critic gradients do not meet
    (`test_the_two_halves_are_trained_apart`), so the update costs about one more trunk.
  - **How the table's cards reach the critic**: `TableBank` keeps `hole_cards` from the table's
    `on_hand_started` hook, `RLAgentPlayer(deal_holes=...)` attaches a `DealView` to each
    `DecisionRecord`, and `SelfPlayCollector(critic=CriticFns(...))` fills in, **after all the
    hands are played and in large batches**, `critic_extra` and the critic's `value`, and only then
    computes GAE (`policy_fn` returns value 0 in this mode). `make_critic_fns` builds the two
    closures from the live model and the full, frozen equity network. `TrainingBatch.critic_extra`
    is required: `build_batch` refuses a decision without it.
  - **The equity file is the source of truth for the frozen encoder**: on `--resume` the encoder
    is reloaded from it. Changing the file under a running fleet gives models whose trunk was
    trained on other features: do it with a reset.
  - Tests: `tests/unit/test_rl_equity_mode.py` (builds its own small equity network). Every other
    test builds its networks through `tests/support.py`: `tiny_model` (a `TINY_EQUITY` encoder),
    `tiny_parts` (`model=` and `critic=` for a trainer), `fake_critic` and `fake_collector` (a
    collector with a torch-free critic). Never build a `PokerActorCritic` in a test without them.

## Tables: sizes and stacks (`rl/table_mix.py`)

The models train and are rated on a *mixture* of tables, not on one `GameConfig`.
`TableMix` is the whole description (pure Python, no torch): `table_weights` (one
relative weight per size 2-9, default 25/20/15/10/10/10/5/5, mean 4.35 seats),
`stack_min_bb`/`stack_max_bb` (1.0 and 100.0) and the blinds. Everything is set in
`config.toml` `[game]` or by the flags `add_table_arguments` registers
(`--table-weights`, `--stack-min-bb`, `--stack-max-bb`, `--sb`, `--bb`), which
every CLI that plays hands shares and `poker-loop` forwards to workers and shards
(`table_arguments`). `--players` and `--stack` no longer exist.

- **Every seat draws its own stack, independently, uniform in big blinds with
  decimals, and the stacks are redrawn after every hand** (`TableBank.play_hand`).
  Stacks never carry over between hands, in training or in any rated result: hands
  stay i.i.d., which `duel_power`, the duplicate-deck measurements and the
  derivation of the K staircase all rest on, and a table cannot bleed down to
  heads-up halfway through a session. Independent draws mean a big table almost
  always contains someone short (the minimum of nine uniform draws is ~10 bb);
  that is accepted, and it is what the models will meet at a real table.
- **Chips stay `int`.** Blinds are 50/100, so a chip is a hundredth of a big blind
  and 45.6 BB is 4560 chips; the float exists only in `TableMix.draw_stacks`, at
  the moment a stack is drawn. `TableMix.starting_stack` (the *deepest* stack in
  chips, 10,000) is what the features are normalised by and what
  `reward_scale` divides by; it replaces the old fixed starting stack wherever a
  normalisation constant was wanted, which is why `game.big_blind` and
  `game.starting_stack` kept working on a `TableMix`. No `FEATURE_VERSION` bump.
  `duel_power` still plays one explicit `GameConfig`.
- **Size per hand in training, per session in every rated result.** The collector
  draws a size for every hand (`TableBank` keeps one `Table` per size, each with its
  own button, so positions stay uniform). Validation, the benchmark and the
  population passes draw it once per *session* and hold it for all 1,000 hands: a
  session compares the same participants over the same hands, which is what
  `pairwise_elo_delta` assumes. A size that changed hand by hand would have a
  heads-up hand involve two of a session's nine models and leave every pair with
  a different number of shared hands. Over a pass the share of *hands* per size is
  still the weights, since sessions have equal length.
- **A pass needs enough models for the largest table that can be drawn**
  (`mix.max_players`; a size with weight 0 does not count). A set too small for it
  returns nothing (`None`/`[]`) rather than quietly playing only the small tables,
  which would measure a different mixture than the weights say.
- **Stacks come from a separate rng than the shuffle** (`TableBank(stack_rng=)`):
  `Table` touches its own `random.Random` only to shuffle, so a fixed seed deals
  the same cards whatever the stacks are. Pinned by
  `test_stacks_do_not_touch_the_card_sequence`.
- **One rating, per-size diagnostics.** There is one Elo scale over the whole
  mixture, because one network is trained on the mixture and the question is how
  strong it is on that, and eight scales would need eight times the games.
  `rate_against_benchmark` also returns the learner's bb/100 per size
  (`BenchmarkRating.bb_per_100_by_size`), printed as `per tavolo:` and recorded in
  the model as `benchmark_bb100_by_size`: a diagnostic for a lopsided model, never
  an input to the ranking.
- **A fleet reset comes with it.** Every rating on disk was earned at one
  6-handed table with identical stacks and means something else on this scale, so
  the ledger and the frozen anchors start again (the project restarts from zero
  at v2; there is no code to read old ratings).

## Opponent statistics (`engine/stats.py`)

VPIP, PFR, 3-bet, fold-to-3bet, steal, postflop aggression, c-bet, fold-to-c-bet and
WTSD of every player at the table, fed to the network as part of the observation, so a
model can adapt to whoever is in front of it.

- **The tracker: `engine/stats.py`, `Observation.seat_stats`, 20 slots per seat.** A
  `StatsTracker` (pure Python, in the engine, importing nothing from `players/` or
  `rl/`) keeps a `WINDOW`-hand (200) sliding window per `player_id`; `Table(...,
  stats_tracker=)` feeds it every finished hand and puts each seat's vector in the
  `Observation`s of the hands that follow. Every statistic is *events over
  opportunities*, counted once per hand at the player's first chance (AGG counts
  every postflop chip-in); an all-in for no more than the bet is a call (decided by
  `ActionRecord.amount`, the street total after the action). The vector is
  `USED_SLOTS` = 20 numbers (a "supplied" flag, hands in the window, then a rate and
  a log-scaled opportunity count per statistic, so zero opportunities reads as
  unknown), and `STAT_SLOTS` is that same 20: a seat block is 9 base features + 20 = 29.
  **The input first had room for 100 slots a seat, the other 80 reserved for later and
  always zero** (`OBS_DIM` 1380, `FEATURE_VERSION` 2); they were removed (`OBS_DIM` **660**,
  `FEATURE_VERSION` **3**), because a statistic added later changes what the input means
  anyway, which is a new feature version whatever the room, and 80 zeros a seat only cost
  parameters and time. Every checkpoint of the earlier versions is rejected by
  `check_compatible`: a fleet reset. Adding the statistics had cost 0.78M -> 1.24M
  parameters and a batch-1 forward ~364 -> ~438 us; at 660 inputs the original network
  is 0.87M.
- **Computed at the `Table`, not in the player.** An `RLAgentPlayer` only sees the
  action history when it is its turn, so once it folds preflop it stops seeing what the
  others do and VPIP/3-bet would be lost exactly there. The `Table` hands the tracker
  every finished hand and puts the numbers in the `Observation` as an optional field;
  the engine keeps not importing from `players/`.
- **Counted over opportunities, not over hands.** A percentage is over the hands where
  the action was *possible*: a 3-bet% over every hand is misleading. Pure Python, no
  torch, in the ordinary test suite.
- **Every statistic carries its sample size, over a sliding window.** A VPIP of 60% over
  8 hands and over 200 hands are different facts, and a model fed the bare percentage
  would trust both equally: hence the opportunity count next to each rate, so zero
  samples reads as "unknown" with no special case. A window, not a cumulative mean: in a
  real room players change often, and a long history describes someone who is no longer
  there.
- **Optional, seat by seat.** A seat with no entry in `seat_stats` -- no tracker, a
  player the tracker has not seen, the spot screen -- encodes as zeros in its stat
  slots, which is also what an all-unknown vector looks like; there is no flag and no
  special case. More than `STAT_SLOTS` numbers is a `ValueError` (silently truncating
  would drop some); values are clipped to [0, 1]. **Changing what any slot means is a
  `FEATURE_VERSION` bump.** Pinned by `tests/unit/test_stats.py` and the statistics
  section at the end of `test_rl_features.py`.
- **How each model plays is measured during training and shown in the
  dashboard.** `SelfPlayCollector` pools every seat the learner took and counts the
  same nine statistics over its last `STYLE_WINDOW` (20,000) seat-hands (about nine
  thousand hands at the default mixture; `TableBank.last_hand` hands it the finished
  hand, `analyse_hand` does the counting). `poker-train` prints, on the first
  iteration and every tenth, `stile (N mani): [vpip e/o | pfr e/o | ...]` -- raw
  counts, closed by a bracket so a line cut inside the last number cannot parse as a
  wrong reading (`rl/style_log.py`, format and parser in one file). `monitor` reads it
  into `WorkerHistory.style_rate/style_latest/style_hands` and a worker's expanded
  panel draws three charts of three lines each (entering the pot: VPIP/PFR/steal;
  reacting to raises: 3-bet/fold to 3-bet/fold to c-bet; postflop: aggression/c-bet/WTSD) with
  the last rate and the sample behind each in the note.
  **The style is also kept per group of table sizes** (`style_log.SIZE_GROUPS`: 2-3,
  4-6 and 7-9 players; `SelfPlayCollector.style_by_group`, one `STYLE_WINDOW` each),
  printed after the pooled line as `stile 4-6 (N mani): [...]`, read into
  `WorkerHistory.style_by_size`, and the panel draws its three charts **once per group**
  instead of the pooled ones: a model plays differently heads-up and nine-handed, and a
  pooled VPIP mostly says how the mixture of table sizes was drawn. A log from before
  the per-size lines has only the pooled line, and the panel then draws that. The pooled
  style is still what the published metadata and the ranking carry. The final style also rides in the published model's metadata
  (`style`, `style_hands`). This describes the *model*, not the opponents it faced: it
  is the learner's own VPIP/PFR/..., which is what tells a collapsed or lopsided
  policy from a healthy one at a glance. It is not the tracker's per-opponent window.
- **Training supplies them, from tables that last.** `SelfPlayCollector` plays
  `concurrent_tables` (8) tables in turn, hand by hand, and each keeps the same size,
  the same players (learner seats and pool models, drawn once) and a fresh `StatsTracker`
  for `table_hands` (200) hands (`config.toml` `[training]`, `--table-hands`,
  `--concurrent-tables`, forwarded by `poker-loop`; recorded in `run_metadata`). The
  first hand of a table has no statistics (all zeros, flag 0) and they fill in from
  there, which is also what teaches the model to read an unknown. Stacks are still
  redrawn every hand and cards are still i.i.d.; what is no longer independent is who
  sits opposite, for 200 hands at a time. **Concurrent tables exist for the batch**: one
  table at a time would make a 500-hand iteration two or three opponent sets repeated,
  where eight in turn keep a batch varied. `TableBank` keys its tables by `(slot, size)`
  (`slot` defaults to 0, so every other caller is unchanged) and `reset_stats` starts a
  table's tracker afresh. `table_hands = 1` is the old behaviour. Measured on a small
  network: 99% of decisions carry statistics, and a hand costs ~27% more CPU (104 -> 76
  hands/s: the tracker and the encoding of nonzero slots). Pinned in
  `test_rl_rollout.py` (the flag in the encoded observation).
- **Rated sessions supply them too.** `TableBank.play_session` resets the table's
  `StatsTracker` at the start of every session and lets it watch the session's hands, so
  validation (`evaluate_against_pool`), the benchmark pass and the Elo/population passes
  (`play_global_sessions`, the arenas, the shards) all play with the statistics a model
  trained on, and `duel_power`'s own table (hence `elo_bb_grid`) has a tracker as well.
  A session has its own: the next one, with other players in the seats, starts blank (the
  first hands of a session read "unknown", as the first hands of a training table do).
  Before this a model trained on tables with statistics was rated on tables where they
  were all zero. **It changes what every rating means** (a model that reads statistics now
  reads them in its rating too, and a hand costs ~27% more CPU, so every rated pass is
  slower): a fleet reset, which `FEATURE_VERSION` 3 already is. Pinned by
  `test_a_session_gives_the_models_the_statistics_of_the_players_in_front_of_them` and
  `test_every_session_starts_with_blank_statistics_whoever_sat_in_the_last_one`. The GUI's table has one per
  session, and so does the spot screen (see "Spot screen statistics" in the GUI section).

## Continuous training loop (`rl/loop.py`)

`poker-loop` runs training indefinitely: N worker **processes** (not threads --
the engine is pure Python and CPU-bound, so threads would serialise on the GIL
and run at the speed of one), organised into generations.

- **One generation** = sweep the residues of any interrupted run, pick which
  workers inherit weights and from whom and draw each one's hyperparameters,
  launch N `poker-train` subprocesses, wait for them (by polling, not by
  blocking -- see the Elo fill-in phase, where a worker deliberately does not
  exit until this supervisor releases it), sweep again (which also publishes any
  model a crashed worker did not), benchmark, print the leaderboard. Then
  repeat. **Nothing is seeded, merged, re-ranked or trimmed by the loop**: each
  worker draws its own opponents from the shared store, trains, publishes its
  final model back, and plays a cross-population rating pass, so the ratings
  live entirely in the global registry.
- **Where things live.** Models in `checkpoints/models/` (shared, write-once);
  ratings in `checkpoints/global/`; and per machine only `--state-dir`
  (`loop_state.json` and the `STOP` file), `--work-dir` (each worker's scratch
  directory `work/gen<N>-w<K>/` and live checkpoint `work/agent-gen<N>-w<K>.pt`)
  and `--log-dir`. `run.sh` points all of it at `checkpoints/machines/<host>/`.
- **Published names are unique by construction**:
  `<machine>-gen<N>-w<K>-agent-<runid>`. `poker-train` derives the run id from a
  start-time timestamp with second resolution, so workers launched together in a
  generation share it; the machine/generation/worker prefix is what keeps them
  apart, including across hosts that happen to be on the same generation number.
- **Monitoring is `poker-loop --status`**, or `--status --watch 30` to redraw in
  place every 30 seconds. It reads `loop_state.json` from `--state-dir`,
  written after *every phase* (starting, training, publishing, benchmark_arena) so a
  check mid-generation still reports something true. It shows the per-worker
  table (below) and nothing else: **deliberately no leaderboard, no
  per-generation history**, because `--watch` answers
  what this machine is doing *now* and those pushed the live worker table off
  the screen. The history stays in `loop_state.json`, and the ranking is
  printed into the supervisor log as each generation ends (`format_leaderboard`).
  - **Per-worker progress is parsed from the workers' own logs**
    (`worker_progress` → one `WorkerProgress` per worker), not reported by the
    supervisor. The supervisor is blocked waiting for the entire training phase
    and learns nothing until a worker exits, so without reading the logs a
    twenty-minute generation would show only "phase: training". The parser has
    to tolerate a half-written final line, since the logs are read while the
    workers are still appending to them; `parse_worker_log` is split out from
    the file handling precisely so every case can be tested on a string.
  - **What each worker's row carries**: iterations done out of the target, the
    stage it is in, the training win rate, the last pool evaluation and rating,
    the **mean rating of the field it drew**, the bb/100 against the frozen
    anchors (`ancore/100`) and the rating it published with (`elo ancore`),
    entropy, and how long ago its log was last written.
    - **The `pool` column is what makes `eval` and `rating` readable at all.**
      Those two say how the learner did; this says *against whom*. Every worker
      draws its own opponents (`draw_training_pool`), so two rows of the same
      table are not comparable without it. `train.py` prints
      `pool rating: media <n> min <n> max <n>` right after the draw and
      `monitor.py` parses it; "-" for a run against an empty store.
    - **`train/100` is a mean over the last `REWARD_WINDOW_HANDS` (100,000)
      hands**, in **bb per 100 hands**. One iteration swings far too much to read
      on its own, and a cumulative mean would bury the present under the first
      iterations of the run. A fixed hand budget (not a fixed number of
      iterations) puts every worker's noise on the same footing even though
      `--hands` is swept. It measures the learner against the whole training
      field, the copies of itself in the seats `opponent_probability` left
      unfilled included, which is *not* the same opposition as `eval` (the drawn
      pool) or `ancore/100` (the frozen set) — the columns are not comparable
      with each other. Treat it as "is this run alive and not collapsed", not as
      a measurement: the measurement is `ancore/100`.
      - **Measure its noise from first differences, not from the raw spread.** A
        run improves over its life, and a plain standard deviation over its
        iterations charges that trend as noise.
      - **The window is partial early in a run, and that is shown rather than
        blanked**, because "is it alive" is exactly what the column is read for
        minute to minute. `WorkerProgress.train_hands` says how many hands are
        behind it; the dashboard puts that in the cell's tooltip and marks a
        filling window with a `*`.
      - **The window is sized from the header line** every worker prints as it
        starts (`device cpu | tables 2:25% 3:20% ... | 512 hands/iteration`). With no header at
        all the parser averages every iteration recorded and reports
        `train_hands` 0, claiming no precision it cannot back.
      - **The unit is bb/100, converted at the parse boundary**
        (`monitor.HANDS_PER_RATE`), not in `train.py`: the `iter` line on disk
        carries bb per hand. The field is `WorkerProgress.train_bb100` /
        `WorkerHistory.train_bb100`, named for its unit. Pinned by
        `test_the_training_rate_is_converted_to_bb_per_100_hands`.
    - **An age column, and a warning above the table.** A killed worker leaves
      its log behind, so without the age its bar would sit at 40/100 forever and
      read as a slow worker rather than a dead one. Past `STALE_LOG_SECONDS` (10
      minutes) in a stage that should still be writing, the row is flagged with
      `!` and named in an "ATTENZIONE" line. Generous on purpose: a population
      pass plays thousands of hands between two lines.
  - **The stage comes from `phase: <name>` lines the worker prints itself**
    (`rl/phases.py`, `train.py::announce`), because several stages of a run
    print *nothing* for minutes and the last ordinary line would otherwise make
    a worker deep in the Elo pass look like it were still training.
    `rl/phases.py` is the whole shared vocabulary, so the name a worker prints
    and the name the watcher parses cannot drift apart; the population pass
    announces its own three stages through the `on_phase` callback threaded down
    from `run_population_sessions`. The watcher adds three states of its own:
    `avvio` (no iteration yet), `training`, and `ERRORE` — set by a traceback in
    the log and deliberately **sticky**, since nothing printed after a crash
    undoes it. At the target iteration count `stage_label` renames the last
    stretch ("fine training"), because "training" at 100/100 really means the
    wrap-up — the saving, the publishing and the pass against the anchors. The
    run ends with a `done` marker.
  - **The dashboard page is in English, `--status` in Italian.** The page keeps its own
    `STAGE_LABELS` and `stage_label` (`rl/dashboard.py`), keyed by the same stage
    constants as `monitor.STAGE_LABELS`, so adding a stage means naming it in both.
  - **The two long stages also report how far into themselves they are**
    (`phases.py::progress_marker`/`parse_progress`, `train.py::PhaseProgress`).
    A marker says *what* a worker is doing; these say *how much is left*. The
    benchmark pass and the population pass print very few lines between them
    — long enough that the 10-minute stale-log warning would fire on a perfectly
    healthy worker. The line is
    `avanzamento <stage>: <done>/<total> (<pct>%), <detail>, ~<n>m rimasti`,
    written and parsed in `phases.py` for the same reason the stage names are.
    - **Both passes count sessions.** A pass is a fixed number of sessions
      (`--global-sessions`, `--fill-sessions`), so the denominator is exact up front
      and the bar ends at exactly 100%. (It used to count *owed games*, because a
      per-model debt made the session count unknowable; see "A pass is N
      sessions" below.)
    - **The pass reports every session; `train.py` decides the cadence**
      (`PROGRESS_EVERY_SECONDS`, 30), always printing the first line and the
      last, so `--status` is never more than half a minute stale and the watcher,
      which re-reads the whole log on every poll, stays cheap.
    - **Progress is cleared when a new stage is announced**, so a percentage
      shown next to a stage always belongs to that stage. `stage_label` answers
      "what is it doing" (the dashboard and the phase counts use it);
      `stage_cell` adds "and how far", which only a table cell wants.
    - **`--status` also prints a `fine :` line and the dashboard a `fine ~38m`
      pill**, both the *longest* ETA rather than the mean: a generation ends when
      its slowest worker does, and that is the number a supervisor waiting to
      stop the machine is actually asking for.
    - Only the in-process path reports (`workers <= 1`), which is the one
      production uses. A sharded pass (`benchmark_arena`, run by hand) spreads
      its playing over subprocesses with their own scratch logs.
  - The only benchmark is the per-worker pass below; `--benchmark-dir` names the
    frozen set it uses.
- **Every published model is rated against the frozen anchors before the
  population pass** (`benchmark.py::rate_against_benchmark`,
  `--benchmark-sessions` **500** sessions of 1,000 hands — **500,000 hands**,
  forwarded by `poker-loop`). A model is otherwise published with the rating its
  own training run measured and only earns real games when a population pass
  happens to draw it — a small chance per pass out of a large store — so it
  could sit in the ranking on an unearned number for many generations. This
  plays it against the frozen anchors right after training instead, so it enters
  the global ranking with 600 rated sessions behind it.
  - **The pass draws its opponents at random from the whole frozen set** and
    measures one number, `benchmark_bb100` (over 500,000 hands), which is also
    the hyperparameter sweep's response variable.
  - **Why 500 sessions.** A 1000-hand session measures a rating with a standard
    deviation of about 238 points, so precision improves only as
    `1/sqrt(sessions)`: halving the confidence band again would cost four times
    the sessions. 500 is a compromise between published-rating precision and the
    wall time a worker spends after it stops training.
  - **The K comes from the schedule, continuing the learner's own count.** A flat
    K is an exponential average with a fixed effective window, so more sessions
    buy nothing past a point; the falling K is what turns 500 sessions into 500
    sessions' worth of evidence.
  - **The sessions are deliberately NOT queued for the global merge.** They are
    already in the rating the model publishes with, and `_apply_session` would
    re-apply the identical evidence a second time from the member's own games
    count — worse than applying it once, because re-using the same outcomes
    cannot add information and does add movement. Instead `publish_model` takes
    both the rating **and** the session count (`games_after`), which is what makes
    the local computation authoritative rather than a report. Publishing at
    `games=0` would have a later population pass shove a 600-session model
    around at the schedule's top tier on evidence it already has.
  - **The anchors are the right opponents**: their ratings are pinned, so the
    result is measured against a fixed scale rather than a moving field, and
    they are never seated in training, so it is not memorisation. Opponents near
    the model's own rating are the more informative ones (a session's information
    goes as `p(1-p)`), but the draw is left **uniform**: biasing it would save
    sessions at the price of every model playing a different field, and
    `benchmark_bb100` has to stay comparable across models to serve as the
    sweep's response variable.
  - **Anchors are loaded in rotating slices, not all at once**
    (`--benchmark-resident` 10 anchors, re-drawn every `--benchmark-rotate-every` 50 sessions; both in `config.toml` `[benchmark]`). The
    frozen set only grows, and every worker of a generation reaches this phase at
    about the same moment, so holding the whole set resident in each worker would
    multiply into a large transient allocation across a machine. A slice is small
    and the pass still faces the whole set. A checkpoint that fails to load is
    **struck off** the candidate list rather than merely skipped, so a bad file is
    reported once instead of once per slice.
  - **A frozen set too small to seat a table returns `None`, and that is not an
    error**: a fresh installation has no anchors yet, and the run still publishes,
    at the rating its validation measured.
  - **`play_sharded`** launches `python -m pokerlab.rl.global_arena` shards;
    `global_arena` therefore needs its `if __name__ == "__main__"` block (pinned
    by a test that runs the module as a subprocess). Nothing in production passes
    `workers > 1`. The games split **exactly** between shards (`shard_games`),
    never `ceil(games / workers)` per shard, which would silently overplay.
- **The supervisor writes the machine's memory down** (`rl/sysmon.py`, `--sysmon-seconds` 30,
  0 = off; a thread started by `main()`): one line every 30 s to `<log-dir>/sysmon.log`
  (`checkpoints/machines/<host>/logs/loop/sysmon.log`) and, from `run.sh`, a copy on the
  machine's own disk (`--sysmon-local /var/tmp/pokerlab-sysmon-<host>.log`, which survives a
  hung NFS mount and a reboot). A line: available/total RAM, swap, dirty pages, load, major
  page faults a second (thrashing), direct-reclaim stalls, the kernel's `oom_kill` counter,
  processes in `D` (hung I/O), then every child of the supervisor as a tree (`w01 it 734
  evaluation: 31 proc, pss 6.2 GB`: the worker, its forked copies, PSS summed so copy-on-write
  pages count once, and the iteration and stage read off the tail of its log; `firme` is the
  signature backfill), the
  supervisor, and the largest processes outside the tree. Below 15% available it writes every
  5 s. When `oom_kill` moves or a process is in `D`, the matching `dmesg` lines (OOM, "blocked
  for more than") are copied in. Every line is fsynced. **Why**: the slaves have no swap, and
  a box that runs out of RAM stops answering for hours before the OOM killer acts (gen 24 of
  slaves-8: logs cut at 15:30, the supervisor saw the `-9`s at 02:23), leaving worker logs
  that just stop, with no timestamp. Read the last lines of `sysmon.log` after a freeze.
- **Stopping, the graceful way**: Ctrl-C (or SIGTERM) finishes the generation in
  flight and then exits, rather than killing workers mid-run and losing their
  archives. Creating a file named `STOP` in `--state-dir`
  (`checkpoints/machines/<host>/STOP`, which is what `./run.sh stop` creates)
  does the same, which is how an unattended loop is stopped from another shell.
  Note that "finishes the generation" can mean twenty minutes of waiting.
- **Stopping, the immediate way**: `poker-kill` (`./run.sh kill`,
  `rl/killswitch.py`) kills this machine's supervisor, its workers, their
  children and any global-elo shard at once, whatever stage each is in.
  - **SIGSTOP to everything first, SIGKILL only after the table stops growing.**
    A plain `pkill` loop races the supervisor, which can launch the next
    generation's workers between one scan of the process table and the next. A
    stopped process cannot be caught out, cannot fork and cannot clean up, so
    freezing first — supervisor before workers — closes that window; the table
    is then rescanned until no newcomer appears, and only then does SIGKILL go
    out. Every ancestor of the killing process is protected, or a kill run from
    a shell under the work directory could take down the shell reading the report.
  - **Selection is by entry point *and* directory**, never by a substring of the
    command line: a process qualifies only if what it runs is the supervisor,
    `poker-train` or a global-arena shard (argv[0] or the module after `-m`)
    *and* it names this machine's `--state-dir`/`--work-dir`, resolved against
    its own cwd. This is the opposite choice from `sweep_stale_work`, which
    matches loosely on purpose because there an over-match merely keeps a
    directory; here an over-match kills a process, so `tail -f` on a worker's
    log, an editor, or another machine's worker seen through the shared mount
    are all left alone. `--dry-run` (`./run.sh kill-dry`) lists the selection
    without signalling anything.
  - **It cleans up nothing, on purpose.** A killed worker leaves its scratch
    directory and possibly a per-model lock; the next `./run.sh start` sweeps
    it, publishing any unpublished archive from its sidecar first, and locks
    expire on their own. It does mark `loop_state.json` as `phase: killed`, so
    `--status` stops reporting a generation with nothing behind it.
  - `rl/killswitch.py` deliberately **imports neither torch nor `loop.py`** — it
    has to start in a fraction of a second on a box whose cores are all busy. The
    one constant it duplicates, `STATE_FILENAME`, is pinned to the loop's own by
    a test.
- **Residues of an interrupted run are swept at the start of every generation, and
  once more after the workers exit** (`loop.py::sweep_stale_work`, skipped with
  `--keep-work`). A loop killed mid-generation never cleans up after its workers,
  and the next run continues from a *new* generation number, so
  `work/gen<N>-w<K>/`, `work/agent-gen<N>-w<K>.pt` and any `work/arena-gen<N>/`
  would never be removed, taking trained models no ranking could see with them.
  The sweep first **publishes each abandoned worker's own `agent-*.pt`** into the
  shared store (named as the worker would have named it, registered at the rating
  its sidecar recorded; skipped if that name is already published), then removes
  the directory. The after-training pass is also how a worker that *crashed*
  before publishing still gets its model in. It additionally removes this
  machine's own stale `.<machine>-*.partial` in the models directory (a publish
  that died mid-copy) and stale `global-arena-shard-*` scratch in the temp dir,
  both only once untouched for an hour. **Safety rules that must survive any
  change**: (1) anything a running process still names on its command line is
  left alone — a worker can outlive a supervisor that died, and deleting its
  directory corrupts it; liveness comes from `/proc`, which only sees this host,
  which is correct because `work/` is this machine's own and never shared; where
  `/proc` is missing nothing is deleted; matching is by substring, so anything
  that merely *mentions* a worker's name (a `tail -f` on its log, say) keeps its
  directory around — the safe direction; (2) a directory whose archive could not
  be published is kept; (3) only the exact name shapes the loop itself creates
  are touched. **Never run the sweep on one machine against another machine's
  `work/` directory from a shell** — this host's `/proc` cannot see that
  machine's workers, so a live one would look abandoned.
- **Weights from scratch, settings from a parent** (`inherit_weights = false` in `[sweep]`,
  `--no-inherit-weights`; the fleet's setting since 2026-11-26, the user's choice). Every worker trains
  from scratch; a parent is still drawn (`inheritance_plan`, the same bands), but only among the final
  models of runs that also trained from scratch (`train.scratch_run_filter`: no snapshot, no run that
  resumed; `run_resumed` reads `resumed`, or `parent_label` on older models) that read what the
  worker's network reads (encoder, feature version, belief; any shape, which is a setting here),
  and the worker takes only its settings, perturbed as usual (`launch_worker` passes `--parent-label`,
  `--parent-checkpoint` and the ledger's `--parent-rating`, no `--resume`, no `--initial-rating`: the
  learner starts at the baseline). The sweep observation it writes is then `weights: scratch`, and its
  gain is the settings' step alone, against a parent that also started from nothing. Why: the best
  from-scratch version-5 run (2064) is close to the #1 (2082), and resuming the #1 does not make it
  stronger (P3, E10), so inheritance bought little at the top while confounding the sweep. The cost: a
  lineage's strength is what one run reaches, and a run from scratch is days (see "Early stopping").
  `--status` shows every worker as `.`. What follows is the `inherit_weights = true` behaviour.
- **Every worker inherits weights**, always (`inheritance_plan`). Without
  inheritance the loop only ever produces models exactly `--iterations` deep —
  it generates variety, not strength — and a
  from-scratch worker trains worse and is far likelier to blow past the `kl`
  "step too large" threshold early. The diversity that a fresh start would have
  supplied comes instead from the hyperparameter sweep below: the lineages
  differ by their *settings*, which costs nothing, rather than by throwing away a
  trained network. Inheritors take **distinct parents drawn at random from the
  `--pool-top-n` best-rated models on disk** (`training_pool.pick_parents`:
  rated, cycling only if there are fewer than needed), a different
  set every generation, so the population is competing lineages rather than
  copies. A model that has never been rated is not a parent. **Only models of the worker's own
  network can be parents** (`inheritance_plan(accept_path=)`, `train.same_network_filter`: the
  same trunk and head sizes, the same equity encoder, this build's encoding; read with
  `mmap` at ~7 ms a file and remembered for the life of the supervisor, since a published
  checkpoint never changes). The bands (top 10, 100, ...) are those of the *accepted* models;
  with none, the worker has no parent and trains from scratch, which the supervisor says in
  one line. `launch_worker`/`poker-train` keep the `parent_shape_mismatch` check as a net.
  **The frozen benchmark
  anchors are parents too** (`inheritance_plan(benchmark_dir=)`): they are ranked like any
  model and the child resumes from a *copy* of the checkpoint in `checkpoints/benchmark/`,
  which is only read, so the anchor and its pinned rating are untouched.
  - `--resume` reads `--checkpoint`, so the loop copies the chosen parent from the
    store into the worker's checkpoint path first (the store's file is only read).
    **Only weights carry over**: published models store no optimizer state, so
    Adam restarts cold. That costs a short transient (about one iteration) and is
    far cheaper than discarding the weights too.
  - **`run.sh` must not pass `--hands`** (nor any other
    swept axis). An explicit flag beats a default, so a pinned value silently
    overrides what `loop.py` decides. **The general rule: when a default moves in
    `loop.py`, check whether `run.sh` is overriding it**, because a default only
    governs the paths that do not. Pinned by
    `test_run_sh_does_not_override_the_axes_the_sweep_decides`, which reads the
    launch command out of `run.sh` and requires every swept axis to be absent.
  - **A worker with no parent starts from the fleet's own flags, and so from
    `config.toml`** (`loop.starting_hyperparameters`, then perturbed like any other
    worker: see below). That is how the first generation after an empty store is
    set: write `lr`, `hands`, ... in the `[starting-point]` section and every cold
    worker begins a step or two around them. There is no separate cold-start
    learning rate any more (`--fresh-lr` is gone): a random network does have
    further to travel, so if cold workers should train faster than the 3e-4
    default, set `lr` in the file. The same keys are what a hand-run `poker-train`
    uses as they are. `poker-loop` does **not** ignore them any more; pinned by
    `test_the_file_sets_where_a_worker_with_no_parent_starts`.
  - `--status` marks inheriting workers with `^` and fresh ones with `.`. Every
    row should read `^`; a `.` means the store
    had no parent to give, which is worth noticing rather than hiding.

- **Every worker of a generation trains with its own hyperparameters**
  (`loop.hyperparameter_plan`, recorded in the model it publishes by
  `train.run_metadata`), so a generation is a sweep and an outcome can be
  attributed afterwards to the settings that produced it.
  - **The axes** (`HP_AXES`): `--lr`, `--hands`, `--opponent-probability`,
    `--ppo-epochs`, `--clip-epsilon`, `--minibatch-size`, `--gae-lambda`,
    `--value-coef`, `--policy-max-grad-norm`, the two that decide
    how strong a field the worker draws, `--pool-top-share` and `--pool-top-n`, the annealing
    curves (`--lr-anneal-final`, `--lr-anneal-iterations`, `--entropy-anneal-start`,
    `--entropy-anneal-final`, `--entropy-anneal-iterations`) and how the styled opponents are
    drawn (`--style-share`, `--style-spread`, `--style-temperature-spread`, `--style-jitter`), and
    oracle guiding's share and length (`--belief-oracle`, a probability axis capped at 1, and
    `--belief-oracle-iterations`, a count where 0 stays 0; since 2026-11-18), and the trunks'
    width and depth (`--hidden`, `--num-layers`, since 2026-12-02; held when the weights are
    inherited, bounded by `_HP_BOUNDS`): 24 axes. **`--style-scales` is held fixed**: it is the calibration of each style axis's unit
    (`style_calibration.py`), not a setting, and `--style-spread` already widens them all.
    An axis at 0 stays at 0 (a float times anything; the two annealing counts by
    `_HP_ZERO_IS_OFF_AXES`, where 0 is "off"), so a style share or an annealing switched off in
    the file stays off.
    **`--pool-models`, `--global-sample` and `--global-sessions` are held fixed**:
    the first is the field's *size*, which is also what a run's cost scales with,
    and the last two are how the whole fleet's ratings are earned, so varying them
    would make runs incomparable rather than comparable along one axis. There are
    no ladders of allowed values any more: nothing draws a rung.
  - **Every worker multiplies a starting point by one of `HP_MULTIPLIERS`** —
    **x{0.8, 1.0, 1.2}, unbounded**, one independent draw per axis. That set is
    only the default: `--hp-multipliers` / `hp_multipliers = [...]` in `config.toml`
    (`[sweep]`) replaces it, a repeated value is likelier, `[1.0]` alone switches
    the search off, and a non-positive entry is a `ConfigError` (checked in
    `load_args`, so a bad reload keeps the previous values). The starting
    point is the weights parent's recorded settings, or, for a worker with no
    parent, the fleet's own flags (see above). Nothing is snapped onto a grid, so
    a lineage holds whatever its ancestors' draws multiplied out to and can walk
    arbitrarily far.
    - **Why unbounded.** The ends of any range were never measured, and a clamp
      would make a guess load-bearing: whoever wrote it would decide in advance the
      furthest the fleet could ever go. The real bound is selection — a parent is
      drawn from the `--pool-top-n` best-rated models, so a lineage that walks its
      lr up to something that breaks training rates badly and stops being a
      parent. An arithmetic clamp guesses where the edge is; the ranking finds out.
    - **The cost, accepted: a lineage really can drift far.** The step is a
      random walk in log space, so the spread after N generations is about
      `ln(1.2)*sqrt(2N/3)` — roughly 27x either way over 500 generations. Nothing
      stops that but the ranking.
    - **The multipliers are not symmetric in log space.** 1.2 is not 1/0.8, so
      the set's geometric mean is `(0.96)^(1/3) = 0.9865`: every axis of a
      lineage shrinks ~1.35% per generation with nothing opposing it but
      selection (a median lineage ends at `0.9865^60 = 0.44` of its start after 60
      generations). Accepted as it is.
    - **Only two limits survive, and neither is a range** -- for every axis but the
      network's shape, which stays in `_HP_BOUNDS` (see the shape note in the RL section). A
      probability axis is capped at 1.0 (`_HP_PROBABILITY_AXES`: `opponent_probability`,
      `pool_top_share`, `style_share`), because a probability above 1 is not one and both reach
      code that would quietly do something odd with it. And a **count axis moves
      by at least 1** whenever the multiplier is not 1.0, floored at 1
      (`_moved_count`).
    - **Why count axes need that rule.** Plain rounding looks sufficient and is
      not: `round(2 x 1.2) = round(2.4) = 2` and `round(2 x 0.8) = 2`, so **2 is
      absorbing in both directions** — and 2 is an ordinary `ppo_epochs`. So the
      rule is: round as usual, and only where that would leave the value where it
      started, step exactly one in the multiplier's direction. *Always* rounding
      away from the current value would fix the ratchet too and was rejected: it
      inflates the step wherever rounding was working, turning 6 into 8 or 4
      instead of the 7 or 5 that x1.2 and x0.8 actually ask for.
    - **The floor is 1, not 0.** `ppo_epochs` 0 is not a smaller setting, it is
      the absence of training, and 1 is the integer analogue of the fact that
      multiplying a positive value by 0.8 never reaches 0. 1 is reflecting rather
      than absorbing — the up draw from 1 gives 2. On `hands` and `pool_top_n` the
      floor is unreachable in practice, ~24 consecutive downward draws away.
    - An integer multiplied drifts off any grid an analysis could group by, so
      points are a continuum. That costs nothing that was not already lost,
      because an inherited point never could be read as a response curve (it
      correlates with its parent's quality by construction).
    - `HP_AXES` says *which* axes exist, so adding a name there is all it takes
      for a worker to move on it (it also needs a `Hyperparameters` field, a
      `--<axis>` flag and an entry in `train.REPORTED_AXES`). Pinned by
      `test_an_inheriting_worker_multiplies_every_axis_by_one_of_the_multipliers`,
      `test_a_lineage_is_never_snapped_back_to_any_grid`,
      `test_a_probability_axis_is_capped_at_one` and
      `test_a_count_axis_is_rounded_so_it_can_never_reach_zero`.
  - **Every worker perturbs something and none is drawn independently**
    (`hyperparameter_plan`), so a generation is a pure search. The only workers
    that do not inherit their parent's settings are the ones that *cannot* — see
    the fallback below.
    - **What that costs.** Sampling alone is a controlled experiment that never
      compounds; inheriting alone is a search that cannot be *read*: after a
      couple of generations the surviving settings are whatever the top-100
      happened to carry, so there is no comparison left to make and no way to
      tell a good setting from a lucky lineage. The fleet can find a good
      configuration and cannot say *why* it is good.
    - **And nothing anchors the search** except the ranking that picks parents —
      and `HP_MULTIPLIERS` is not symmetric in log space, so every axis of every
      lineage shrinks ~1.35% per generation on average with no cohort at the
      centre pulling against it. Accepted as it is.
  - **The arm is recorded in every published model** (`hp_arm`: `inherited`,
    `sampled-fallback`, and `sampled` only from a hand-driven `poker-loop` with no
    plan). Not bookkeeping: an inherited point correlates with its parent's
    quality *by construction*, because the parent was drawn from the top 100, so
    it cannot be read as a response curve. `poker-train` records the field and
    never acts on it — which arm a worker is in is a `poker-loop` decision.
  - **The fallback is the whole of the non-inherited population, and it is not a
    choice.** A worker can only inherit from a parent whose checkpoint actually
    carries the metadata; with no parent, or one without it, there is nothing of a
    parent's to perturb, so that worker perturbs the fleet's own starting values
    and is labelled `sampled-fallback` (the name predates the change, when it drew
    a rung of a ladder, and stays because it is recorded in published models and
    read by the monitor and dashboard). The generation header prints the count,
    which is the only signal that inheritance is working at all: a metadata
    regression would quietly turn every worker into a restart from the flags.
  - **Hyperparameters are inherited only from the weights parent.** Perturbing
    the settings of a model this worker is not resuming from would attribute a
    configuration to a run that never had it.
  - The plan is reproducible from `--seed-base`.
  - **`inherit_hyperparameters = false` stops a worker starting from its parent's
    settings.** Every worker then perturbs the fleet's own values (`[starting-point]`
    in `config.toml`, or the flags) by one of the multipliers, whoever its parent
    was, labelled `sampled`: one independent step from the same starting point, so
    nothing drifts off it and the points *can* be read as a response curve (the
    `sampled` arm's original meaning). The weights are still inherited, and the
    optimizer, if switched on, still steers the multipliers. The supervisor prints
    "non ereditati" and `hyperparameter_plan` is called with every parent `None` and
    `fallback_arm=HP_ARM_SAMPLED`. `launch_worker` passes `--parent-label` only to a
    worker whose arm is `inherited`: one that stepped from the toml took no step from
    its parent, and a "toml minus parent" difference would put the parent lineage's
    drift into the optimizer's evidence as if it were an effect, so no observation is
    written. `--no-inherit-hyperparameters` is the flag; re-read every generation.
  - **An optimizer steers the multipliers, toward Elo gained per unit of compute**
    (`rl/sweep_optimizer.py`, `rl/sweep_log.py`; pure Python, no torch; `--sweep-*`
    flags and the `[sweep]` section of `config.toml`; `--no-sweep-optimizer` restores
    the uniform draw). The multipliers are still `HP_MULTIPLIERS`, still per axis;
    what changes is *which one* an axis takes.
    - **The evidence is one file per finished child**, `<global-dir>/sweep/<label>.json`
      (written once, atomically, by `train.py::record_sweep_observation` right after
      the model is published): the parent's label and published rating, the child's
      published rating, the **CPU seconds** the child cost up to publication
      (`time.process_time()`, not wall time: a machine running twenty workers would
      bill a setting for its neighbours) and both sets of axes, so the step is the
      difference. Only a worker that resumed from a named parent with settings on
      record writes one (`--parent-label`, passed by `launch_worker`; a no-parent
      worker has no step to report). **Models published before this existed carry no
      parent and cannot be backfilled.** A worker from scratch with its parent's settings
      writes one too (`--parent-checkpoint`), marked `weights: scratch`; the rest are
      `inherited` (a record without the field included), and the supervisor reads only the
      kind it is making (`read_observations(weights=)`, the window counted among them), so with
      `inherit_weights` off the optimizer is uniform again until `sweep_warmup` children from
      scratch have finished.
    - **Gain is `child rating - parent rating`**, the child as published (earned against
      the pinned anchors) and the parent as the ledger held it when the child started, frozen in the file, so a pruned parent takes no evidence
      with it. The parents come from the top of the ranking, so their ratings are
      biased up and the mean gain is negative for reasons unrelated to settings; the
      regression carries the parent's rating as a nuisance term for that.
    - **The model**: a Bayesian ridge regression of gain on the *realised* log-steps
      of every axis (`log_step`: the GAE lambda on its complement, a move off exactly
      0 as a fixed step), prior sd `PRIOR_SD` 15 Elo per unit log-step so twenty noisy
      coefficients do not chase noise; plus a ridge regression of log CPU on the log
      *levels*, which gives each axis a **cost elasticity**. The value of a step is
      `beta - G * elasticity` with `G = max(mean gain, --sweep-min-gain)`: the
      derivative of `gain / cost`, floored so a fleet whose children no longer
      improve does not turn the objective upside down (with `G <= 0` more cost would
      look like a benefit).
    - **Thompson sampling, one posterior draw per worker**, so where evidence is thin
      workers disagree and the fleet keeps trying both directions. An axis takes the
      largest multiplier if its sampled value is positive, the smallest otherwise;
      with probability `--sweep-explore` (0.35) it is drawn uniformly anyway, because
      an axis every worker moves the same way stops varying and stops being
      estimable. **Uniform until `--sweep-warmup` (150) children have been seen**, and
      then identical to the old draw from the same rng.
    - **Expect it to be slow and weak.** A gain is the difference of two ratings each
      with sd ~10 Elo, a x1.2 step is worth a couple, so firming up twenty axes takes
      hundreds of children (~6 generations of 25 workers just to warm up). The model
      is linear in the step and fitted over the last `--sweep-window` (1500) children:
      it says which way is uphill *where the fleet has been lately*, not where the
      optimum is.
    - **It never stops a generation**: a failure reading or fitting prints
      "ottimizzatore saltato per errore" and the draw is uniform. **`sweep_optimizer =
      false` (the shipped setting) still fits and prints the report** every generation,
      marked "spento: solo osservazione", and only withholds the policy, so the draw is
      the old uniform one while the evidence and the estimate keep accumulating (the
      observation files are written by `poker-train` whatever the switch says); that
      is how one decides whether to turn it on. Each generation
      prints the estimate per axis (effect of a x1.2 step, gross, cost %, net, and
      the probability it is worth it) in the supervisor log -- **read it before
      trusting it**; an estimate whose intervals all straddle 0 is the optimizer
      saying it has learned nothing, and the fleet is then just the old sweep with
      35% fewer holds. `parent_label` is in `config.LOCAL_ONLY` (a per-run value).
  - **The response variable is `benchmark_bb100`**, recorded in the same
    metadata: the pass against the anchors plays the published model over 500
    sessions of 1,000 hands, so 500,000 hands, at no extra cost because those
    hands are played anyway.
  - **Run lengths are deliberately ragged**, since `--hands` is swept: a worker
    drawing 320 finishes in well under half the time of one drawing 800. The Elo
    fill-in phase below is what the difference is spent on.
  - **Each worker prints what it was configured with, into its own log**
    (`phases.hyperparameters_marker`, `iperparametri: hp_arm=... lr=... hands=...`).
    The values exist in three places -- the worker's command line, the
    supervisor's log and the metadata inside the published model -- and *none of
    the three is what a watcher reads*: `--status` and the dashboard parse the
    worker's own log and nothing else. It also makes an archived log
    self-describing.
    - Deliberately `key=value` pairs, not a fixed-shape line:
      `parse_hyperparameters` hardcodes no key, so adding an axis needs no change
      in the watcher. The line is built from `run_metadata`, so it cannot
      disagree with what rides inside the checkpoint.
      `test_every_axis_of_the_sweep_is_one_the_worker_reports` fails if an axis
      is added to `HP_AXES` and not to `train.REPORTED_AXES`.
    - **Where to read it**: `--status` gains one `sweep :` line (how the
      generation splits between the arms, and the range of `lr` and `hands`) --
      one line, because the per-worker table has no room for more columns. The
      dashboard carries the full per-worker set in the **expanded panel** (click a
      row), above the training curves, plus a per-machine pill with the arm
      split. It rides in the `/api/status` payload the page already polls, so
      opening a panel costs no extra request. A log without the line records
      nothing, and every reader treats that as normal rather than as an error.

- **A worker that finishes early fills the wait with Elo passes instead of
  idling** (`train.run_elo_fill_in`, `--elo-fill-in`; on by default in
  `poker-loop`, off by default in `poker-train`). Run lengths are deliberately
  ragged — `--hands` is swept — so several workers a generation finish well
  before the slowest, and on a big box that would be hours of cores doing
  nothing every generation.
  - **Why Elo and not more training.** Training more would publish more models,
    and the store's problem is not that it holds too few but that few of them
    have a rating worth anything: a pass seats ~50, so a given model comes up
    rarely and can sit for many generations on the number its own training run
    published. And a longer run is not comparable with the others in its
    generation, which is the whole point of the sweep — the fast workers are fast
    *because* they drew fewer hands, so extra iterations would erase the very
    axis being measured. Rating passes touch no published model's weights, only
    what is known about them. The fast workers become the fleet's rating engine.
  - **When it stops: a flag, or a cap in minutes.** The supervisor's stop flag
    ends the phase as soon as it is seen (checked between passes, so the pass in
    progress finishes; a flag already up means no pass at all -- there is no
    minimum, `--fill-min-sessions` was removed). `--fill-deadline-minutes`
    (**150**) is the *only* cap, and it
    is expressed in minutes on purpose: a maximum number of passes would cap the
    work, while what actually has to be bounded is how long a worker can hold its
    core when nobody is coming to release it (a supervisor killed
    mid-generation, a state directory that moved). Pinned by
    `test_the_cap_is_only_ever_expressed_in_minutes`.
    **The cap counts only once nobody is left to wait for** (since 2026-12-01, the
    user's request): while any worker of the generation is still doing its own
    work, the supervisor touches `FILL_HOLD` beside the stop flag at every poll
    (`phases.fill_hold_path`, `wait_for_workers`), and a filling worker that sees its
    mtime move since its last look restarts the cap from now and never stops on it
    (`run_elo_fill_in`, `_hold_beat`: only the change is read, so the NFS server's
    clock and the host's need not agree). When they are all done the stop flag goes
    up at once, so in practice the cap ends a worker only after its supervisor died.
    Before, it ran from the moment a worker began filling, and with runs of 800 to
    3,000 iterations (early stopping) the fast workers hit it (`config.toml` had
    raised it to 1,000 minutes) and left their cores idle while the slow ones
    trained on. The log says "altri worker ancora al lavoro, tetto sospeso" in
    place of "tetto fra Xm" while it is held. The hold is removed with the stop
    flag at the start of every generation. Pinned by
    `test_the_deadline_waits_while_another_worker_is_still_training` and
    `test_the_hold_is_touched_at_every_poll_while_a_worker_is_still_working`.
  - **The handshake, and the deadlock it exists to break.** A filling worker
    does not exit — it is waiting for its supervisor — and a supervisor that
    blocked on the worker's exit would wait for exactly that worker, each holding
    the other until the worker's deadline expired. So the worker creates
    `draining` in its own scratch directory, meaning "I am done with my own work
    and only killing time"; the supervisor polls every `FILL_POLL_SECONDS` (10)
    and, when **every worker still alive** says that, creates `FILL_STOP` in its
    state directory, which the workers check between passes. Both names live in
    `rl/phases.py`, with the stage names and for the same reason: a name that
    drifted between the two modules would not fail, it would leave every worker
    filling until its deadline.
    - Both files are on the machine's **own** disk, never the shared volume: a
      shared stop flag would have the first machine to finish a generation
      release every other machine's workers too.
    - The stop flag is **removed at the start of every generation**, before
      anything is launched — a flag left by the previous one would release this
      generation's workers the instant they reached the phase.
    - The `draining` marker is removed in a `finally`, the error path included,
      or the next generation's supervisor would read a stale directory as a
      worker already draining.
    - `wait_for_workers` polls instead of blocking and still reports every
      non-zero exit, which is what the generation record and the fleet-outage
      diagnosis both read.
  - **A fill-in pass is small and biased: `--global-sample` 50 models,
    `--fill-sessions` 10, so 10,000 hands and a few minutes.** The
    end-of-run pass is 100 sessions (`--global-sessions`) and takes far longer; a fill-in pass is a
    unit of *waiting*, so it has to be short enough that the worker notices the
    stop flag soon after it goes up and short enough to re-draw often — a long
    wait is then many independent draws rather than one stale one, and the
    ranking is re-read every pass because the previous one just moved it. What
    it does not avoid is loading the drawn models, which is why it is not made
    shorter still.
  - **It draws through `tiered_draw`, and so does the end-of-run pass.** The
    seats are split equally between the tiers of `--draw-tiers` (`draw_tiers` in
    `config.toml`, same syntax as `parent_tiers`: `"10, 100, 1000, all"` is a
    quarter each of ranks 1-10, 11-100, 101-1,000 and everyone else). Tiers are
    nested cutoffs turned into disjoint bands, a tier listed twice gets twice the
    share, three tiers get a third each, and unrated models join the `all` band.
    The workers get the value from the supervisor like every other flag. With the
    default the top ten cannot fill their 12-13 seats, so they are all seated in every pass
    and the shortfall spills uniformly over the models not yet drawn. The top is
    the only part of the ranking anything reads — `pick_parents` draws from the
    best 100. **The fill-in passes lift `trigger_size` to `NO_PRUNE_TRIGGER` and
    can never prune**; the end-of-run pass does *not*, see the next section for
    what that costs. Pinned by `test_a_fill_in_pass_can_never_prune`.
  - **Torch-free at import** (it reaches torch only through `global_arena`'s
    function-local imports), so its tests run in the ordinary suite and it starts
    instantly. Pinned by a test.
- **Trigger for a pass: the end of every single `poker-train` run**, not once
  per `poker-loop` generation — `--global-elo` (on by default;
  `--no-global-elo` to opt out) is checked as the very last thing `main()`
  does, in both standalone `poker-train` and every worker `poker-loop` spawns.
  Many workers finishing together is fine: they merge concurrently.
- **A pass is N sessions, with no per-model debt.** `play_global_sessions(sessions=N)`
  plays N sessions of `--session-hands` (1,000) hands; each seats
  `num_players` distinct models drawn uniformly at random from the sample (the
  ~50 drawn by `tiered_draw` plus the anchors), so how often a model plays is
  whatever the draw gives it (~`N x players / sampled` on average, with the
  spread chance brings). It replaced "every drawn model owes G games", which
  needed a queue to guarantee the count, a progress bar in owed games, and a
  second knob that meant "per model" in one tool and "per pass" in another.
  Defaults: `DEFAULT_GLOBAL_SESSIONS` 100 (end of run; the old 12 games each was
  ~110 sessions), `DEFAULT_FILL_SESSIONS` 10 (fill-in; the old 1 game each was ~10),
  and the two hand-run tools measure their length in total sessions, not passes:
  `benchmark_arena` by its convergence rule (`--arena-min-sessions` ..
  `--arena-max-sessions`) and `poker-elo` by `--elo-sessions`, which it plays as
  successive samples of `--global-sessions` of them (the last takes what is left).
  `--games-per-model` and `--passes` are gone from those two CLIs. The sharded path
  splits the sessions exactly (`shard_sessions`).
- **Sampling is by rating band, in every pass that draws from the population**
  (`global_arena.tiered_draw`, passed through the `draw` hook): `run_population_sessions`
  draws `--global-sample` (~50) models from `discover_population(root)` — every
  model in `checkpoints/models/` — plus `--global-benchmark-sample` (~5)
  uniformly from `discover_benchmark_population`. The population draw gives
  each tier of `--draw-tiers` an equal share of the seats (by default a quarter to
  each of ranks 1-10, 11-100, 101-1,000 and the rest; the end-of-run pass and the
  fill-in passes alike). Pinned by `test_three_tiers_give_a_third_of_the_seats_each`.
  - **Cost, accepted: the end-of-run pass prunes under a biased draw.**
    Eligibility for deletion is a percentile of `games`, so the top bands (seated
    every pass or every other pass) become eligible sooner and the tail stays
    below the percentile and immune; the pruning then removes, *among the eligible*, the
    models that play most like another (see "Pruning by diversity").
  - A model never before seen is bootstrapped at the default rating when it
    first plays; a benchmark draw is bootstrapped `frozen=True`.
- **K follows a 20-step staircase approximating the optimal gain, and one
  schedule rates everything.** A flat K made a model with a thousand games move
  as much per session as a newcomer, so a well-determined rating still jumped
  around. `PoolRegistry(k_schedule=...)` gives each registered member its own K
  from its own `games` (`k_for_games`, tiers in `DEFAULT_K_SCHEDULE`): **20 tiers
  from 16 down to 0.01**, each a factor 1.4745 below the one above — 16 below 20
  games, then 11, 7.4, 5.0, 3.4, 2.3, 1.6, 1.05, 0.72, 0.49, 0.33, 0.22, 0.15,
  0.10, 0.07, 0.047, 0.032, 0.022, 0.015 and 0.01 from 60,000.
  - **Where those numbers come from, because it is derived rather than tuned.** A
    1000-hand rated session measures a rating with a standard deviation of about
    **238 points** — Elo reads only the *sign* of each pair's chip delta, and the
    zero-sum structure correlates the learner's five pairwise comparisons at
    exactly 0.5, so they are worth 2.18 independent Bernoullis. For a quantity
    that does not move, the gain that extracts all of that evidence and no more is
    Kalman's, and in Elo's parametrisation it is exactly hyperbolic:
    `K_t = 1/(slope·(t + V/P0))` with `slope = 0.001421` and `V = 238² = 56,864`.
    The staircase is geometric in `(t + 35)`, and the two ends fix the ratio:
    `16 / 1.4745^19 = 0.01`, with 0.01 sitting at `704/0.01 − 35` ≈ 70,000 rated
    games. A staircase is necessarily low at the start of a tier and high at the
    end; at this ratio the worst tier is ~4.5% off the curve.
    Pinned by `test_the_staircase_tracks_the_hyperbolic_gain_it_approximates`,
    which checks each tier against the curve at the middle of its own range
    rather than against a literal, holding the open-ended bottom tier to a looser
    bound because it cannot track a falling curve.
  - **`V/P0` is the one number here that is an estimate, and it is where "we
    already know roughly where this model sits" is encoded.** A run inherits its
    parent's rating rather than starting at 1500, so `P0` is how far a child's
    strength differs from its parent's — taken at sd 40, giving an offset of 35.5
    and a first-session K of 20 instead of the 105 an uninformative prior would
    ask for (capped at the 16 of the first tier). Set it too low and the inherited
    rating is thrown away; too high and the inherited error persists, which matters
    because `pick_parents` draws from the top 100 and that is a positive feedback
    loop. At this offset the inherited value carries only ~6% of the weight of
    the final rating after 600 rated sessions.
  - **The bottom tiers are headroom, not live tiers.** The thresholds at the
    bottom exist because game counts only grow; the bottom tier is inside the
    range the *frozen anchors* occupy, and their deltas are discarded anyway — so
    read anything below ~0.2 as a promise the curve keeps rather than as a live
    tier. Count only the **non-frozen** members when asking which tiers are live:
    counting the anchors in makes the low tiers look live when they are not.
  - **The whole of a run is one continuous session count, from its first
    validation session to publication.** `SelfPlayTrainer` starts at
    `learner_games = 0` and counts one per rated session; `evaluate_against_pool`
    reads its K from the schedule through the `k_factors` override on
    `record_session_with_ratings` (the learner is deliberately **not** a registry
    member — it changes every iteration, so persisting it would rate a moving
    target, which is exactly why its K has to be handed over rather than looked
    up); and `rate_against_benchmark` takes that count as `games` and keeps
    incrementing it. So a run's ~100 validation sessions take it from 16 to **5.0**
    by the time it reaches the anchors, and its 500 sessions there end at **1.05**,
    which is the tier it enters the global ranking in.
    **There is no flat K anywhere** (`DEFAULT_K_FACTOR` and `PoolRegistry.k_factor`
    were removed): every K comes from the schedule in `config.toml`, and
    `pairwise_elo_delta` *requires* a K for every participant and raises
    `ValueError` for one without, rather than guessing.
  A session is rated at the experience the model had *when it sat down* (K read
  before `games` is incremented), an explicit `k_factors` entry wins over the
  schedule, and an unregistered participant nobody names is an error. Two
  consequences: a session is not exactly zero-sum in rating (each side moves by
  its *own* K). That does not matter here: frozen anchors never move, so exact
  conservation never held, and a ranking only needs the *order* to be right. A
  veteran converges more slowly to a genuinely changed strength, which is the
  intended trade. A registry built without a schedule (`k_schedule=None`) can
  only be read, or rate sessions whose every K the caller names in `k_factors`:
  the in-memory registry of a training run is one, and `SelfPlayTrainer` names
  the K of the learner (which is not a member, so there are no `games` to look
  up) and of each frozen member it seats.
- **Frozen Elo anchors**: `PoolMember.frozen` pins a member's rating forever (the
  benchmark anchors, and the opponents in a training run's in-memory registry) —
  `record_session_with_ratings` still scores it normally against everyone else
  and still counts its `games`, it just never applies its own delta. A frozen
  member is a fixed reference point the rest of the scale is measured against.
  - **`rl/benchmark_arena.py` is the single deliberate exception**, and the only
    code in the project that writes an anchor's rating. Nothing imports it; it
    is run by hand (`python -m pokerlab.rl.benchmark_arena --workers 10`), rarely.
    It exists because an anchor is pinned at whatever rating it held the instant
    it was promoted — one number from the ordinary passes, earned against a field
    that no longer exists — and the anchors are never rated against *each other*,
    so nothing else checks that they sit correctly relative to one another. It
    plays them among themselves and settles that, printing every anchor with its
    rating at every checkpoint. It bypasses `record_session_with_ratings` (which
    would refuse) and writes the member files itself, one at a time under its own
    lock, re-reading each so only `rating` is overwritten and
    `games`/`ref`/`frozen` survive.
    - **How long it runs is measured in sessions, never in passes** — the
      convergence rule is in sessions too. The run breaks when
      `sessions >= --arena-min-sessions` **and** `drift <= --arena-tolerance`,
      where `drift` is the **net** movement — where a rating sits now against where
      it sat at the latest checkpoint at least `--arena-window` sessions ago, not
      the distance travelled in between, so a rating jittering around a settled
      value scores ~0 however far it wandered. It is the **worst** anchor, not the
      mean: one anchor still moving means the order is not settled however quiet the
      others are. Until a checkpoint that old exists `drift` returns `inf`, so
      convergence can first fire after `max(min-sessions, window)` sessions.
      Defaults: tolerance 1.0, window 4,000, min 10,000, max 100,000 (the old 20, 50
      and 500 passes of 200 sessions).
      - **`--arena-max-sessions` is a safety cap, not a failure, and it is exact.**
        Hitting it prints "NON CONVERGE" and then does everything a converged run
        does — the ratings were already written at every checkpoint and the snapshot
        is refreshed. It only means the ratings were still moving.
        `--arena-max-sessions 0` plays nothing and only refreshes the snapshot.
      - **`--arena-tolerance` is not scale-free: it has to be read against the K.** An
        anchor moves at most `k x 0.5` per session (`pairwise_elo_delta` divides
        each pair's change by the opponents faced), so at most
        `k x 0.5 x` the sessions an anchor plays in a window (`--arena-window` x
        players / anchors on average). A tolerance of 1.0 is a real test only when
        the K is small enough that a window moves an anchor by about that much; with
        a large K a single window can shove an anchor further than the whole ladder
        spans and the tolerance will essentially never be met, so the run always
        burns `--arena-max-sessions`. Read the tolerance against the K the anchors
        actually sit at.
    - **It plays in batches of `--arena-checkpoint-sessions` (200, `config.toml`),
      and a batch is a checkpoint, not a pass**: it decides nothing about the
      ratings a run ends with — only how much of a killed run is lost (at most that
      many sessions), how often someone watching sees the anchors move, and the
      granularity at which the convergence test runs (so convergence is detected at
      the next checkpoint, up to one batch late). The write is cheap, so a small
      value costs nothing in process; with `--workers` every batch spawns its shards
      afresh and each loads every anchor, so a very small one pays that startup
      over and over (the startup projection counts it). The last batch takes what is
      left of the cap. Pinned by `test_the_arena_never_plays_past_the_maximum`,
      `test_the_arena_stops_when_the_ratings_settle_but_not_before_the_minimum` and
      the `drift` tests.
    - **At every checkpoint it prints the per-group line and the full per-anchor
      table** (`format_series_line`: each directory group's mean rating, its span,
      and how far its mean has moved since the run started), because watching the
      anchors sort themselves out is the whole point of the run.
    - **It writes the ratings at every checkpoint, not once at the end.** The
      write is one small file per anchor, each under its own lock and re-read so
      only `rating` is overwritten -- milliseconds against minutes of play. Writing
      once at the end would lose everything if a multi-day run were killed.
      - **The shared `registry.json` snapshot is refreshed in the same breath**,
        forced, at every checkpoint. The member files are the truth but nothing reads
        them one at a time: `--status`, the dashboard and the GUI's default table
        all read the snapshot, and `write_snapshot`'s own staleness rule only
        rewrites it when some other writer happens along. A long run holds
        the anchors for *days*, so refreshing only at the end would leave the whole
        fleet reporting the ratings the run started from. A failure is caught and
        reported rather than allowed to end a multi-day run. `--dry-run`
        refreshes nothing, like every other write. Pinned by
        `test_every_checkpoint_refreshes_the_shared_snapshot` and
        `test_a_dry_run_refreshes_nothing`.
    - **`--workers N` shards each batch across N local processes**, reusing
      `global_arena.play_sharded` -- playing parallelises perfectly, rating does
      not, so the sessions come back and are rated here in one place. It is the
      only thing that makes a run finish in hours: it is the sessions
      of `--session-hands` hands up to the cap. A projection of the minimum and the
      cap is printed at startup, so a two-day run cannot be launched by accident.
      - **The projection has to include the shard startup.** Every batch spawns
        `workers` fresh processes and each imports torch and loads *every* anchor
        before playing a hand — `workers x anchors` checkpoints pulled over one NFS
        mount — so the cost goes with their product, not with one shard's startup.
        The projection adds `batches x workers x anchors x 0.0039` minutes (calibrated on a
        single point, so read it as an order of magnitude). Note how the startup
        term can dominate: *more* workers stops helping well before the cores run
        out, and the number grows faster than the anchor count since both terms
        scale with it.
      - **Never raise `OMP_NUM_THREADS` instead.** `OMP_NUM_THREADS` sizes
        torch's *intra-op* pool -- how many threads split one tensor operation --
        and here that operation is a batch-of-one forward pass through a small
        MLP. Threads inside one process buy almost nothing, while one process per
        core scales with the core count (measured on a 32-core box: one process
        with 15 threads ≈ 1.1x one thread, fifteen one-thread processes ≈ 15x),
        because torch is only about a third of a hand's cost; the rest is
        `encode_observation`, the legal-action masks and the betting state —
        Python bytecode no torch thread can touch, and which the GIL would
        serialise even if they were Python threads. Shards are therefore launched
        with `OMP_NUM_THREADS=1` (and `MKL_NUM_THREADS=1`, since torch may route
        an op through MKL rather than OpenMP and each reads its own variable).
        Under load it is far worse than 1.1x: threads of several processes
        contending for the same cores collapse, and a fleet machine running 10-20
        workers is always in that regime, so the safe setting is one thread per
        process, always.
    - **A flat K is what keeps the anchors' mean fixed** (the arena uses the
      staircase, see below, so this is a property to know rather than one it has):
      `pairwise_elo_delta` is zero-sum for a flat K (a pair's two deltas are equal,
      opposite and divided by the same count), so a closed population playing
      itself redistributes rating without moving its centre. The per-experience K
      schedule breaks that cancellation.
    - Every rating is written to a timestamped JSON backup under
      `global/benchmark_arena_backups/` before anything is touched, and
      `--restore <file>` puts them back (`games` and `frozen` preserved).
      `--dry-run` plays and reports without writing.
- **Pruning trigger: the real on-disk population reaches
  `--global-trigger-size` (`config.toml`: 5,000; the code's default 10,000).** That is the whole
  rule: whenever `len(discover_population(...))` — the number of files in `checkpoints/models/`
  (one per network) — is at or above the trigger at the end of a merge, a
  pruning pass runs. Each pass removes `global_eliminate_fraction` (10% in the file since
  2026-11-30) of the eligible models, which takes the count below the trigger (5,000 -> ~4,500),
  and it fires again when the backlog has grown back to it. It is *not* keyed to how many models the ledger has rated (the ledger only
  grows by the handful each pass samples, the real population is the whole
  backlog). Pruning is serialised by an exclusive `__prune__` lock (30-minute
  TTL) that stops two machines pruning — or admitting the same new benchmark
  anchor — at once; it does **not** stop ordinary merges, and the population is
  recounted *after* taking it so a pass that another machine just finished is not
  repeated on a stale count.
- **Elimination physically deletes the checkpoint file. This is deliberately
  destructive, not bookkeeping.** `_eliminate` removes `--global-eliminate-
  fraction` of the *eligible* members, chosen by how alike they play, never by rating
  below the protected top (see "Pruning by diversity" below): the non-frozen ones outside the
  `--prune-protect-top` (100) best-rated whose `games` is at or
  above the `--global-protect-percentile` of games played among the
  models rated so far (`config.toml`: 0, so any model rated at all; the code's default the
  25th) — never below it, since a rating built on a handful of
  games is not evidence. The percentile is low on purpose: eligibility is a
  *percentile of games*, so any draw that seats some models more often than
  others — and `tiered_draw` deliberately does — makes the well-played eligible
  sooner and leaves the rarely-drawn tail permanently immune, which would have
  the pass eat the middle of the population instead of its bottom. A lower
  percentile widens the eligible set; the accepted cost is that a pass removes
  more models, so prunes fire less often and bite harder. **There is no absolute
  minimum-games floor**; with nothing rated yet the percentile is undefined and
  no pruning happens. **The count is the fraction of every eligible model**, signed or not
  (it used to be of the signed ones only, so a store signed a little was barely pruned). Each
  doomed model is then locked individually and re-read
  fresh, so one being rated at that moment is skipped rather than deleted from
  under a merge, and the next in the order goes in its place, so the count holds. Every confirmed model has its `.pt` removed by
  `delete_checkpoints` (resolved through a fresh `discover_all_copies()`, never
  through `ref`) and its member file removed. **Nothing is promoted to the
  benchmark by pruning** — see the next section.
- **How a model becomes a benchmark anchor** (`global_arena.py::
  add_benchmark_candidates`, called by `train.py` right after the run's
  population pass):
  - Population = non-frozen members whose checkpoint is in `models/`. A model
    qualifies when its `games` are **above the 90th percentile**
    (`--benchmark-games-percentile`) of that population's games and its rating is
    **more than 10 points** (`--benchmark-margin`) above the best anchor; both
    are in `config.toml` `[anchors]` and `poker-loop` forwards them to the workers,
    the only place `add_benchmark_candidates` runs.
  - Candidates are taken from the lowest rating upwards and each must also clear
    the previously added one by more than the margin, so anchors stay at least 10
    apart instead of a cluster joining at once.
  - **With fewer anchors than a table needs (`minimum_anchors` = largest table - 1, so 8)
    it bootstraps instead**: it fills the missing places with the models whose ratings
    are as far apart as possible (`spread_pick`, farthest-point selection: the strongest,
    the weakest, then each time the one furthest from everything chosen, existing anchors
    included), with no percentile and no margin. Nothing can be stronger than a best
    anchor that does not exist, and the pass against the anchors cannot seat a table
    until it has 8; and a ladder with both ends and an even spread measures a new model
    better than eight near-identical strong ones. The rating of a model with few sessions
    is a weak reason to freeze it, accepted because an empty benchmark is worse; the
    arena run it requests settles them against each other. Models that have not played
    at all are used only when the played ones run out. Once the count is met the ordinary
    rule applies.
  - An added model is *moved* into the flat `checkpoints/benchmark/`, every other
    copy deleted, `frozen=True` at the rating it holds, `ref` rewritten. No
    re-settling by hand. Held under the `__prune__` lock so a prune cannot
    delete it mid-move.
  - **Every addition requests a `benchmark_arena` run**
    (`global_store.request_benchmark_arena`, claimed by one supervisor between
    two generations, `loop.py::run_requested_benchmark_arena`): launched with no parameter flags, so it
    runs with what `config.toml` sets under `[benchmark-arena]` (`arena_min_sessions`,
    `arena_max_sessions`, `arena_tolerance`, `arena_window`, `arena_checkpoint_sessions`; the supervisor only forwards `--config` when it was given
    one), logged to `arena-gen<N>.log`. A failed
    run is not retried. **Only the newest arena writes**: each run takes a turn as it starts
    (`global_store.take_arena_turn`, `benchmark_arena_current.json` in the global dir) and checks
    it before every write; an older one that finds it taken stops without writing and exits with
    `ARENA_SUPERSEDED_EXIT` (3), which the supervisor retires like a success. The claim stops two
    machines running one request, not a second request starting an arena while the first plays:
    that happened, and the two overwrote each other's anchor ratings at every checkpoint. A run
    that takes over waits `SUPERSEDE_GRACE_SECONDS` (30) before reading the ratings; `--restore`
    takes the turn too, `--dry-run` does not. **The arena always uses the hyperbolic K staircase**:
    each anchor's K comes from its own `games`, so a session is not zero-sum and
    the anchors' mean is not exactly fixed — veterans at the bottom tier barely
    move, a new anchor moves most.
  - **Do not use `delete_checkpoints` on an anchor**: `discover_all_copies` only
    looks in `models/`, so it silently deletes nothing from `benchmark/`. Removing
    an anchor's member file and leaving the `.pt` behind lets the live fleet
    re-register the orphan as a frozen anchor at 1500 with few games. Delete the
    file *and* the member together, and never one without the other.
- **A member is `label`, `ref`, `rating`, `games`, `frozen` and how it plays**
  (`style`: `[events, opportunities]` per `engine/stats.py` statistic, and
  `style_hands`, at most `style_log.STYLE_WINDOW` seat-hands). `kind`, `iteration` and
  `benchmark` are gone: every member is a model, and the other two were read by nothing.
  Descriptive only: nothing ranks or draws on it. **It is measured wherever a model plays
  and kept current**: the training run's own window (the first value); the benchmark pass
  (`BenchmarkRating.style`, folded into it before publishing, so the published style is
  mostly the 500,000 hands against the anchors); and every population/Elo pass, where
  `play_global_sessions(styles=)` fills one `StyleTally.export` per session, carried in the
  pending file's `styles` list (aligned with `sessions`, requeued with them) and merged by
  `_apply_session` under the member's lock. `style_log.merge_style` adds counts and, past
  the window, scales old and new down together so the oldest evidence fades without a
  record of where each hand came from. The sidecar carries it too, so a salvaged model
  keeps it. `benchmark_arena` does not update it (anchors get it from the ordinary passes).
  **No reset is needed**: `member_from_json` takes the fields a member has and leaves out
  the rest of the stored entry, whatever it is called (so no list of old names is kept),
  and a field the file lacks takes its default; the file is rewritten in the new shape the
  next time it is written. A member with no style
  gets one two ways: the supervisor copies the `style`/`style_hands` its checkpoint was
  published with (`global_arena.backfill_member_styles`, at the start of every generation,
  at most 50 checkpoints a call, each label tried once per supervisor process), and every
  pass that seats it measures one. The shard output changed shape (`{"sessions", "styles"}`).
- **`ref` is a real, maintained path, not a hint.** A member's `ref` is where its
  checkpoint is *now*, relative to the same root the passes run from
  (`checkpoints/...`). It is kept current three ways: promotion into the
  benchmark rewrites it; every pass that plays a model refreshes its `ref` from
  the disk discovery it already did (`_apply_session`); and
  `repair_member_refs(global_dir, root, machine=...)` sweeps all members at once
  for the models that have not played since their file moved. A stale `ref`
  would make `discover_global_top_models` silently drop top models from the
  GUI's default table, so that function also falls back to finding the
  checkpoint by label, degrading to "a bit slower", never to "missing".
- **Hard rule: `registry.json` under `checkpoints/global/` is a snapshot, never a
  source of truth.** The truth is the member files. Write it only through
  `write_snapshot`, and never read it to *decide* anything that changes state
  (merging and pruning read `load_global_registry`); it may be minutes stale, and
  anything hand-edited there is overwritten by the next snapshot. The corollary
  is that **whatever writes member files has to refresh the snapshot itself**, or
  its work is invisible to every reader: a training merge does it as its last
  step, and `benchmark_arena` and `poker-elo` force one after every pass,
  because both can run for hours or days without any other writer coming along
  to do it for them.
- **Ghosts**: `prune_ghost_members` drops the member files of models whose
  checkpoint exists nowhere any more, compared against the on-disk label set and
  not against `ref`. An *empty* label set (an unreadable volume) drops nothing,
  so a transient NFS problem cannot wipe the ledger.
  - **The label set is a snapshot, and a snapshot goes stale.**
    `apply_pending_population_sessions` lists the disk, then merges pending
    sessions, which on a busy fleet can run for tens of minutes while other
    machines keep publishing new models and registering them. Each newcomer
    appears in `list_member_labels` but not in the snapshot, and would be swept as
    a ghost: a live model, freshly rated, silently reset to rating 1500 with zero
    games. The signature in a `poker-elo` log is bursts of "fantasmi rimossi"
    landing on the longest passes and nothing on the short ones.
  - **How to tell a false positive from a real ghost**: nothing in this project
    deletes a checkpoint except a prune. With pruning off (`poker-elo` without
    `--prune`) and the population under `--global-trigger-size`, **any ghost at
    all is a false positive.**
  - **The fix is to ask about one label at the moment it matters.** The sweep
    re-lists the disk immediately before running (instead of reusing the
    pre-merge snapshot), and `checkpoint_on_disk(root, label)` re-checks each
    candidate **after its lock is taken and immediately before removal**, which
    is the only instant the answer is authoritative; the snapshot is then just a
    shortlist. It looks in `models/<label>.pt` and in `benchmark/` recursively,
    because a check that looked only in the store would delete every anchor's
    rating, which is the fixed point the whole scale rests on. Three tests cover
    it, including that a genuinely missing checkpoint is still dropped: the
    re-check must narrow the sweep, not switch it off.
- **Why pruning exists**: nothing else ever removes a model, so without it the
  store grows forever (models are added every generation, ~3 MB each). Real
  physical deletion, gated behind an Elo signal reliable enough to trust (the
  percentile-of-games protection) and a real disk-population trigger, is what
  bounds it.

## Pruning by diversity (`rl/diversity.py`, `studies/agents/diversity_study.py`)

Since 2026-11-17, the user's choice: **the top 100 by rating is always safe, and below it the
pruning keeps the models that play most differently** (`_eliminate`). It used to remove the lowest
rated, which left the store full of near-copies.

- **A model's signature** is its policy on a fixed set of decisions, the *probes*: 10,000 decisions
  of real hands of the store's models at the training mixture with their statistics on (40%
  preflop, 20% each later street; `diversity/probes-v2.pkl`, 16 MB, in the repo, `[pruning]
  diversity_probes`), the square root of each bin's probability per probe. Two models are
  `d = mean_probe(1 - sum sqrt(p_a p_b))` apart (the mean Hellinger distance, in [0, 1]), which on
  the signatures is a dot product. A model of version 5 reads a probe with the table's memory empty.
  Signatures are written once per model under `global/signatures/<probes fingerprint>/` (a new
  probe file is a new directory: v1, 2,000 probes, was replaced the same day and never used by the
  fleet). **Every supervisor signs the store at each generation, beside its workers**
  (`loop.start_signature_backfill`: `python -m pokerlab.rl.diversity`, one thread, `nice` 10, log
  `signatures-gen<N>.log`, the models in a random order so machines mostly sign different ones and
  a signature another machine wrote meanwhile is skipped; one still running from an earlier
  generation is left to finish, the loop's end stops it; ~0.9 GB while it runs). The prune signs
  only what was published since, at most `SIGNATURES_PER_PRUNE` (300) and none started after
  `PRUNE_SIGNATURE_SECONDS` (10 min), inside its 30-minute lock; a model without one is neither
  removable nor a neighbour that pass, but still counts in how many go. Before 2026-11-30 only the
  prune signed, 300 a pass: the first prune of a 5,000-model store would have removed 1% of ~300.
  **A version-5 signature costs ~35 s on its own** (the belief at 10,000 probes) and ~1.5 s once the
  beliefs are known: they come from the frozen belief network and encoder alone, never from the
  policy, so `model_signature(beliefs_cache=)` computes them once per belief network
  (`beliefs_key`, a digest of its weights and the encoder's) and every model on it reuses them
  (measured: 20 models of the real store, versions 3 and 5 mixed, in 80 s with the first beliefs included). Without the probe file
  nothing is pruned.
- **Who goes** (`redundant_models`): `eliminate_fraction` of the eligible (outside the protected
  top, games at or above the percentile), chosen among those with a signature, one at a time the eligible model nearest
  to any other still standing, protected or not, the lower-rated when the nearest two are both
  eligible. No distance matrix is held (each model's nearest neighbour is found in blocks and again
  only when its neighbour goes), and above `MAX_NUMBERS` (50M) every model is read on one fixed
  random subset of the probes (`probe_subset`, ~450 probes at 10,000 models), so a worker holds at
  most ~200 MB of signatures.
- **The study (2026-11-17, 537 models of which 26 anchors, 10,000 probes, `checkpoints/studies/
  diversity/report-v2.txt`)**: two models are a median 0.23 apart (preflop 0.14, later streets
  0.27-0.31), but a model's nearest is a median 0.03 away, and the closest pairs (0.003-0.006) are
  the **snapshots of one run** (`-i0700`, `-i0800`, ...), which the snapshot feature publishes by
  the dozen; a child is 0.18 from its parent (a run moves a policy a lot). Two halves of the probes
  rank the pairs alike (0.997; 0.988 with 2,000). The distance agrees with the nine statistics of
  `style` (0.66) and hardly with the rating gap (0.12). On the real store the first prune (trigger
  500, 10%) removes 41 models ranked 122-509, nearly all snapshots, where the rule by rating removed
  ranks 471-511; at 10-50% removed, the models left are further from each other (nearest neighbour
  median 0.032-0.054 against 0.031-0.033 by rating), the removed ~10 points better rated on average.
- **The anchors are far more varied than the store** (median 0.39 apart against 0.23), and their
  distance follows their rating gap (0.50): three blocks. The top eight (2089-1992, November
  models) are 0.05-0.24 from each other and 0.03-0.07 from a store model (they play like the
  store); the middle eleven (1970-1870, models of 2026-10-08) are 0.16-0.58 from each other and
  0.26-0.46 from anything in the store (styles the store no longer has); the bottom seven
  (1707-1280, generation 1 of 2026-10-07) are a tight group (0.12-0.24) 0.40-0.47 from the store.
  No two anchors are near-copies (closest pair 0.05). So the benchmark measures a model against
  styles the training pool has lost, which is what anchors are for; it also means a model's anchor
  rating rests half on opponents unlike any it trains against.

## Ranking resolution at the top

The global Elo orders the population correctly over large gaps and cannot
resolve fine differences near the top, which is the part everything the loop does
reads: `pick_parents` draws uniformly from the top 100.

- **It is a power limit, not an Elo bug.** At a gap of a few bb/100 a session of
  `--session-hands` = 1,000 picks the stronger of two adjacent strong
  models only a little more than half the time, and ninety per cent would need
  tens of thousands of hands a session. No K schedule fixes that: the evidence
  per session simply is not there (see "How long must a session be?").
- **What matters for `pick_parents`** is whether the top-100 *band* is assembled
  correctly, not whether #20 outranks #100 within it: a draw that treats the
  whole band identically is indifferent to fine ordering inside it. The coarse
  ordering must be sound.
- **How to check the ordering with duplicate decks**: 3 copies of one model
  against 3 of another, then the same shuffles replayed with the teams swapped,
  so card luck cancels. `Table` consumes its `random.Random` only to shuffle,
  once per hand, so a fixed seed deals the identical sequence no matter how the
  betting goes; `(a - b) / 2` over the two arrangements is the skill effect
  alone. Always run a null control (a model against itself) — it must read ~0 —
  so the estimator is known to invent nothing. `studies/agents/duel_power.py` does this.
- **Tried and rejected**: weighting the Elo update by chip margin (two variants,
  both turned out to be a lower effective K in disguise — see the TODO entry on
  the bb difference), and lowering `DEFAULT_K_SCHEDULE` is what improved ordering
  in simulation. The K schedule is derived from the session's statistical power,
  not tuned, so do not edit its numbers by hand.

## How long must a session be? (`studies/agents/duel_power.py`)

Everything the ranking does assumes that the model finishing a session ahead is
the better one. That is not a fact, it is a probability, and it depends entirely
on the session length. `poker-train`, the population pass and every rated
result rest on it, so it is worth measuring rather than assuming. Run by hand,
nothing imports it:

    OMP_NUM_THREADS=1 PYTHONPATH=src:studies/agents python studies/agents/duel_power.py --model-a '#1' --model-b '#100'

- **A long stream *is* many sessions.** Stacks are reset after every hand in
  every evaluation path here, so hands are i.i.d. and a stream of 10,000 hands
  is 1,000 sessions of 10 or 10 of 1,000 depending only on where it is chopped.
  Every session length in the grid is read off the same played hands. This is
  what makes the whole question answerable in minutes instead of days.
- **Duplicate decks give the ground truth.** "How often does the stronger model
  win" presupposes knowing which one is stronger, and measuring *that* the
  ordinary way is exactly as noisy as the thing being studied. Each stream is
  played twice from the same seed with the two models' seats swapped. Verified
  directly on 30 hands with two different models: the dealt card sequences are
  identical in both arrangements despite completely different betting, because
  `Table` touches its `random.Random` only to shuffle, once per hand. Mirroring
  does not move the estimate (the pooled mean is exactly the mean of the paired
  differences), it sharpens it, by roughly an order of magnitude.
- **The normal approximation extrapolates.** With a per-hand edge `mu` and noise
  `sigma`, a session of `H` hands is won with probability `Phi(mu*sqrt(H)/sigma)`,
  and both are measured from the *total* hands played. So the report shows a
  measured frequency wherever there are enough blocks and a prediction
  everywhere, including at lengths nobody played. The two columns side by side
  are also the check on the approximation: they must disagree at ten hands (the
  per-hand delta is heavy-tailed) and agree from a few hundred on.
- **The null control works**: the same model against itself returns an edge of
  exactly +0.00 bb/100 and every session an exact 50/50.

What to read from a run: the real edge per seat (with its interval), the
per-hand noise `sigma`, how often a `--session-hands` = 1,000 session picks
the stronger model, and the hands needed for 95% and 99%. The frequency at 1,000
hands is the one that matters: whatever fraction of sessions picks the wrong
model moves the ratings the wrong way. For two adjacent models the edge is small
and the hands needed scale with its *square*: halving the edge quadruples the
hands. It also says the right direction for any fixed hand budget is fewer,
longer sessions -- the same conclusion reached on
`table_mix.DEFAULT_SESSION_HANDS`. **Re-run it on the current population**
before trusting any figure from an earlier one: the edges depend on the models.

- **The distribution, not just the frequency.** `format_distributions` draws
  what 100 sessions of each length actually looked like. The median barely
  moves with the length because it is the real difference between the two
  networks -- only the scatter around it shrinks, as `1/sqrt(hands)`. Sessions are drawn
  round-robin across streams, not as consecutive blocks of one, since part of
  what makes two sessions differ is which seats each model drew.
- **`--mode field` measures what a population pass actually measures**: one
  seat each and the rest filled from the frozen anchors, instead of half the
  table each. Its per-hand noise is expected to be higher than the 3v3 duel's (a
  3v3 duel averages over three seats), so it needs correspondingly more hands for
  the same confidence; measure it before resting anything on that.
- **The statistics half is pure Python and the play half imports torch lazily**,
  the same argument as `features.py` and `pool_registry.py`: the arithmetic that
  decides what the experiment *concludes* belongs in the ordinary test suite
  with no extra dependency. `tests/unit/test_study_duel_power.py` (21 tests, no
  torch) covers the blocking, the histogram binning, the round-robin sampling,
  the Wilson interval, and the round trip between `win_probability` and
  `hands_for_probability`.
- `--save` writes the per-hand chip deltas and `--load` re-analyses them without
  replaying: the hands are the expensive part by orders of magnitude, so trying
  a different grid of session lengths should cost nothing.

## Studies of agents (`studies/agents/`)

The tools that only measure or study models live in `studies/agents/`, not in `src/`:
`duel_power.py` (how many hands a session needs, see the next sections), `elo_bb_grid.py`
(bb/100 per Elo gap, see the TODO on the bb difference), `agent_study.py` (how one model
plays), `hud_study.py` (whether the opponents' HUD changes what it does) and
`archetype_study.py` (against opponents pushed into archetypes: does it read them, does it pay). They are scripts, run with `PYTHONPATH=src:studies/agents python studies/agents/<x>.py`;
**`src/` never imports from `studies/`**, and they import each other as bare modules
(`from duel_power import resolve_model`). Their tests are `tests/unit/test_study_*.py` (area
`study`), which import them the same way: `tests/conftest.py` puts `studies/agents` on
`sys.path`. A change under `src/pokerlab/rl/` or the engine also runs the `study` area
(`tests/affected.py`).

- **`agent_study.py`: how one model plays, against itself.** `--model` takes a label, a path
  or `#N`; the model takes every seat on the training mixture (or `--players`/`--stack-bb`),
  through `TableBank.play_session`, so it reads opponent statistics as in a rated session.
  `--jobs` processes, `--save`/`--load` a JSON-lines file of the hands, so the report can be
  re-read without replaying. Everything is read back from `HandHistory` (pure Python, tested
  on hand-built and bot-played hands): the nine `engine/stats.py` statistics; preflop by band
  of starting hand (169 hands ranked by the Chen formula, cut by share of the 1,326 combos:
  5/15/35/60%) when nobody has raised, facing a raise and facing a 3-bet, and by position;
  13x13 grids of first-in raise rate and VPIP; postflop by what the hand's own cards add to
  the board (`made_class`: nothing, draw, pair, top pair or better, two pair, trips/set,
  straight or better) checked to and facing a bet; river bets by class and against the cards
  still in (self-play, so they are known); strong hands checked or flat-called (a call
  against an all-in, with no raise left to make, is not counted as a slowplay) and strong
  hands folded; bb won per band and position; example hands with the seat in question
  starred. An all-in for no more than the bet is a call, as in `engine/stats.py`.
  **Every seat-hand is also counted in its group of table sizes (2-3/4-6/7-9, `style_log`)
  and of effective stack (<10/10-30/30+ bb, `value_diagnostics`; its own stack or the
  deepest other, the smaller)**, in the same pass (`Study.groups`): the report puts the
  groups side by side in two tables of the main numbers, and `--by giocatori|stack` adds the
  whole report once per group. Per stack the bb won do not sum to zero (short against deep).
- **`hud_study.py`: does a model play differently against different HUDs?** A
  counterfactual: the model's own self-play states (`--decisions`), each shown to it again
  identical but for `Observation.seat_stats`, every opponent given one profile, and the
  softmax over the 11 bins compared exactly (no sampling). Profiles: none (`sconosciuto`),
  the population's median style (the reference, from `style` of every member with at least
  5,000 seat-hands), the real styles of the tightest and loosest member, and five human
  archetypes (nit, TAG, LAG, maniaco, calling station) whose rates outside the population's
  measured range are marked: the models never met them, so the answer is an
  extrapolation. A profile is the exact vector a `StatsTracker` gives a player seen for
  `WINDOW` hands, with the population's opportunities per hand and the exact rate in each
  rate slot. Reports the total variation and the share of decisions whose most likely
  action changes, by street; behaviours a HUD should move (steal, bluff, fold to a bet,
  value raise); the mass of fold/call/raise sizes per situation. First reading (#1, 20,000
  decisions): known against unknown moves it most (TV ~14%: unknown opponents make it
  tighter and more passive); between profiles only 2-5%, along one axis -- the more
  aggressive the opponents' numbers, the more it raises and the less it folds -- so it
  folds more to a nit's raise (right) but also steals less from a nit (not exploitative).
  Run on seven models (#1 to #130): the known/unknown shift is 12-20% in all of them, in a
  direction that differs by model, and the profile-to-profile changes are small and
  inconsistent between models -- nobody bets more for value against a calling station.
- **`search_study.py`: does the search beat the policy?** (`rl/search.py`.) The same model in the
  hero's seat twice on the same hands -- stacks, cards (`Table` only shuffles with its rng) and the
  network's sampling seed identical -- once with the search on the chosen streets, once without; the
  paired difference, hand by hand, is the search's alone, over every hand and over the ones where it
  spoke. `--opponent-model` (who really sits there) and `--sim-model` (who the search believes) tell
  how much survives being wrong. `--exhaustive`, `--ranges`, `--world-threshold`, `--min-ess`,
  `--streets`, `--save`, `--combine` (report several saved runs together, e.g. blocks of 3,000
  hands that each fit the 10-minute limit of a tool call). **`--null`** is the control. **`--players mix`** draws a table size every hand
  with the training's weights (`table_weights` of `config.toml` and of the machine's own file, or
  `--table-weights`) and the hero's seat at random, from a stream of its own, so a fixed size deals
  what it always dealt; the report then splits by 2-3 / 4-6 / 7-9 players. The seed,
  stacks and hero seat of a hand are `deal_of`, shared with `search_distill.py`: the same `--seed` is
  the same hands. Slow by nature: `--jobs` forked copies.
- **`search_distill.py`: can what the search finds be taught to the policy?** Three resumable phases,
  each its own process (the generation and the evaluation fork, a CUDA context does not survive
  it): *generate* plays hands with the model and, at the hero's decisions on `--streets` (flop, turn
  and river by default), asks the search what each candidate is worth and keeps the state and the
  values (the **policy's** move is played, so the states are the ones the policy meets), one file per
  block of hands; `--minutes` stops starting blocks after that long and a rerun resumes. *train*
  fine-tunes a copy of the policy (trunk and head only) on the cross-entropy to the softmax of the
  values over the candidates plus a KL to the original policy, and reports the held-out loss and the
  agreement with the search by street. *evaluate* sits the original and the distilled model in the
  hero's seat on the same hands and reports the paired difference over every hand and over the hands
  that saw the flop, the turn and the river. The model is resolved once and pinned in
  `<out>/meta.json` (the ranking moves while the fleet trains). **What made it work** (first run: 10,000 hands, 9,254 labels, 1,000 worlds, the old `soft` target):
  the distilled model *lost* 16.9 +- 8.9 bb/100, though the search itself wins ~75 at the same
  tables. Two faults of the training, both measured: (1) the KL held the policy only on the labelled
  states, so the network moved freely elsewhere -- the preflop, which no label covers, by a KL of
  0.40 (fold 60% -> 44%); (2) the `soft` target (softmax of the values) ignores the policy, so
  candidates the search finds equal within its noise get equal mass: it put 66% of the mass on
  candidates the policy plays under 5% (all-in on the river doubled). Fixes: `--anchor-hands` (KL
  also on the decisions of self-play hands, every street) and `--target improve` (the policy times
  `exp(value / tau)`: equal values leave it as it was). On the *same* labels: soft + anchor -1.6 +-
  6.2, best + anchor +5.9 +- 6.1, **improve + anchor +9.2 +- 3.4** (tau 1; tau 0.5 +10.2 +- 4.3,
  tau 2 +3.1 +- 2.8), positive at every table size. The held-out agreement with the search's best
  barely moves (28% -> 30-33%): what transfers is a small step where the values differ, not the
  search's choices. The real run is `--hands 10000 --minutes 180 --jobs 45 --train-device cuda` on the machine with the
  cores (`--players mix` for the training's table sizes; the evaluation then reports by size group). **Cost**: on ranges, a flop decision is ~40 s of one core (the range of each opponent is
  ~1,100 replays, then `worlds` x `candidates` rollouts of three streets), 1-2 labelled decisions a
  hand heads-up; the river alone is much cheaper. Pure parts tested in
  `tests/unit/test_study_search_distill.py`.
- **Against the anchors the first distilled models are *weaker*** (500 sessions each, the same
  sessions, from the original's rating 2035): original 2046 / +52.8 bb/100, improve-anchor 2016 /
  +42.7, improve tau 0.5 2009 / +39.4, best 1935 / +24.9. The search believed every opponent was the
  original, so the distillation learnt to beat that model (+10 head to head) and lost against the
  field. Published anyway (`zebele-distill-*-agent-20261017-193628`), by the user's choice: a model
  more never hurts. Hence **`--opponents pool`**: the other seats are models of the store (the
  `--pool-top-n` 50 best-rated, anchors left out, pinned in `meta.json`), `--block-models` 8 per
  block of hands; the search believes each seat is the model sitting there
  (`Searcher.choose(seat_models=)`); the anchor states and the evaluation (blocks of `--eval-block`
  hands) face the same field. **Nobody has statistics, in every phase** (the user's choice: every
  opponent unknown; no tracker, no warm-up), so the labels are the states of a session's first hand,
  while a rated session is mostly played with statistics.
- **`rate_and_publish.py`**: the pass against the anchors a published model gets (500 sessions),
  for any checkpoints, all from one starting rating (`--reference` or `--start-rating`) on the same
  sessions, so they are paired; `--publish --prefix` puts each in the store at the rating it earned.
  The loop of search rounds is: generate (pool) -> train -> evaluate -> rate and publish, with the
  new model as the next hero. **Only by hand on zebele**: nothing of the fleet runs it; if it ever
  goes into the loop it is a per-machine switch (`config.zebele.toml`), off in the shared file.
- **`search_iterate.py`: rounds of search and distillation, each from the model the round before
  made** (generate -> train -> evaluate against the parent -> rate against the anchors and publish).
  A chain is who sits opposite: `self`, `pool` (top 50), `mix` (25 top + 25 random of the store,
  `--pool-random`), each with an optional `@tau` (`self@3`). A table is one block of work
  (`--table-hands` 200, one size, a live `StatsTracker` from nothing, as in training), smallest tables
  first (they have the most decisions and take longest); 27,000 hands a round is ~15-21k labels in
  ~45-65 minutes on 45 cores. **What the night of 2026-10-17 found** (all from `zebele-gen0033`, every
  number in `checkpoints/studies/search_iterate/NOTES.md`):
  - every round beats its parent by ~5-9 bb/100, in every chain, and *every* chain falls against the
    anchors: `self` tau 1 from +52.8 to +45.6, 37.6, 30.7, 28.1, 24.1 bb/100 in five rounds; `pool`
    and `mix` the same after two; `self@3` slower (48.4, 46.9, 41.9, 40.5, 37.3);
  - with tau 1 the gains do not add up (round 4 against the original: +5.6); with tau 3 they do
    (+2.9, 4.6, 9.8, 16.6, 20.5 over five rounds) -- but only against the original: the same model is
    -3.7 against it with the top 50 at the table and -20.1 with the anchors (river, small tables);
  - the decision-time search against the anchors gains +42.8 (turn/river) and +38.5 (flop) knowing
    who sits where, -1.9 believing they are the hero's model, -6.1 believing random top-50 models,
    -14.1 believing the store model of the nearest HUD style (`search_study --field anchors
    --believe exact|sim|top|style`). **The search's gain is a best response to a known opponent**:
    distilled, it teaches the policy to beat the opponents it believed, at a cost against others.
  - noise of the anchor pass: the original with seeds 0/1/2 rates 2045.8/2034.8/2028.7 (+52.8/50.6/49.8).
- **The second night (2026-10-18/19): pool rounds with small steps** (`checkpoints/studies/search_iterate2`
  and `search_iterate3`, `NOTES.md` in the first). What was added: `--keep-best` (a round starts from the
  chain's best so far by bb/100 against the anchors, the start counting as `--start-bb100`); a wide pool
  (`--pool-top-n 100 --pool-random 100`); the labels of every round made by the same model pooled
  (`search_distill --extra-data`); each gap's standard error kept in the labels (`Choice.errors`) and
  `--min-z` to learn only the gaps the search is sure of (chain `pool@3/2`); styled opponents
  (`--style-share`, chain `styled`: half the opponents play a random `rl/styles.py` style, the weak
  and odd players the pruned store lacks -- the anchors span 1296-2035, the store 1838-2040); a
  population belief (`--believe random --relative-threshold`, chain `blind`: each seat believed to be
  a random pool model, so the labels are worth what an action is against the population); pool
  models deleted by the fleet's pruning are left out. **Nothing beat the original against the
  anchors**: with tau 3-10 and a wide field the distilled models are *equal* to it (three seeds:
  original 2036.4 / +51.1, pool@3 r1 2039.6 / +51.3, styled@3 r1 2040.2 / +51.1, pool@5 r1 2043.3 /
  +49.9; on 1,500-session passes original 2039.0 / +46.2, every later round 44.5-45.8), and against
  their own field they gain ~0 on average (-7 to +6); with tau 1 or the unsure gaps dropped (`pool@1/3`)
  they lose. More labels for one step (48-60k) did not help. Reading: the search's values are a best
  response to the believed opponents, and a policy that cannot tell its opponents apart learns at best
  their average, which is worth nothing measurable.
- **`archetype_study.py`: real archetypes, a real HUD, and what reading it earns.** The
  opponents are the model (or `--opponent-model`) with a fixed push on its logits
  (`ARCHETYPE_BIASES` x `--strength`, by situation: preflop / checked to / facing a bet):
  a nit, a maniaco, a calling station. The push is added to the network's own logits, so
  cards still count and only the style bends. One hero seat per table, the rest the
  archetype, with a `StatsTracker`, so the hero reads what they actually did. Per
  archetype: their measured style against the population's range; the `hud_study`
  counterfactual on the hero's states with the real HUD, the population's median HUD and
  none (`evaluate_variants`), with the direction an exploiter would move each behaviour
  (`EXPECTED`); and the HUD's value in chips -- the same hands played twice from the same
  seeds (table, stacks, size, seat and torch all seeded), once reading the real HUD and once
  the population's median for everyone, the paired difference in bb/100 with a 95%
  interval. First reading (#1, strength 2, 60,000 hands per arm): the real HUD moves its
  actions far more than made-up profiles (8-14% against the median HUD), but mostly one
  way -- more aggressive and fewer folds against all three, right against the maniac (folds
  to a bet with nothing 42% instead of 62%), wrong against the nit and the station (calls
  their bets lighter, bluffs the station more) -- and it earns nothing measurable: -3.7 +-
  5.9 (nit), -1.7 +- 11.2 (maniaco), +2.4 +- 9.9 (station) bb/100.

## Search at the moment of a decision (`rl/search.py`) -- a layer around a model, nothing is trained

The network answers from one forward pass. `Searcher` spends computation on one decision instead:
it samples *worlds* (the hands the opponents might hold, the cards still to come), plays each
candidate action in each world to the end of the hand with the models in every seat, and picks the
action that earned the most. `SearchPlayer` wraps a `RLAgentPlayer` with it. Torch-free (callables
and players only), tests in `tests/unit/test_rl_search.py`.

- **The engine is the simulator, and the decision is rebuilt from the `Observation` alone**
  (`_reconstruct`): a fresh `Table` with the stacks the hand started with (a seat that has not acted
  has put nothing in), the seats relabelled so the button is seat 0 (which is where a new `Table`
  puts it), the actions already taken *replayed* as a script in the engine's own order, and the deck
  dealt as the world says (`engine/arranged_deal.py`: `ArrangingRandom`, `deal_positions`, moved out
  of `gui/spot.py` so `rl/` does not import the GUI). Pinned by a fuzz at every table size: the
  replay reaches the hero's turn in a state identical to the real one (pot, stacks, bets, legal
  actions, history). The hero's candidate is played at the first decision after the script; from
  there every seat, the hero's included, plays its model -- so a candidate's value assumes the hero
  *plays its policy afterwards*, never a second search.
- **The opponents in the simulation are a belief** (`make_player`): the hero's own model unless
  told otherwise, exactly right only when that is who sits there. The search is a best response to
  that model, not an equilibrium, and it can be exploited by a wrong one. **Measured: the gain is
  there against the model it believes and mostly gone against another** (see below).
- **Belief by weighing.** A world is as likely as the probability that the opponents' models would
  have taken the actions they took, with those cards (`_ReplayPlayer`, `action_probabilities`, the
  bin nearest the action taken; a floor of 1e-9 so a log exists). `belief="uniform"` weighs nothing.
  `min_ess` (effective worlds) below which the decision goes back to the policy. Only the
  opponents **still in the hand** are imagined or weighed (a folded seat gets leftover cards):
  one opponent left is 990 hands at the river, however many sat down.
- **A world can be dropped** (`world_threshold`, 0 = never): once the product of the probabilities
  the opponents' models gave their actions *so far* falls under it, that replay stops and none of its
  rollouts is played. A dropped world is not a world with a small weight; with `ranges` the dropped
  *hands* are replaced.
- **Ranges (`ranges=True`)**: an opponent's actions depend on its own cards and the public state,
  never on another opponent's cards, so the likelihood of a world is a product of one per
  opponent. Each live opponent's range is found alone over every hand it could hold (~1,000, one
  replay each); `worlds` worlds are then *drawn* from the ranges, redrawing when two opponents would
  hold one card (exact: it is the card removal of the true posterior; about 9% of draws), and every
  world counts the same, because the weighing was the drawing. **Do not weigh again**: that would
  count the likelihood twice. The cost grows with the *sum* of the ranges, not their product (a
  table of nine has 5e22 river worlds; `exhaustive=True` enumerates only when the count is under
  `max_exhaustive`, heads-up river).
- **Variance**: every candidate is played in the *same* worlds, so the comparison between actions
  is paired and the luck of the cards cancels. The candidates are the policy's `candidates` likeliest
  bins; the policy's likeliest wins a tie.
- **Measured (`studies/agents/search_study.py`, #1 against itself, heads-up, 20-100 bb stacks, paired
  hands, bb/100 over every hand)**: river with 100 sampled worlds weighed +18 +- 8 (uniform: -2 +- 13);
  turn +29 +- 12; flop +62 +- 27 (1,500 hands only); river with every world and a 1% threshold
  **+63 +- 11** (+355 on the 18% of hands where it spoke); river on ranges with 1,000 worlds +48 +- 18 (1,500
  hands). **Against a different opponent (#50, the search believing #1) the gain is not established**:
  +1 +- 3 (the weighing finds nothing credible and declines 87% of decisions), +9 +- 8 with a lower
  `min_ess`, +15 +- 12 with uniform worlds. A decision costs ~10-25 s of one core at the river
  heads-up; the flop and the preflop are worse and are untested (preflop never run). Multiway not
  yet measured: the ranges mode exists for it.
- **Spending less** (`SearchConfig`, all off by default so earlier measurements reproduce; the
  studies' `--optimized` turns on what was validated). Profile first (6 seats, ranges, 300 worlds,
  23 s a decision): rollouts 73% and ranges 27% of the time; the model's batch-1 forward 52% of it
  (the card encoder 15%, `Categorical` 8%), the showdown evaluator 8%, the features 9%, replaying the
  hand's start a few per cent.
  - `stop_z`/`min_worlds`/`check_every`: every `check_every` worlds, a candidate more than `stop_z`
    standard errors (of its paired difference from the best) behind is dropped; one left ends the
    search. Exhaustive worlds are shuffled first so a prefix is a random sample.
  - `dedup`: a world drawn twice is played once and counted twice; one opponent at the river, the
    worlds are its range's hands, each weighed by its likelihood.
  - `min_pot_bb`: no search in a smaller pot (`skipped_small_pot`).
  - Ranges are **carried from one decision of a hand to the next** (always, with `ranges`): the old
    actions' probabilities do not change, so only the new ones are weighed, and only for the hands
    still standing (a weight only goes down; a hand holding a new board card is out). Pinned equal to
    the range worked out afresh.
  - `branch`/`branch_min`: the first answer to the candidate is not drawn, every answer of at least
    `branch_min` is played and averaged with its probability (`branched_rollout`, `_probe`).
  - `rl/policy.py::make_search_policy_fn`: the model's own probabilities (pinned equal), with the card
    encoder's output remembered by (hole, board) and no `Categorical`; `batch_distribution` answers many
    decisions in one forward. Real seats keep `make_policy_fn`, so paired comparisons are untouched.
  - `threads`/`SimModel`/`BatchGate`: rollouts and range replays in threads, every question of a
    simulated seat through the gate, which evaluates them together when every running thread is
    waiting. The engine stays serial (the GIL); the forward passes are what gets shared. One thread is
    deterministic; with threads the draws depend on the scheduling.
  - `leaf`/`leaf_value` (`make_leaf_value`, `load_leaf_value` in the study): a rollout stops at the
    hero's next decision and the model's critic (with the equity network named in its metadata, value
    times `stack_max_bb`) says what it is worth. **Measured harmful: off.**
  - **Not done: resuming a hand from a saved state** (no replay of the hand's start per rollout): the
    profile puts the replay at a few per cent and it needs `Table.play_hand` to resume mid-hand.
  - **Measured** on 32 decisions at 6 seats (flop/turn/river, ranges, 300 worlds), each choice judged by
    a 2,000-world reference (what it loses by the reference's own values): plain 31.8 s, 27/32 as the
    reference, 0.14 bb a decision; optimized (`stop_z` 3, dedup, the fast policy) 14.6 s, 27/32,
    0.06 bb; **optimized + 16 threads 8.6 s, 26/32, 0.05 bb**; + branch 10.1 s, 28/32, 0.07 bb (no
    measurable gain); + leaf 7.7 s, **20/32, 1.08 bb** (the critic is not precise enough to stand in
    for the rest of the hand). So `--optimized` is `--stop-z 3 --dedup --fast-sim --threads 16`.
- **Measured at the training's table mix** (`--players mix`, #1 against itself, `--optimized` minus
  threads, ranges, 300 worlds, `min_ess` 3): turn and river +78 +- 14 bb/100 over every hand (8,000
  hands; positive at 2-3, 4-6 and 7-9 players), flop +73 +- 23 (4,000 hands). A searched decision
  changes the policy's move 61-69% of the time. ~7 minutes for 8,000 hands on 45 cores.
- **`relative_threshold`** (`--relative-threshold`, ranges only): the threshold drops a hand that
  much less likely than its range's likeliest, instead of under an absolute probability. An
  absolute 1% drops every hand that mixes once a line is long (seven actions at 50% are 0.8%);
  measured on turn and river it made no difference to the gain (+76 relative, +78 absolute).
- `_map` counts every worker at the `BatchGate` before starting any (`enter(count)`): a worker
  that asked before the others had entered was answered alone, and the batching test was flaky.
- **Where it could go in training** (not built): the search's values as lower-variance advantages for
  PPO, or distilled into the policy. In training the opponents are the pool's own models, which are
  known, so the belief can be exact -- the favourable case. Risks: the policy learns to exploit the pool
  and not to play, and a deterministic target collapses its entropy. `studies/agents/search_distill.py`
  is the cheap offline test (below); nothing goes into PPO before it says the network can absorb it.

## Critic as a classifier, and Q-values (`studies/critic_loss/`) -- studies (the classifier is in `src/` as `critic_bins`, on since 2026-11-16)

Offline tests of "Stop Regressing" (HL-Gauss: the value as a distribution over bins, trained with
cross-entropy). `critic_loss.py generate` plays the model's own training tables (its pool, the
mixture, lambda = 1 so the target is the Monte Carlo return) and keeps every decision with what the
critic and the policy read; `critic_loss.py train` trains critics of one shape from scratch, one per
loss, and reports the held-out explained variance by street, stack and table size (`--hidden` ...
for another shape, `--train-fraction` for a learning curve); `q_values.py` trains Q-networks on the
policy's inputs and plays agents built on them against the policy on paired hands. Readings on #1 of
2026-11-05 (rating ~2110), all with 2 seeds, seed noise ~0.004:
- **Critic**: `hl-symlog` (101 bins uniform in sign(v) log(1 + |v| in bb)) beats `mse-stake` (the
  production loss then, the squared error weighed by the stake; that arm left the study with the
  weighting) in every group, +0.008 overall (0.270 -> 0.278) and +0.05 on `<10` bb (0.38 ->
  0.43) with no stake weighting at all; uniform bins do the same. A network 6x larger (1024x5 + 256x3)
  changes nothing (within 0.01). The data does: every doubling of the hands adds ~+0.012 (25/50/100%
  of 812k decisions: 0.246/0.258/0.270 `mse-stake`, 0.252/0.266/0.278 `hl-symlog`) and the curve has
  not flattened; the production critic (0.298) has simply seen more hands. HL is worth ~1.6x the data.
  Not measured in PPO, where the target moves (the case the paper says it helps most): switched on in
  the fleet on 2026-11-16, read its effect off the ratings of the generations that follow.
- **How many bins** (`train --hl-configs BINS:RATIO ...`, the same data, `hl-symlog`, 2 seeds each,
  `report-bins.txt`): 25, 51, 101 and 201 bins are equal (0.277-0.281 overall, 0.415-0.445 on `<10` bb,
  inside the seed noise); 11 is clearly worse (0.248-0.257, `<10` bb 0.26-0.31); 401 a little worse
  (0.272-0.276), and still so at the 101-bin smoothing (`401:2.98`), so it is the number of outputs and
  not the Gaussian. The Gaussian's width does not matter between 0.75 and 3 bins; 0.375 is a hair
  worse. Hence `critic_bins = 101` with the 0.75 of `CRITIC_SIGMA_RATIO`, the middle of a flat range.
- **Q-values, one step of policy improvement** (2.36M decisions, Q of the action taken on its Monte
  Carlo return, HL bins per action, from scratch or from the policy's trunk): the greedy agent loses
  ~450-560 bb/100 against the model and ~400-450 against the anchors -- its argmax differs from the
  policy's in 96% of decisions and 95% of the time picks an action the policy plays under 5%, where
  the Q has no examples and overestimates (it claims +2.5-3.6 bb a decision). Kept to the policy's
  support (`supported`, `improve` with tau 1-3 bb) it is the policy within +-4 bb/100. A DQN would
  have to fix that by exploring, and in a multiplayer game a deterministic greedy policy is
  exploitable; not pursued.

## Privileged-information distillation (`studies/pi_distill/`) -- a study, nothing in `src/` uses it

Penaloza et al. 2026 (`priviliged_information_distillation.pdf`): a teacher that sees what the
player cannot, distilled into the player. Here the privileged information is the nine equities the
critic reads (`critic_extra`). The study is `poker-train` with the PPO update replaced
(`distill_update`, production PPO step for step at the default settings, pinned by a test) and every
writer of the shared store and ledger refused (`SHARED_WRITERS`, `ARENA_WRITERS`, `--no-global-elo`
forced): a study model stays in its `--scratch-dir`. The teacher is the student plus a zero-started
projection of the equities into the trunk's first layer (all other weights shared), or with
`--pi-separate-teacher` a copy of the student's trunk and head plus that projection, clipped apart
and reaching the student only through the KL. `--pi-actor student` is OPSD (the student plays, the
teacher learns off-policy, reverse KL), `teacher` is pi-Distill (the teacher plays reading the
equities, the student learns off-policy, forward KL); `--pi-placebo` gives the teacher another
decision's equities (same distribution, no information), the control every reading is held against.
`pi_distill.py ratings <json>...` and `summary <dirs>` read the results. Tests in
`tests/unit/test_study_pi_distill.py`.

- **E1 (shared teacher, from scratch, 40 iterations of 10,000 hands, 3 seeds, students rated against
  the anchors at 10/20/30/40 on the same 300 sessions; `checkpoints/studies/pi_distill/e1`)**: at
  iteration 10 every teacher arm is ahead of plain PPO, **the placebo as much as any** (+35 +- 21
  bb/100), so the early gain is the extra loss term on the shared weights, not the information. From
  iteration 20 the real equities hurt: OPSD is 5-12 bb/100 below the placebo at every later reading
  (i40: OPSD -14.6, placebo -3.0, base -7.7), whatever the KL weight (0, 0.1, 1: the harm comes through
  the shared weights), and pi-Distill is the worst (-28.7 +- 12.4). The teacher does learn to read the
  equities (edge +0.06-0.09, KL to the student 0.26-0.53; placebo 0.001 and 0.03): the high-KL regime
  where the paper finds transfer fails, and in poker a strategy that knows the cards is not one a
  player without them can copy (strategy fusion).
- **E2 (separate teacher, otherwise E1; `e2/`)**: the shared weights were the harm. With weak KL
  (0.1) the student ends level with plain PPO (i40 -1.0 +- 3.4) and level with its placebo at every
  reading from i20 (-1.3, -2.8, +0.3); with KL 1.0 it loses again (-10.1 +- 3.4). Its i10 lead (+29.6
  +- 8.5) is matched by two of the three placebo seeds, so it is the pull towards a second, faster-
  moving network, not the equities. The teacher's KL to the student settles at 0.6-0.8 (placebo
  0.07-0.12): nothing it learns from the cards reaches a student that cannot see them.
- **E3 (fine-tune of the #1, rated 2117, with its own recorded settings, 20 iterations of 30,000
  hands, separate teacher; `e3/`)**: nothing moves. On the same 300 sessions the parent reads +33.2
  bb/100 and every arm drifts to ~+30 by i20 (base +30.0, weak KL -1.1 +- 0.8, a teacher held close
  to the student by `--pi-beta-teacher 1` +1.1 +- 0.9, placebo -0.2 +- 0.9). Held close, the KL is
  0.003 and the teacher's edge +0.005: the low-KL regime where the paper finds transfer works, and
  here there is nothing in it to transfer. **Reading of the three: the equities do not distil into
  this policy**; not pursued further.
- **E4 (the critic in hindsight, `--pi-critic-board`; from scratch, 3 seeds, the HL critic with
  its working start; `e4/`)**: the critic's equities on the board the hand will have (`real`, the
  production switch `--critic-runout`) in place of the equities now explained less of the return
  (iteration 40: preflop 0.09-0.22 against 0.25-0.30) and the students end level (i40 -3.7 against
  -3.4 bb/100, -0.3 +- 1.0); the control (`random`, the visible cards completed at random) ends
  worse (-6.6 +- 1.8). The base arm, the HL critic, ends at -3.4 +- 0.8 where the scalar critic's
  base arms of E1/E2 ended at -7.7 and -3.9: no worse. Why the runout did not help: see "The critic
  in hindsight, off" in the RL section (the all-in hands are trained on a mean over runouts).
- **E5 (`e5/`, 3 seeds)**: `base` (production), `now0` (`--allin-runouts 0`), `real0` (that and
  the critic in hindsight). bb/100 at i10/i20/i30/i40: base -44.7/-7.8/-6.5/-4.9, now0
  -96.6/-38.0/-16.2/-5.8, real0 -121.8/-33.7/-15.3/-6.0. The runouts' mean is worth a great deal
  early; the critic in hindsight, though it explains 3-4x more of the real return, recovers none of
  it. **Reading of E4 and E5: in this setup the critic's explained variance is not what limits how
  fast the policy learns.**
- **E6 (`e6/`, 3 seeds)**: `base`, `both` (the critic reads the equities now and on the whole
  board, 18 numbers: its first layer is widened when the critic is made, `widen_critic`, and a
  student is saved with a layer of the usual width, `playable_copy`), `runs100` (`--allin-runouts
  100`). bb/100 at i10/i20/i30/i40: base -60.8/-6.8/-7.5/-1.2, both -55.8/-12.4/-2.7/-8.8, runs100
  -46.1/-6.5/-6.4/-3.3. Nothing better than production. **Where the variance left is** (the #1
  against itself, 3,000 hands of the training mixture, each seat's result squared, the all-in hands
  at their mean over 20 boards): hands ended by a fold before the river are 55.5% of the hands and
  9.7% of it, the all-in hands 16.9% and 42.3%, the hands that reached the river with betting 27.5%
  and 48.0%. The one place an all-in-style simulation could still take luck out is the last: replay
  the river (and the turn) with other cards and the same players, and train the earlier decisions on
  the mean. Not built: it means a replay of the street's betting per card, with the models.
- **A separate teacher copies the student at its first use** (`Distiller.ready`): `poker-train`
  makes the critic, hence the teacher, before it loads the checkpoint it resumes from.

## Oracle distillation (`studies/oracle_distill/`, 2026-12-07/08) -- a study, nothing in `src/` uses it

Can what a model trained with the belief oracle knows be distilled into one without it? On-policy: the
student (version 5, from scratch, no oracle) plays, and a frozen teacher labels every learner decision;
the teacher's beliefs come from the student's own `BeliefReader` with the teacher's oracle
(`--teacher-share`, `--teacher-mode mix|tilt`). Loss: PPO + beta `KL(teacher || student)` (forward, masked
bins), beta falling linearly to 0 at `--beta-iterations`; `--ppo-weight 0` is imitation alone. Every shared
writer is refused, as in `pi_distill`. `oracle_distill.py value` rates a model against the anchors at
several oracle shares on the same sessions; `ratings` is `pi_distill`'s paired report. Tests in
`tests/unit/test_study_oracle_distill.py`.

- **Setup** (`checkpoints/studies/oracle_distill/`, `run.sh`, `run-tilt.sh`): teacher
  `zebele-slaves-9-gen0022-w02-...-i0100` (the #1 of version 5 at iteration 100, oracle `mix` 1.0 -> 0.81
  over those iterations; belief v3, 512/3/256/1 plain). Students 100 iterations of 10,000 hands, lr 3e-4, 5
  epochs, seeds 301/302; rated at i50/i100 from 1500 on the same 200 sessions (seed 0).
- **What the cards are worth to the teacher** (120 sessions, bb/100 over its no-oracle play, +12.7):
  `mix` 0.81 +115, 1.0 +133; `tilt` 0.25 +82, 0.5 +106, 0.75 +114, 1.0 +119.
- **Results, bb/100 against the anchors at i50 / i100** (teacher without oracle +16.7): `base` (PPO)
  -4.3 / +9.6; `plain` (KL to the teacher without oracle) +16.4 / +17.5; `plain-pure` +15.7 / +14.9;
  `oracle` (KL to the teacher at `mix` 1.0) +1.5 / **+22.3**; `oracle-pure` -21.8 / -21.0; `tilt25` +9.6 /
  **+21.8**; `tilt50` +4.5 / **+22.0**. Seeds within 1-2 bb/100 of each other in every oracle arm.
- **Reading.** Without the oracle the student copies the teacher (agreement 95-97%, KL ~0.05) and stops
  at its level. Imitation of the teacher with the cards alone fails: the student cannot follow it (KL ~0.58
  all run), strategy fusion. With PPO, every oracle arm starts slower (the more oracle, the slower) and ends
  ~+4.5 above `plain` and ~+5 above the teacher, **whatever the oracle's amount** (tilt 0.25, tilt 0.5, mix
  1.0 all +22). What they share is a teacher the student cannot match, which keeps its entropy high (0.40-0.49
  at i100 against 0.19 for `base` and 0.16 for `plain`) until beta reaches 0. **Not controlled**: no placebo
  arm (the teacher at share 1 fed another decision's true hand), so the gain may be the entropy and not
  the cards -- in `pi_distill` E1 the placebo matched the real equities. Two seeds, 100 iterations, `base`
  still rising fast at i100.
- **The placebo** (`--teacher-placebo`): the teacher is fed the oracle at its share, but each opponent's
  "true" hand is a random one of the cards the learner cannot see, kept for the hand (redrawn only if the
  board takes one of its cards; seeded by the deal, so every forked copy differs). The same kind of vectors,
  an equally unmatchable teacher, no information.
- **The long run** (`long/`, `run-long.sh`, started 2026-12-08): 400 iterations of 20,000 hands, beta 1
  falling to 0 at iteration 200 and then PPO alone, arms `base`, `plain`, `oracle` (mix 1.0), `tilt25`,
  `placebo`, 2 seeds; rated at i100/200/300/400 on the same 200 sessions as above.

## Belief network (`studies/belief/`) -- the study behind feature version 5 (branch `v4`)

The plan (the user's): the policy reads, for every opponent, a vector describing the range of cards
it believes that opponent holds, from public information only; and, as a later arm, *oracle
guiding* (Suphx): in training part of the vectors are the true ones, a share that falls to 0. So the
vector must exist for the true hand too: it is built **from the range**, as the range's mean and
spread in the space of the equity encoder `phi` (`belief_model.range_embedding`); on the true hand
alone it is exactly `phi` of that hand (pinned by a test), and an oracle mix is `(1 - a) * range +
a * true hand`. Decided with the user: the belief network is trained apart and frozen (like the
equity network), the policy gets the vector plus the equity, the work goes on branch `v4`.

- **Data** (`belief_generate.py`, `belief_data.py`): 800,000 hands (4,000 sessions of 200, ~6
  minutes on 44 cores) of store models at training-like tables (70% of the seats from the top 100,
  the rest from the whole store, 30% styled, HUD on); ~12M samples: at every voluntary action, every
  other player still in, with its real cards. The raw hands are kept (`hands-*.jsonl.gz`), so a new
  featurisation does not replay them. Test: every tenth session, and the targets of a tenth of the
  models (never a target in training).
- **The network** (`belief_model.BeliefNet`): a GRU over the hand's tokens (the target's own
  marked), the target's statics (position, stack, HUD) and the board give a context; each of the
  1326 combos is scored as `<A h, psi(phi(c, board), class(c))>`, the combos the observer sees masked.
- **First reading** (20,000 steps of 2,048, `runs/`): on the opponents that have acted, the true combo
  gets 1.48 bits more than "any two cards" (the believed range ~486 combos of ~1,000; river 1.41 bits
  over every sample, 431 combos); 0 bits on those that have not spoken yet, rightly (59% of the
  samples, mostly preflop). The same on models never seen (1.57). The actions of the hand are most of
  it (`no-tokens` 0.88 bits); **the HUD adds little** (`no-hud` 1.44), in line with `hud_study`: the
  store's models play alike.
- **Worth to a decision** (`belief_equity.py`): the explained variance of my heads-up equity against
  the opponent's real hand (the equity network's expectation) goes from 0.26 with my `phi` alone to
  **0.46** with the range vector, against the opponents that have acted (river 0.21 -> 0.40); the
  equity computed exactly against the believed range reaches 0.51 (the 64 numbers lose little); the
  oracle 0.98.
- **Memory instead of the HUD** (`belief_history.py`, `PlayerMemory`): each past hand of the target
  (all its tokens, its cards only if it showed them at a showdown, its result) becomes a vector, a GRU
  runs over them in order; trained by whole sessions. Arms `hud` / `memory` / `both` / `none`,
  reported by how many hands of the target the table has seen (8,000 steps of 4,096, one seed,
  `history/`). Bits gained on the targets that have acted: none 1.40, HUD 1.43, both 1.45, **memory
  1.47**; after 50+ hands of the target seen: 1.40 / 1.44 / 1.46 / 1.48, after 1-9: 1.35 / 1.33 /
  1.34 / 1.36. The memory is at least as good as the HUD and its edge grows with the hands seen
  (where `none` stays flat), but everything the past hands give is small (+0.08 bits at most): the
  store's models differ little from one another. A memory would matter more against opponents that
  differ (styles, humans); not measured.
- **In production** (2026-11-17, the user's choice: the memory in place of the HUD): the `memory` arm
  was exported and read by feature version 5 (see "Version 5"
  in the RL section). The policy is given the range's mean and width per opponent, not the equity
  against it: an exact equity is 1326 equity-network calls per opponent and decision, and offline a
  head on the mean and spread recovered most of it (0.475 against 0.509), which the policy's trunk can
  learn as well.

- **The second data set and network (2026-11-17, in production as `belief_evaluator/
  belief-memory-v2.pt` until 2026-11-18, when `belief-memory-v3.pt` replaced it; no version-5 model
  had been published; the first file was never used by a model and is deleted)**: `data-v2/`,
  12,000 sessions of 200 hands (2.4M hands, ~39M samples, 3.1 GB), every model of the store and the
  26 anchors (`--with-anchors`, 30% of the seats from the top 100), half the seats with a style of
  the fifteen axes at their full calibration (spread 0.75, temperature spread 0.3, jitter 0.2:
  harsher than the fleet's). The first data set had styles at scale 1, which barely move a model.
  The `memory` arm, 20,000 steps of 16 sessions and 4,096 samples (~25 min on the GPU,
  `history-v2/memory`). On `data-v2`'s test sessions, on the opponents that have acted:

  | | every one | styled | not styled | seen 0 hands | seen 50+ | models never seen |
  |---|---|---|---|---|---|---|
  | first network | 0.22 bits | **-0.82** | 1.38 | 0.10 | 0.25 | 0.36 |
  | second network | 1.29 | 1.08 | 1.52 | 1.05 | 1.31 | 1.34 |

  The first network is **worse than "any two cards" on a styled player** (it believes the store's
  play and is confidently wrong); the second reads styled players at 1.08 bits and plain ones better
  than the first did (1.52). **The memory now pays**: +0.26 bits from a player never seen to one
  seen 50+ hands (+0.08 on the first data set, where the players were alike) -- the hypothesis of the
  history study, that a memory matters against players that differ. The loss was still falling
  slowly at 20,000 steps (6.754, 6.725, 6.712, 6.710 at 5k/10k/15k/20k).

## Real players: how they play, styles that copy them, a model that imitates them (2026-11-18)

Studies on the real hands of `dataset_real_hands/unified` (HandHQ, online 2009; nothing in `src/`
uses them).

- **How they differ** (`studies/agents/human_style.py`, `checkpoints/studies/human_style/`): the nine
  HUD statistics per player. At 3-6 seats and 50+ bb the store's models play more preflop (PFR 20 against
  13, 3-bet 9 against 4) and fold less after it (WTSD 40 against 29); Pluribus's professionals are
  between the two.
- **Profiles** (`studies/agents/human_imitation.py profiles`, `checkpoints/studies/human_imitation/
  profiles.json`): k-means (k 5) on 31,673 HandHQ players (3-6 seats, 200+ hands, rates shrunk to the
  median by their chances); a profile is its cluster's median, with its share of the players.
- **Styles fitted to them** (`fit`, `fit.json`): for each profile the fifteen axes and the temperature
  of `rl/styles.py` (in units of the full calibration, `FULL_SCALES`) such that the #1 playing it shows
  the profile's statistics, at **human tables** (3-6 seats, 50-100 bb, every seat a profile drawn by
  its share). The gradient is a weighted regression of each seat-session's counts on a small random
  perturbation of its style (`--perturb`, so one simulation gives every profile's rates and slopes),
  then a Gauss-Newton step with a ridge. 12 rounds of 400,000 hands (the last four with the axes
  allowed to +-3: the looseness axis saturates at -1.5 and VPIP stayed ~36): every profile within
  0.07-0.22 population sd of its target over the nine statistics (the unstyled #1: 1.0-2.4). What is
  left: the tight-aggressive profile's VPIP (30 against 22, the looseness axis at -3). Every human
  profile needs the looseness and preflop aggression far down (to -1.5..-3), a lower c-bet, and a
  temperature 0.6-1.2.
- **Their strength** (`strength`, paired hands at the training mixture, one seat, the #1 in every
  other, two seeds of 200,000 hands each, bb/100 against the #1 in that seat): medio/fold-to-c-bet
  +0.8/+1.3, tight-aggressive -9.5/-9.2, medio/low c-bet +0.5/-1.2, **loose-passive +4.2/+6.0** (+-3.3),
  loose-balanced -13.0/-10.9. Three human styles cost nothing against a table of #1s and the
  loose-passive one (calls, rarely raises, never folds to a 3-bet) beats it: the #1 over-raises into
  callers. Against the #1 only, not against the field.
- **A model that imitates them** (`studies/human_clone/`: `clone_generate.py`, `clone_train.py`;
  `checkpoints/studies/human_clone/`): every HandHQ hand of one file in 25 (882,477 hands, 1% the
  engine plays otherwise) replayed through the engine with a session's statistics tracker, so every
  human decision (6.9M) is what one of our models would be asked, version 3. The #1's policy is
  trained to give the actions taken; **a player's cards are known only when shown**, so the loss is
  the likelihood of everything a player did in a hand marginal over the cards it could hold (`log
  mean_c prod_t pi(a_t | c)`, 64 uniform candidates, the true cards when shown): maximum likelihood,
  not the showdown-biased "train on shown hands". 20,000 steps of 384 player-hands (~55 minutes on the
  shared GPU). Held-out sessions: loss 3.03 nats a decision for the #1, **0.85** for the clone; on the
  decisions with the cards known its likeliest bin is the human's 66% of the time (the #1: 41%). At
  human tables, every seat the clone, it shows the human median within 0.35 sd (the #1: 1.42; VPIP 35
  against 28 is the gap). **It is weaker than our models**: -18.6/-22.7 bb/100 against the #1 in the
  duel above, and against the anchors (300 sessions, the same for both) 1731 / -5.0 bb/100 against
  the #1's 1945 / +25.8, about the anchors' generation of 2026-10-08. Not used anywhere: a candidate
  for human-like opponents in training, or a human prior to start PPO from.
- **A clone per profile, and the clones as anchors** (2026-11-18, the user's request). `clone_generate.py`
  keeps each group's player (`<site>|<name>`), `human_imitation.py profiles` writes `profile_of` (player
  -> profile; 66% of the groups belong to a profiled player), and `clone_train.py --profile K` trains on
  that profile's players only: from the general clone, 4,000 steps at 5e-5, held-out loss on the
  profile's players 1-4% below the general clone's (loose-passive 0.892 -> 0.859, its likeliest bin the
  human's 70% -> 74%). All six (general + five) rated against the anchors from 1500 over 500 sessions
  (`rate_and_publish.py --publish --prefix human`): p0 medio/fold-to-c-bet 1792 (+3.4 bb/100), p1
  tight-aggressive 1793 (+2.4), p2 medio/low c-bet 1791 (+3.4), general 1748 (-1.7), p3 loose-passive
  1744 (-2.6), p4 loose-balanced 1723 (-9.0); then made anchors at those ratings
  (`studies/agents/add_anchors.py`, `global_arena.promote_to_benchmark`, the move the fleet's own
  promotion does) and settled by a `benchmark_arena` run (`checkpoints/studies/human_clone/arena/`).
  The anchors then hold a human-like ladder in the middle of their range; the styled #1s were left out
  by the user's choice.

## Belief on models and on real players (`studies/belief/belief_unified.py`, 2026-11-18)

The `memory` arm trained on any mix of sources (`--weights group=w`, a group is a prefix of the source
names: `selfplay` = `data-v2`, `handhq`, `acpc`), a player identified by name (`player`, `seq_pos`:
the memory runs over each player's own hands, however many an online session names: the memory grid
holds only the players present, `memory_inputs`), and a **condition** input (1: the cards are known
because they were shown at a showdown, which is all an online hand tells; 0: dealt known, our models,
ACPC, Pluribus; play asks with 0; `--condition-share` of the dealt samples whose target showed are
read again with 1). `--test-only` sources (Pluribus: five professionals and the bot, every card) are
never trained on. Every source is reported on its test sessions, also on a row "showdown, letto come
mostrato" (the samples whose target showed, read with the condition 1), the one row every network
can be compared on. `--evaluate-run` evaluates any saved `belief.pt` (this script's or
`belief_history.py`'s) on whatever `--data` loads; `--stop-after` ends a run of `--steps` early, so
arms are compared at equal steps and learning rate.

**Trained on one, read on the other** (10,000 steps of 16 sessions and 4,096 samples, one seed, the
same schedule; `checkpoints/studies/belief/unified/`, `eval-*/evaluation.json`): bits gained on the
true hand over "any two cards", the opponents that have acted.

| network | our models (styled) | HandHQ (online) | Pluribus pros | ACPC bots |
|---|---|---|---|---|
| models only (`M-models`) | **1.24** | 0.68 | 0.55 | -0.07 |
| humans only (`H-humans`) | 0.58 | **1.45** | **1.34** | 0.18 |
| v2 in production (models, 20,000 steps) | 1.29 | 0.63 | 0.70 | -0.06 |
| everything (`A-all`: selfplay 0.45, handhq 0.35, acpc 0.2, condition) | 1.21 | 1.36 | 1.29 | 0.39 |

Neither transfers: each reads the other's players at about half (the human network on our models,
even read as shown, 0.72 against 1.31). The network trained on online players' showdowns reads the
professionals of Pluribus, every card dealt known, almost as well as it reads online players (1.34),
so it learnt how people play, not only which hands reach a showdown; the networks trained on our
models read them at 0.55-0.70, confidently wrong (narrower ranges, 340 combos against 420). Nobody
reads the ACPC heads-up bots well (200 bb, near-equilibrium play): 0.39 bits trained on them. **One
network on everything costs almost nothing on each** (`A-all`: 1.21 on our models against 1.24, 1.36
on HandHQ against 1.45, 1.29 on the professionals against 1.34): the candidate to replace v2, which
is a models-only network whose ranges are worth half against people (not exported yet; replacing
the production file resets the version-5 lineages, of which the store has none). **In production
since 2026-11-18** as `belief_evaluator/belief-memory-v3.pt` (the 10,000-step `A-all`, exported with
`belief_export.py`, which handles the condition column; on a test session the production reader's
ranges equal the study network's within 1.3e-5). `A-long` (`--steps 300000 --keep-evaluations`, a copy
every 25,000 steps) is the longer run of the same arm (11.3 h on the shared GPU). Bits on the acted
opponents, by step (25k / 100k / 300k): our models 1.27 / 1.27 / **1.11** (best 1.30 at 50-75k, then it
overfits the self-play data: the training loss keeps falling), HandHQ by site 1.22-1.53 / 1.26-1.55 /
1.25-1.56 (flat from ~100k), Pluribus 1.40 / 1.39 / 1.34 (8,568 samples, noisy), ACPC 0.35-0.49 /
0.39-0.56 / 0.40-0.60 (still rising slowly). **The candidate is the 100k copy** (`A-long/belief-0100000.pt`),
above v3 everywhere; not exported: replacing the file again resets the version-5 lineages.

## Belief architecture, size and data (`checkpoints/studies/belief/arch/`, 2026-11-19/20)

`belief_unified.py` takes `--hand-encoder gru|transformer` (what reads a hand's tokens, the current hand
and each past hand of the memory; `belief_model.TokenTransformer`, 2 layers, 4 heads), `--memory
gru|attention` (a causal transformer over the player's past hands instead of the GRU: the state before hand
k reads hands 0..k-1 only, pinned by the check in the study) and `--head dot|mixture|mlp` (a range as the
log of a sum of `--mixture` dot products, or the dot product plus an MLP on `psi(c) + q(h)`). Only the
default (GRU, GRU, dot) is what `rl/belief.py` reads: `belief_export.py` refuses the others. New self-play
data: `data-v3`, 24,000 sessions as `data-v2` (seed 2000000), 78M samples. Arms (100,000 steps each, the
A-all mix, a copy every 25,000): `base-v2` (old data), `base`, `att-mem`, `mixture`, `mlp`, `tf-hand`,
`small` (64/128/32/64), `large` (256/512/128/256), all but the first on data-v2 + data-v3. One arm fills the
GPU (59 GB, 90%), so they run one after another (`queue.sh`).

**More self-play data** (`base-v2` against `base`, 100,000 steps, bits on the acted opponents): on the real players,
whose test sessions are the same for both, nothing changes (HandHQ 1.420 / 1.426, ACPC 0.518 / 0.525, Pluribus
1.37 / 1.36). On the self-play test sessions of data-v3, which neither trained on (`--evaluate-run`, `eval-v3-*`):
`base-v2` 1.08, `base` **1.20** (every street, every count of hands seen). data-v3 was played by today's store and
anchors (the human clones among them), so part of that is a newer field rather than more hands: `base-v2` reads its
own data-v2 test at 1.30 and the new one at 1.08. On data-v2's test `base` is ~1.35 (inferred from its mixed test,
1.25 over both): more hands help a little even on the old field. Old-data arms are compared with `base-v2`, the rest
with `base`.

**Architectures** (one seed, 100,000 steps, against `base`; bits on the acted opponents: self-play test, HandHQ mean
over the six sites, ACPC mean over the eight years, Pluribus): `base` 1.254 / 1.412 / 0.511 / 1.356; `att-mem` (attention
over the past hands) 1.236 / 1.409 / 0.518 / 1.338; `mixture` (4 dot products) 1.258 / 1.418 / 0.525 / 1.340; `mlp` head
1.260 / 1.418 / 0.523 / 1.351. Every difference is under 0.02 bits (ACPC +0.01-0.015 for the two heads, attention memory
-0.02 on self-play): the GRUs and the dot product are not what limits the network. None is worth leaving the
production shape for, which is the only one `rl/belief.py` reads.

**Transformer over the hand, and size** (same reading): `tf-hand` 1.249 / 1.409 / 0.513 / 1.396 (level, 0.89M parameters
against `base`'s 0.49M); `small` (64/128/32/64, 0.15M) 1.196 / 1.386 / 0.449 / 1.213, below everywhere; **`large`
(256/512/128/256, 1.8M) 1.282 / 1.431 / 0.567 / 1.381, above everywhere** (+0.03 self-play, +0.02 HandHQ, +0.06 ACPC)
and still rising slowly at 100k (+0.003-0.004 over the last 25k). **Size is the one lever that moves it; the
architecture does not.** Wall time on the GPU 2.7 h (`base`) / 4.0 h (`large`). Not exported: `large` keeps the
production shape (GRU, GRU, dot), so `belief_export.py` takes it, but it costs more per decision at the table (the
GRU and the context MLP of ~0.8 ms a decision, measured at `base`'s size) and replacing the file resets the version-5
lineages: decide with the user. **Its cost in training, measured** (2026-11-20; three isolated `poker-train` runs side by
side, the fleet's settings, 3,000 hands an iteration, one core each, CPU seconds of iterations 2-4): feature version 3
45 s an iteration, version 5 with the production-size belief 89 s, with `large` 112 s. The belief is ~49% of an
iteration at the production size and ~60% with `large`, which makes an iteration ~25% longer than today's version 5.

## A belief for the store of today (`checkpoints/studies/belief/improve/`, 2026-11-25/26; in production as v4)

`data-v4`: 24,000 sessions as `data-v3` (seed 3000000) played by the store of 2026-11-25 (868 models, 46% of
them version 5) and the anchors. Two networks on data-v3 + data-v4 + the real hands (the A-all mix), 150,000
steps of a full schedule: `base` (the production shape) and `large` (256/512/128/256). Both are flat from
100k to 150k steps (self-play 1.10 -> 1.11 bits, 1.13 -> 1.13): more steps on these data buy nothing. Every
candidate read on data-v4's held-out sessions (`--evaluate-run`) and the real hands, bits on the acted
opponents, and the variance of my equity against the true hand explained by the range's mean
(`belief_width.py --held-out`, acted opponents; my hand alone 0.332, the true hand 0.984):

| network | self-play v4 | HandHQ | ACPC | Pluribus | equity explained |
|---|---|---|---|---|---|
| v3 in production until now (A-all 10k) | 0.71 | 1.35 | 0.38 | 1.29 | 0.451 |
| A-long 100k | 0.66 | 1.40 | 0.50 | 1.39 | 0.461 |
| arch/base | 0.93 | 1.41 | 0.51 | 1.36 | 0.484 |
| arch/large | 0.94 | 1.43 | 0.57 | 1.38 | 0.491 |
| **improve/base -> `belief-memory-v4.pt`** | **1.01** | 1.42 | 0.54 | 1.32 | **0.505** |
| improve/large | 1.03 | 1.44 | 0.58 | 1.39 | 0.512 |

**A belief network ages as the store moves**: v3 read its own field (data-v2) at 1.21 bits and reads the
store of nine days later at 0.71. The new `base` gives the range ~45% more of the equity over my hand alone
(+0.173 against +0.119); `large` adds little more (+0.02 bits, +0.007) for ~25% longer iterations, so v4 is
`base` (the production shape, no cost at the table). The width (the 33rd number) still adds nothing with any
of the six (`media+ampiezza - media` ~0). v4 is a reset for the version-5 lineages: no model of the store
carries it, so every version-5 worker starts from scratch until one is published. Retraining it as the store
drifts would be a reset each time unless a parent could take a new belief (its output means the same, the
mean of `phi` over a range: only how accurate it is changes); not built, not measured.

## Player embedder (`studies/player_embedding/`) -- a study, nothing in `src/` uses it

The offline gate for the idea in the TODO ("an embedding of the player's past actions"): a GRU over
the hands a player has played (one step per hand, hands 0..t-1 only for the embedding before hand t)
turns what an observer saw into a few numbers; a predictor, given those numbers, the public spot and
**the player's own cards** (so the embedding is only rewarded for the style the cards do not
explain), predicts the action. `embed_generate.py` plays mixed tables of the store's models (random
styles on a share of the seats) and writes shards; `embed_train.py` trains it and the same predictor
with no embedding, and prints the gain in action cross-entropy **on models held out by name**, by
hands seen and by showdown mode. The showdown is seen through a simulated muck: winners show, each
loser by its own `p_show` (a quarter never, a quarter always, the rest between), and the training
draws the mode (`full`/`winners`/`none`) per sequence; `none` is what the embedder is worth when no
card is read, as the spot screen does today. Run line and reading of the table in its `README.md`;
tests in `tests/unit/test_study_player_embedding.py` (the leak test -- hand t is not in the embedding
used to play it -- is the one to keep). The models play with **zero opponent statistics** in the data (`--with-opponent-stats` restores them),
so what is read is each model's own style and not its reactions. First reading (models reading the
statistics): gain +0.05-0.07 nats from hand 10 on, the same for GRU and running mean, half for a causal
transformer, the same under every showdown mode; one seed, baseline = no embedding. Not done:
the comparison against the nine statistics, held-out archetypes, the tracker and a feature version.

## GUI (`gui/app.py`, `players/gui.py`)

Tkinter was chosen over a local web app specifically to avoid adding a new
dependency (Flask, etc.) — it ships with Python. Architecture:

- **The bot builder seats trained models, and only trained models**:
  `AddBotDialog` offers a "Modello addestrato" combobox listing the 20
  best-rated checkpoints found across every machine's pool, newest ratings
  first, and nothing else. The spec it produces is
  `{"key": "model", "path": ...}`, which `_bot_spec_to_key_string` renders as
  `model:<path>` — the same string the CLI understands, so nothing in
  `build_players` needs a GUI-specific branch. "Aggiungi" is disabled when no
  checkpoint is found, rather than offering a choice that would fail on
  confirm.
- **Setup screen bot builder**: `SetupFrame` has no free-text bot field and no
  "number of players" field; `self.bot_specs: list[dict]`
  (each `{"key": "model", "path": ...}`) drives a row of rectangles (one per
  configured bot, each with a "-" to remove) plus a trailing "+" that opens
  `AddBotDialog` to pick a trained model. `num_players` is *derived*
  (`human_seats + len(bot_specs)`, capped by `GameConfig`'s own 2-9
  validation) rather than typed separately — keeps the visual builder as the
  single source of truth. `_bot_spec_to_key_string` turns a spec back into
  the exact `model:<path>` string `build_players` and `validate_bot_key`
  understand.
  - **`bot_specs` is pre-populated, not empty, when the setup screen opens**:
    one instance each of the top 6 models by rating in the *global* Elo
    registry (`cli/play.py::discover_global_top_models`, reading
    `checkpoints/global/registry.json`, the snapshot of the per-model files), so a first-time player sees a
    sensible table immediately instead of an empty one needing six manual
    "+" clicks before anything can start. `AddBotDialog`'s
    `discover_trained_models` reads the same global ranking (its top 20), so the
    default table and the picker agree on what "best" means. Still just a starting
    point — the player can remove any of these or add others through the
    same dialog as always, and if the global registry is missing, empty, or
    has fewer than 6 members with a file still on disk, the list is
    correspondingly shorter (never an error).
  - **No `checkpoints/` at all (a PC that only cloned the repo, like the
    Windows box the GUI runs on): the models come from `top_models/`**
    (`cli/play.py::discover_top_models_folder`, the folder
    `rl/push_top_models.py` commits: `<label>.pt` + `ratings.json`). It is a
    fallback inside `discover_global_top_models`/`discover_trained_models`, so
    the default table, the bot picker and the spot screen's advisors all get it;
    it applies only when the registry yields nothing, never mixed in.
    `push_top_models` passes `fallback_dir=None` -- it must not "find" the very
    copies it is replacing -- and so must any test asserting an empty result,
    because the tests run from the repo root, where `top_models/` exists.
    **On the `v2` branch the models in `top_models/` are the v1 ones and are
    provisional**: the folder stays, but its contents must be replaced with the
    first good v2 models (via `push_top_models`) as soon as they exist. Once v2
    changes `OBS_DIM` or `FEATURE_VERSION`, `check_compatible` rejects these files,
    so the GUI's default table, the bot picker and the spot advisors would find
    nothing loadable until they are replaced.
- **Blinds can go up during a session**: two fields on the setup screen ("Aumenta i bui ogni N
  mani", empty = never, and the factor, comma or dot) build a `BlindSchedule` passed to the
  session's `Table`. The table frame follows each hand's big blind (the wheel's step is in big
  blinds) and logs "I bui salgono" when it changes. Bots keep reading in big blinds, see the
  engine note above.
- **The seat whose turn it is is painted green, and each seat shows its last action under
  "Bet:"** (`TURN_BACKGROUND`, `_set_turn_seat`, `_last_actions`). The tint is a third family of
  styles beside `Seat.*` and `Dealer.*`, applied by `_apply_tint`: the turn wins over the dealer's
  yellow (the "D" above the box still says who has the button). **A bot decides in microseconds
  and `ActionReporter` pauses *after* the action, so the green has to name the next player
  before they are asked**: the engine announces it (`first_actor` in `on_hand_started` and
  `on_street_dealt`, `next_seat` in `on_action_applied`, None when nobody is due), computed with
  the same test the round uses to ask (`table._next_to_act`), so during the pause that holds the
  finished action the next player is already green -- and in step mode it stays green until
  "Avanti". `on_street_dealt` now fires *after* `start_new_street_betting` (it only sets up the
  street; nobody is asked until the hook returns) to be able to say who opens it. The last
  action is the log's own text (`_describe_action`) for the seat's latest *voluntary* action of
  the hand (blinds do not count), cleared when a new hand starts. Pinned by
  `test_the_player_announced_as_next_is_the_one_asked_next` (engine, 900 random hands) and
  `test_the_green_seat_is_the_one_that_acts_next_over_real_hands` (the real hooks and reporter
  replayed into a frame).
- **A bot's action probabilities, in step mode with the opponents' cards shown** (a panel under
  the seats, `_show_probabilities`): for the bot about to act (the green seat), each legal bin
  with its probability, a bar, the raise's amount, the likeliest in bold. Bots only: a human has
  no advisor (`TableFrame(advisors=)`, built in `start_session` from the `RLAgentPlayer`s,
  `action_probabilities`). The numbers are the policy's own softmax (`make_policy_fn(...)
  .distribution`, with the opponent style if any), computed without sampling, so asking does not
  move the random stream the game depends on. **The decision is built ahead of the question**:
  `first_actor_view` (`on_hand_started`, `on_street_dealt`) and `next_view`
  (`on_action_applied`) are `(Observation, legal actions)`, exactly what that player is then
  handed (pinned in `test_full_hand_flow.py`), so the panel can fill while the game is held. An
  action that follows another gets its pause from `ActionReporter`; **the first action of a hand
  or a street follows none, so `wait_for_first_bot` holds the game for "Avanti" there too -- only
  in step mode with the spy on** (the rest of the time the pacing is what it was). The spy
  state lives in `step_mode_state["spy"]` because the session thread cannot read a Tk variable.
  Toggling the spy off while the game is held on that gate does not release it: press Avanti.
- **Busted players disappear from the table**: `TableFrame._hide_seat`
  calls `grid_remove()` (not just blanking the labels) on a seat's box once
  its stack hits 0, called from both `_render_observation` (seat missing
  from `Observation.seats`) and `_render_final_stacks` (`final_stacks[seat]
  == 0`). `grid_remove()` hides the widget but does **not** clear its
  Canvas contents — a hidden seat's card canvases still have stale drawn
  items sitting in them. Filter out `seat in self._busted_seats` before
  trusting a `canvas.find_all()` count on a seat that might be hidden.

- **`GuiPlayer`** (`players/gui.py`) is the only new integration point, and
  it's tiny: `act()` puts a `GuiEvent("your_turn", (observation, legal_actions))`
  onto a shared `queue.Queue`, then blocks on its own private `decisions`
  queue until something pushes an `Action` back — `Table`/`engine` are
  completely unaware a GUI exists.
- **Threading model**: Tkinter's mainloop must own the main thread, so
  `Table.play_session`-equivalent play (`_run_session` in `gui/app.py`) runs
  on a background daemon thread instead. The background thread is only ever
  blocked waiting on the human's own decision (bot decisions are
  instantaneous); the GUI thread polls the shared event queue every 100ms
  via `self.after(100, self._poll_events)` and updates widgets from there.
  Never touch Tkinter widgets from the background thread directly.
- **No mid-hand "stop" mechanism** — the daemon thread just dies when the
  window closes. Deliberately not built (see `_run_session`'s docstring);
  add one later only if it's actually needed.
- **Actions are reported from the engine, not from a `Player` wrapper**
  (`Table.on_action_applied` -> `gui/app.py::ActionReporter`). A wrapper
  around `Player.act()` is structurally incapable of showing what an action
  did: the engine applies the action *after* `act()` returns, so a wrapper
  only ever sees the state from before it, the table would show every move
  as not yet made and be corrected only by the *next* action -- so the last
  action of a street would **never** be drawn at all, the next event being
  the new community card. `on_action_applied` carries `{hand_id, seat, player_id, name, action,
  record, observation}` with the Observation from *after* the action, and
  `ActionReporter` publishes it and only then paces -- so what the pause
  holds on screen is the finished action, chips in and pot updated. The
  Observation is built only when a hook is installed, so training pays
  nothing for it.
  - **The human is reported the same way**, which is why `GuiPlayer.act()`
    does not publish anything itself: one path, one place, post-action
    state for everyone. `ActionReporter` skips the pause for the human's
    own seat -- they already "stepped" by clicking.
  - **Pacing lives in the GUI, not the engine**: `ActionReporter` sleeps
    `BOT_ACTION_DELAY_SECONDS` (1.0) after a bot action, or blocks on the
    shared `step_gate` while step mode is on, on the session thread. Without
    the delay a whole hand's events land between two of the GUI's 100ms
    polls and render as one jump; that is what makes an unattended bot-only
    session watchable at all, not just step mode. `delay_seconds` is
    overridable so tests do not sleep for real.
  - **A new community card needs its own beat too**
    (`NEW_STREET_DELAY_SECONDS`, 1.0, in `on_street_dealt`). The engine
    deals the street and the next player acts microseconds later, so
    without it the card and that first action arrive in the same poll and
    read as one event -- the card looks like it came *instead of* the
    action.
  - Toggling step mode off pushes one release onto `step_gate` (in case a
    bot is mid-block right then) and toggling it back on drains any
    leftover release first -- without that pairing, either a bot could stay
    stuck until one extra "Avanti" click, or a stale release could silently
    skip the next real pause. Step mode can also be preset from
    `SetupFrame` before a session starts (`start_session(..., step_mode=...)`),
    since toggling it only after `start_session` already returned can lose
    the race against instant bot-only hands finishing before the checkbox
    click even lands.
- **"Who am I" is a property of the GUI, never of the Observation being
  rendered.** `_render_observation` takes the human's seat from
  `self._human_seat`, not from `observation.my_seat`. Most Observations it
  draws belong to whichever player just acted, so reading `my_seat` would label
  *that bot* "(tu)" and pass `is_me=True` to `_draw_seat_cards`, which draws
  its hole cards as an empty slot -- the seat would look folded every time it
  acted, and in spectator mode one bot would always wear the marker. The same
  rule applies to the full-size "Le tue carte" panel: with no human seated it
  draws nothing, instead of flipping between opponents' hands.
- **The dealer's whole seat box is tinted**, not just tagged
  (`_set_dealer_seat`, `DEALER_BACKGROUND`). ttk widgets take their
  background from their *style*, never from a `bg` option, so this needs
  two parallel families of styles -- `Seat.TLabelframe`/`.TLabel`/`.TFrame`
  and `Dealer.*` -- set up once in `_configure_seat_styles`; restyling only
  the `LabelFrame` would leave the name/stack/bet labels and the inner card
  frame sitting on default-grey patches inside a yellow box. The card
  Canvases are classic `tk` widgets and are recoloured directly. The
  highlight is set from `hand_started`'s `button_seat` and refreshed from
  every `Observation.button_seat`, so it cannot drift out of step with the
  "D" label below.
- **The dealer button is its own bold label above the seat box**
  (`seat_widgets[seat]["dealer"]`/`"dealer_label"`), not folded into the
  name text the way "(tu)" still is -- a plain "(D)" suffix on a 16-char-wide
  name label was easy to miss. `_render_observation` sets it from
  `seat_info.is_button` every render; `_hide_seat` grid-removes it alongside
  the seat's frame (a busted seat must not leave a stray "D" behind), and
  `_reset_seats_for_new_hand` clears it up front for the same stale-data
  reason as the other per-seat fields (see the note on that function).
- **Opponent-card "spy" toggle**: `Table` accepts an optional
  `on_hand_started` callback (fired once per hand, right after blinds are
  posted, with `{hand_id, button_seat, sb_seat, bb_seat, small_blind,
  big_blind, hole_cards}`) purely as a spectator/debug hook -- nothing in
  `Player`/`Observation` was touched to add this, since leaking opponents'
  hole cards into the normal per-player interface would be a real design
  flaw for the eventual RL section. The GUI wires this hook to cache
  `hole_cards` and a checkbox flips whether `TableFrame._draw_seat_cards`
  draws opponents' actual cards or a face-down back.
- **The all-in runout is invisible without an engine hook.** When everyone still in the hand is all-in, `Table` calls no
  `Player` at all for the remaining streets -- `_run_betting_round` returns
  immediately -- so a spectator that only watches `Player.act()` saw
  *nothing* between the last bet and the final stacks: the board never
  appears and the hand looks like it skipped its own ending. `Table` therefore
  takes a second optional spectator hook, `on_street_dealt`, fired right
  after each street's community cards are dealt with `{hand_id, street,
  community_cards, betting_closed}`; `betting_closed` is read *before*
  `start_new_street_betting` (`len(actionable_seats()) <= 1`). Two
  deliberate choices: the flag lives in the engine because only the engine
  knows it, but the *pacing* (`ALL_IN_STREET_DELAY_SECONDS`, on the session
  thread in `start_session`'s callback) lives in the GUI, exactly like
  `ActionReporter`'s own delay -- `Table` stays free of display concerns.
  The GUI also turns over everyone still contesting the pot at that point,
  as a real poker room does once there is nothing left to protect.
- **Who has mucked is read off the last Observation**
  (`TableFrame._folded_seats()`), which is the state from *after* its
  action, so a fold is visible in it immediately and the GUI keeps no
  fold-tracking of its own. There is no Observation at all when a runout
  begins with no action having been taken -- every seat all-in on its own
  blind -- and then nobody has folded, which is the one case the method
  guards.
- **A hand stays on the table until "Mano successiva" is pressed.** At a hand's end every
  participant's cards are turned face-up (`_reveal_hand_end`) and the session thread blocks on
  `next_hand_gate` (event `awaiting_next_hand`, no timer: `NEW_HAND_DELAY_SECONDS` and
  `SHOWDOWN_REVEAL_SECONDS` are gone); the button appears in the actions row. The table is
  cleared (`_clear_table`) only when the next `hand_started` arrives, and a seat that just
  *busted* is deliberately **not** hidden before that -- a player who shoved and lost is
  precisely the one whose cards are worth seeing. No button after the last hand or when fewer
  than two players have chips (the session ends instead).
- **Per-street last action, grey folds.** The "last action" line under a seat's bet shows only
  an action of the *current* street (`_last_actions` filters on `observation.street`, and
  `_render_street_dealt` clears every line). A folded seat's box is dark grey (`Folded.*`
  styles, `FOLDED_BACKGROUND`, light text) until the next hand; turn > folded > dealer in
  `_apply_tint`.
- **The raise panel is scrollable and has pot-fraction shortcuts.** A mouse
  wheel notch over the slider moves the bet by `WHEEL_STEP_BIG_BLINDS` big
  blinds, and a row of buttons (`POT_FRACTION_PRESETS`: 30/50/66/100%) sets
  it to `_pot_fraction_raise_to`, which is the standard sizing -- match the
  outstanding bet first, *then* bet the fraction of the pot that matching
  produced, giving a raise-*to* level (what `Action.amount` means for
  BET/RAISE, see `Action`'s docstring). Every route into the amount goes
  through one `apply` that clamps to `[min_amount, max_amount]`, so a
  pot-sized raise the stack cannot cover simply offers the legal maximum;
  the buttons only *propose* a size, confirming is still a separate click.
  - **Gotcha: it is easy to invert the scroll direction.** X11 reports the
    wheel as `<Button-4>`/`<Button-5>` and Windows/macOS as `<MouseWheel>`
    with a signed `delta`, so the reflex is one handler reading `event.num`.
    That field is not dependable -- on this build, a synthesised `<Button-4>`
    arrives with `num=8`. Each sequence
    is bound to its own direction instead, which is also what makes it
    testable with `event_generate`.
- **Action-by-action + showdown log**: `_log_hand_start` (from
  `on_hand_started`) prints the blind postings, `_log_action` (from every
  "action_taken" event, human included) prints one line per decision via
  `_describe_action` -- which computes CALL/ALL_IN amounts from the
  `Observation` rather than `Action.amount`, since the engine deliberately
  leaves that field meaningless for those two action types (see
  `Action`'s docstring) -- and `_format_hand_summary` (at "hand_complete")
  prints a showdown section with revealed hole cards whenever 2+ seats
  didn't fold, plus "Pot vinto da: ..." and final stacks. `_describe_action`
  reads the chips off the engine's own `ActionRecord`
  (`stack_before - stack_after` for CALL/ALL_IN, whose `Action.amount` the
  engine deliberately leaves meaningless; `record.amount`, the street total,
  for BET/RAISE) rather than re-deriving them from an Observation. The table
  view does not lag the log -- see the `ActionReporter` bullet above.
  - **The summary names the winning five-card combination**, in Italian,
    next to every showdown contestant and again on the "Pot vinto da:"
    line (`_describe_combination`). Two judgement calls: the Italian
    category names live in `gui/app.py`, not in the evaluator -- they are
    presentation, and the evaluator is the one file in this project
    deliberately left alone -- and a pot taken down by everyone folding
    prints "(senza showdown)" with no combination at all, because nothing
    was shown and the board may not even be complete, so naming a winner's
    hand there would be inventing one. `_order_for_display` re-sorts
    `HandRank.best_five` (which is in combination order, so a pair of tens
    prints as "Ah 7h Tc Th Kd") into pair-first, kickers-descending.
- **Footer/menu-button layout**: the "Torna al menu" button's footer is
  packed with `side="bottom"` specifically so it always reserves its space
  regardless of window height -- packed as a normal top-to-bottom widget
  below the log's `expand=True` `Text` widget it would be silently clipped on
  a window shorter than the summed content height. Any future widget added below existing content should go through
  the same `side="bottom"` treatment rather than plain `.pack()`.
- **Reuses `cli/play.py`'s `build_players`** (with its optional
  `human_player_factory` param, required whenever there is a human seat) and
  `validate_bot_key`, so the GUI's bot-selection field accepts the exact
  `model:<path>` spec the rest of the project uses, with zero duplicated
  parsing logic.
- **Known environment quirk, worked around in code**: this project's own
  Python install has `TCL_LIBRARY`/`TK_LIBRARY` pointing at the wrong
  folder (`<prefix>/lib/tcl8.6` instead of the real `<prefix>/tcl/tcl8.6`),
  which makes a bare `tkinter.Tk()` fail with "Can't find a usable
  init.tcl". `gui/app.py` sets those env vars itself (only if unset and the
  real folder is found) before importing tkinter — see
  `_fix_tcl_tk_library_paths`. If GUI tests ever fail with that exact
  error on a fresh machine, this is almost certainly why.
- `GuiPlayer` is unit-tested (thread-safety of the block/unblock handoff)
  in `tests/unit/test_gui_player.py` without needing a real Tkinter window,
  and `ActionReporter`'s pacing and step-gating in `test_gui_app.py`. Some
  `TableFrame`/`SetupFrame` *logic* (seat hiding, spy-mode card visibility,
  bot-spec formatting) is testable headlessly too and is covered in
  `tests/unit/test_gui_app.py` — `tk.Tk()` + `.withdraw()` works without a
  real display; what's not covered is full click-driven end-to-end flows (those stay manually smoke-tested by
  driving `PokerGuiApp` headlessly and invoking rendered buttons
  programmatically, or counting a card Canvas's drawn items via
  `canvas.find_all()` — but see the busted-seat caveat above about hidden
  canvases first). **Gotcha**: creating/destroying multiple separate
  `tk.Tk()` instances in rapid succession *within one process* is flaky
  on this machine's Tcl/Tk install (an intermittent "couldn't read file
  ...button.tcl" or `invalid command name "tcl_findLibrary"` error despite
  the file existing) — the GUI tests work around it with **one
  session-scoped `app` fixture in `tests/conftest.py`** that every GUI test
  file shares, destroying only its own frames (not the Tk root) between
  tests. Never add another `Tk()` or `PokerGuiApp()` fixture: request `app`.
  **Second gotcha, and it fails an unrelated test file**: that fixture must
  `gc.collect()` on the main thread before tearing the root down. Left to
  chance, the frames' `StringVar`s are collected later by whatever thread
  happens to trigger a GC -- a worker in `test_rl_global_arena.py`, say --
  and `Variable.__del__` then raises "main thread is not in main loop" as
  an unraisable exception, which pytest reports against *that* test.
- **Spot advisor mode** (`gui/spot.py` logic, `gui/spot_table.py` seating,
  `gui/spot_view.py` Tk frame; button "Chiedi ai modelli (spot)" on the setup
  screen). The screen is **eight chairs round the edges of a canvas that fills the
  screen, the felt in the middle** (`CHAIRS`), yours at the bottom and always seated; "+" on an empty chair seats an opponent, with a
  name and a stack, and every player has a "D" button for the dealer. Everything
  is buttons: the board is five card buttons in the middle, your two cards sit
  under your chair, and each card is chosen in a popup (`CardPicker`) by rank and
  then suit, with cards already used disabled. When it is someone's turn their
  action buttons appear on their chair; on yours, with both cards set, the top 5
  global-Elo models answer by themselves.
  - **The chairs sit in a square, not round an oval, so they do not overlap**
    (`spot_table.chair_slot`): bottom middle (you), the corners, the middle of the
    left and right sides and the top middle, clockwise from you. Each box is pinned
    by the side facing its edge (Tk anchor "s", "sw", "w", ...), so it grows
    inwards when its actions appear and stays on the canvas. **The canvas fills the
    screen next to the side panel** (`table_geometry`: screen minus
    `SIDE_PANEL_WIDTH` and `RESERVED_HEIGHT`, never below 1000x620; `show_spot`
    maximises the window when it is on screen) and the felt takes what the boxes
    leave in the middle (`BOX_SIDE`/`BOX_TOP`/`BOX_BOTTOM`): the boxes do not scale,
    so a bigger screen is a bigger table. Filled, not scaled from a base: a canvas
    taller than a 1536x864 screen (Tk's logical size at 125%) cut the bottom row
    off. Gotcha: a frame whose children are all destroyed keeps their size, so the
    actions frame is reset to 1x1 when its buttons go, or a chair that has acted
    stays tall and empty.
  - **Nothing is ever cut off, and a press brings a box to the front.**
    `refresh` ends in `_fit_canvas`, which grows the canvas (and the window) when
    anything sticks out, measured from each chair's *requested* size
    (`_content_bbox` -- `canvas.bbox` lags right after the buttons are rebuilt).
    Should two boxes still meet on a small screen, a press anywhere on a box, buttons included, `lift()`s it
    (`_make_raisable`: a per-chair bindtag placed *first* on every descendant,
    so the clicked button still works; re-applied after every refresh because
    the action buttons are rebuilt), and whoever is to act is lifted
    automatically. The tag is a process-unique counter, never `winfo_id()`:
    Windows reuses handles, so a new chair inherited a destroyed one's binding
    whose `lift()` failed and aborted the script. Tk delivers no pointer events
    to a withdrawn root, so the tests for this `deiconify()` for their duration.
  - **Every amount on the spot screen is in big blinds**: pot, bets on the chairs, action buttons, the raise field and its
    wheel, the log, the models' advice and the status line, written as the
    client writes them ("18,5 BB", comma decimals). The engine still counts
    chips at fixed blinds of 50/100 (`ENGINE_SMALL_BLIND`/`ENGINE_BIG_BLIND`, the
    blinds the models train at; one chip = 0,01 BB, which an ante of 0,1 BB needs)
    and converts only at the
    edges: `spot.format_bb`/`bb_number` to show, `spot.parse_bb` to read input
    (comma or dot, rounded to the nearest chip). "Blind 0,5 / 1 BB" is a fixed
    label (there are no blind entries) and stacks are typed in
    BB (default 100 = 10,000 chips). `describe_action` takes an optional
    `big_blind`; without it it still speaks chips. Gotcha: never `.capitalize()`
    a label with "BB" in it -- it lowercases the rest.
  - **Antes (tournaments)**: an "Ante (BB)" field, filled from the screen. The client's
    pot leaves out the bets in front, so preflop it holds the antes alone:
    `screen_reader.ante_from_pot` divides it by the seats that are not empty, and
    `SpotFrame._read_ante` takes it (rounded to the chip) at a new hand or while no action
    is scripted, never mid-hand. A seat's starting stack is then the stack shown + what is
    in front + the ante, the engine's pot holds the antes (so the pot check holds), and a
    player in sit-out is seated (`seated_seats(antes=True)`): dealt in, they pay the ante
    and fold. Pinned in `test_gui_screen_reader.py`.
  - **The dealer button is the order of play.** `TableLayout.order()` lists the
    occupied chairs clockwise (as seen on screen) from the dealer, and those are
    engine seats 0, 1, 2, ... — which is why no seat number is ever typed. Chairs
    are fixed, so a player can be inserted between two others only where a chair
    is free between them.
  - **Changing the seating clears the actions** (add, remove, move the button):
    the script is a flat list in the engine's own turn order, so it means
    something only for one seating. Stacks, blinds and cards do not clear it —
    the replay truncates whatever stops being legal and says so.
  - **Typed values apply on Return only, never on FocusOut**: a FocusOut binding
    rebuilds the action buttons when one entry is clicked after another, and the
    click on the second is lost.
  - The board is filled in order (a slot is disabled until the one before it is
    set); the engine deals random cards for any street the board does not cover,
    and the screen warns.
  - **The models are never shown a hand-built `Observation`.** The spot is a
    *script* replayed through a real `Table` (`replay`), from scratch after every
    edit (microseconds); cards are placed by `ArrangingRandom`, whose `shuffle`
    arranges the deck at the positions `deal_positions` names (pinned by a test).
    The engine decides whose turn it is and what is legal, so a script cannot be
    illegal by construction; one made stale by editing the table (fewer players,
    smaller stack) is cut at the first refused/orphaned action and reported via
    `SpotState.invalid_from`. The button is always seat 0, so choosing the seat
    chooses the position (`position_names`).
  - `advise` bypasses `RLAgentPlayer` (it samples and drops the distribution) and
    returns the full softmax; torch is imported lazily and the models are loaded on
    the first "Chiedi", not when the screen opens. **It must stay what the model plays**:
    the same `legal_action_mask` (so with nothing to call FOLD is masked and never
    advised) and the same normalisation -- the stack constant the model trained with
    (`table_mix.feature_stack_bb`, its `stack_max_bb`, set on each model by
    `load_advisors`), never the spot's own stacks. Pinned by
    `test_the_advice_is_what_the_model_plays_at_a_table` (equal to
    `RLAgentPlayer.action_probabilities`). The critic's value is not shown: without every
    player's equity a playing model's value is always 0.
- **Spot screen statistics (`SpotFrame.stats`, a `StatsTracker` for as long as the screen is
  open).** The models advising there read their opponents' VPIP/PFR/... like at any table.
  - **Fed only by hands read off the screen, at a hand boundary** (a new deal or the button
    moving, `_record_finished_hand`, called in `apply_reading` *before* the new seating is
    applied, while the layout still describes the old hand): the script rebuilt by `action_sync`
    goes to `StatsTracker.record_hand` as the engine's own records (`SpotState.records`: the
    blinds and the scripted actions only, not the passive ones the replayer plays to finish the
    hand). A spot built by hand is never recorded. Readings stay every 0.5 s.
  - **The hand joined midway is not counted** (`SpotFrame._hand_start_seen`): a hand is
    recorded only if its start was seen, i.e. a hand boundary came after an earlier reading.
    The first reading looks like a new hand (no button seen before it) but is only where the
    screen started watching, usually mid-hand, with the early actions never read. The box
    says "(mano presa a metà: non contata nelle statistiche)". Reset with the table size.
    Tests that need a counted hand start with `_watch_from_the_hand_before`.
  - **One deal, two signs: recorded once** (`_hand_boundary`, `SAME_DEAL_SECONDS` 5). The
    button moving and your new cards often arrive a reading or two apart; recorded at both,
    every real hand counted twice -- the second time as what `action_sync` made of the deal
    in between (players read "out" before their cards arrive, so folds). The other sign
    within 5 s of the first clears the actions but records nothing; the same sign again
    is a new hand.
  - **Identity is the chair** (`chair<N>`, what stays put between hands); a seat the screen
    shows empty (`libero`) is forgotten (`StatsTracker.forget`), since someone else sits there
    next -- **at any reading, not only when the seating is applied** (`_note_players_leaving`,
    after `EMPTY_READINGS_TO_FORGET` = 2 readings in a row, so one misread frame wipes
    nothing): checked only at a new hand, a player who stood up mid-hand and was replaced
    before the next deal handed their numbers to the newcomer. A chair forgotten during a
    hand is forgotten again right after that hand is recorded (`_left_chairs`), or the hand
    the old player was in would be the newcomer's first. "Azzera statistiche" forgets
    everyone (another table).
  - **Into the models: `Spot.seat_stats`** (by engine seat, from `tracker.vectors`), handed to
    the replay's `Table` through `_FixedStats`, which records nothing. The top bar's
    "Policy: avversari sempre nuovi" switch (`fresh_opponents_var`, kept on the app as
    `spot_fresh_opponents`) hands the models no statistics at all, every opponent unseen,
    while the tracker keeps counting and the chairs keep showing them -- the replayed hand is
    rebuilt at every edit and the real tracker must not count it. Each chair shows
    all nine statistics, three a line, each with the chances it is counted over
    ("VPIP 25% (87)", `STAT_LABELS`), "-" for one with none yet, and "nessuna mano
    registrata" before the first. **Always on screen, for every seated chair, yours
    included** (`_show_stats`, at the end of every `refresh`, whatever the state):
    written inside `_show_state` they vanished whenever the rebuilt hand was over or
    the table not playable. The two chairs in the middle of the top and bottom edges
    (`WIDE_CHAIRS`) put their cards and actions to the right of these lines, not under
    them: they have room sideways and none towards the felt.
  - **Limits, accepted.** WTSD is counted like the others: a player who saw the flop and never
    folded reached the showdown unless everyone else folded, and the board is the one last read
    or what the streets of the actions imply (`_board_reached`; the screen may clear the board
    before the next deal). The weak point is the end of a hand: a last fold missed because the
    next deal replaced the hand between two readings makes the player left look like a showdown;
    and a showdown whose face-up cards are read as "out" can make `action_sync` add a fold that
    never happened (so the checks that closed the street are lost). More generally the last
    actions of a hand can be missed, which leans the figures towards what is easy to see.
    Every seated player counts as dealt in. Pinned in `test_gui_screen_reader.py` and
    `test_gui_spot.py`.
  - **The belief networks' memory is the screen's too** (`SpotFrame.memory`, a
    `belief_inputs.MemoryTracker`; `Spot.memory`/`memory_ids`; `spot._FixedMemory` hands the replay's
    `Table` a `MemoryView` and records nothing): fed at the same hand boundary as the statistics
    (`memory_hand_from_actions`, `MemoryTracker.record_memory_hand`), so a version-5 model's `seat_memory`
    is not empty as it used to be. What differs from a training table: the opponents' cards are never
    read, so every player is "not shown" (the memory reads a hand's cards only through a showdown), and
    a player's result is the last stack read minus the starting one where the screen gave both, else
    a folder loses what it put in and anyone else counts 0 (`_hand_results_bb`). The tracker has no
    `forget`: a chair's occupant is a counter (`chair3#2`, `_forget_chair`), bumped wherever the
    statistics forget the chair, so whoever sits there next is never seen. "Azzera statistiche" replaces
    the tracker and the counters, as a training table starts both afresh; "avversari sempre nuovi" gives
    the models no memory. **The advice shows both**: for a version-5 model at a table with a memory,
    `advise` asks twice (`ModelAdvice.unseen`: the same observation with `seat_memory=None`) and the panel
    writes "| azzerata: ..." beside each model's line and the options of the first.
  - **The cards are voted** (`screen_reader.CardVoter`, window 12 readings): a frame misreads a rank
    now and then (Q for 9, J for 7, A for 6 -- measured in `spot_screen.log`, where one hand reads two or
    three values for seconds), so the hole cards are the plurality of the hand's readings and the board is
    voted card by card. A new hand (no card and not the same suits in common, the button moving, an empty
    reading) starts a new vote. The stored crops read 205/205 leave-one-out and survive +-6 degrees of
    rotation, so rotation alone is not the cause; every reading the vote overruled is saved as
    `vision_data/suspect/` (gitignored, 300 a run, named with what was read and voted): the live misreads
    to label, or to train a detector on, if the vote is not enough. **The action button lies over the
    right card** ("CHIAMA", "PUNTA": the bottom of its rank is covered, the "2" became Q, the "4" J):
    a hand's right glyph under `COVERED_BELOW` (0.85) of the left one's height is matched against the top
    part of every example (`CardRecognizer.match(covered=)`, `SlotReading.mask`); on labelled crops with a
    button painted over, 7/36 -> 36/36 (`test_vision_covered_rank.py`).
  - **A card read with little confidence is dropped** (`MIN_RANK_SCORE` 0.75; correct reads are 0.91-1.0 on
    the labelled crops, a rank half under the action button 0.86): a client popup ("Salva e chiudi") hid the
    ranks and the best match of a few stray pixels read 0.5 and 0.67 as a hand. The reading is refused
    ("mano poco leggibile", the screen keeps what it had) and the frame is saved as a suspect
    (`...-vote-uncertain`, at most one every 5 s). A running app keeps the recogniser it started with:
    restart it to get a fix, or its votes keep being the old misreads.
  - **Showdowns** (`ScreenReader._save_showdown`, `_read_showdown_cards`): with the whole board out, every
    opponent seat reading face up is read with the hand's recogniser (the same two-card layout, smaller:
    scores 0.73-0.90, accepted above `SHOWDOWN_READ_SCORE` 0.7, voted per seat), into
    `ScreenReading.shown_cards`; the actions box writes them beside the player on its "Showdown:" line
    ("Mario (UTG) [Ac Ah]"), and the player-zone frame is saved to `vision_data/showdown/` (3 a seat and
    hand, gitignored) with the reading in its name. A seat's cards are **trusted** (`ShowdownRead.trusted`)
    only with `SHOWDOWN_MIN_READS` 3 readings of which 75% agree, and none of them a card another seat, your
    hand or the board has (`_clashing_seats`); only those are shown in the box and given to the belief memory
    as a shown hand with the board (`memory_hand_from_actions(shown_cards=, board=)`, `SpotFrame._shown_hands`:
    the others stay "not shown", a muck, which HandHQ's training data has). The vote overruling a reading, a
    clash and a face-up seat unreadable 4 readings in a row go to `vision_data/suspect/` (`showdown-...`).
    **Measured on 39 frames of `vision_data/showdown/`, read by eye** (the seat's box is laid out
    differently: its cards sit left or right in it): 38 read right, none wrong, 1 refused (a "VINNER"
    banner over the cards). Three fixes came out of it: a white fleck above the rank (11 px) was the topmost
    blob and read as a 9 at 0.17 (`MIN_RANK_HEIGHT_SHARE`: the rank is at least 40% of the tallest blob on
    its side, in `rank_glyph_box`, hero's too); the fixed cut at 0.47 falls inside the right rank when
    the cards sit further left, and leaves a sliver that matches some glyph at 0.7, so
    `CardRecognizer.recognize_shown_hand` reads the hand with the fixed cut and with one found from the two
    rank glyphs (`find_hand_cut`) and keeps the reading whose weakest card scores higher; a CHECK / CHIAMA
    / ALL-IN pill over the cards is the covered match above. Still few hands (13), all in one
    session: keep adding frames before trusting 0.7 as the line.
- **The action to take is drawn, and bold, on the advice panel's first line**, alone and
  in capitals ("FOLD", "RAISE A 6 BB"; `.upper()`, `_sampled_action`): one bin of the best-rated model drawn by its
  probabilities, as it would play at a table, not its likeliest one. **Drawn once per
  decision** (key: model, hole cards, board, script, your seat) -- the advice is rewritten
  at every 0.5 s reading, and a new draw each time flickered between actions. The models'
  lines follow, unbolded: one line a model (its likeliest action), every option only for
  the first. The panel is `ADVICE_LINES` (12) high at the bottom of the side column; the
  list of actions takes the rest, with a scrollbar, and scrolls to its last line at
  every rewrite (`_write_log`). It keeps the last `KEPT_HANDS` (30) hands read off the screen
  above the current one, each closed by `HAND_SEPARATOR` (archived at the hand boundary,
  `_archive_hand_log`, where the statistics are recorded). A heading opens each street after
  the preflop ("FLOP: Ks 8d 3h", `_street_heading`), the street read off the engine's own
  records of the replayed hand (`SpotState.records` past the forced ones, one per `taken`).
- **The bold line** (`_write(bold_lines=)`).
  Two Tk traps made it show plain for a long time while the test (tag ranges only) passed:
  `tkfont.Font(font=..., weight="bold")` copies the font and *ignores* `weight`, and a `Font`
  deletes its Tk font when the Python object is collected. The bold font is built then
  `configure`d, and kept on the widget; the test checks the tag's font exists and is bold.
  Every option is written as the action it is in this hand ("check", "bet 2,25 BB",
  "raise a 6 BB", from `describe_action` of the bin's action), never the bin's generic
  name ("check/call", "50% pot"), which does not say check or call, bet or raise. When
  the screen shows a bet in front of someone that the rebuilt hand does not have
  (`_bets_not_rebuilt`, against the last `TableView`), the status line warns that the
  advice is for a different hand: a missing bet turns a call into a check and a raise
  into a bet.
  The models are named there by their place in the global ranking, "#1", "#2", ...
  (`_model_ranks`, from the discovery order, so a model that failed to load does not
  renumber the rest), not by their labels.
- **Each seat's bet is drawn on the felt** (`_show_bets`): a dark chip with the amount
  in BB on the rail, in the direction of the chair (`_bet_position`, `BET_RADIUS`),
  hidden when the seat has nothing in front this street.
- **No default stack field**: a chair starts at `DEFAULT_STACK_BB` (100) and its own
  "inizio BB" field is what counts; with screen reading on, the stacks come from the
  screen.
- **Cards are drawn on a `tk.Canvas`, not image files** (`gui/cards_canvas.py`):
  a plain rectangle plus rank/suit text (Unicode ♠♥♦♣, red for hearts/
  diamonds, black for spades/clubs) for a face-up card, a solid-fill
  rectangle for a face-down back, and a dashed outline for an undealt slot.
  No Pillow/image-asset dependency needed for this. The human's own hole
  cards are drawn full-size above the seat grid; still-live opponents show
  small face-down backs next to their seat box (folded/busted/self show an
  empty slot there instead).

## Vision (`vision/`)

Goal: fill the spot screen (dealer, your cards, the board, the opponents' actions)
from the poker client on screen. Each reader below is built from labelled crops
collected in the vision screen; the accuracies quoted are against the crops in
`vision_data/` and hold only for the client's current look.

- **`regions.py`** (pure Python): `Region(left, top, width, height)` in pixels of
  the virtual desktop — the numbers `mss` uses, so they can be negative on a
  multi-monitor setup — and `RegionConfig`, saved atomically to
  `vision_data/regions.json` (`HOLE_CARDS`, `BOARD`; outside `checkpoints/` on purpose, next to the crops). A missing or corrupt
  file, or one bad entry in it, is "no region", never an error.
- **`capture.py`**: `list_monitors`, `grab_monitor`, `grab_region` (a BGR `numpy`
  frame, what OpenCV expects), `frame_to_png_bytes`/`save_png` (through
  `mss.tools`, **no Pillow**). `mss`/`numpy` are imported inside the functions and
  a missing extra raises `VisionUnavailable`, so the GUI opens without it. Works
  with both `mss.MSS` (new) and `mss.mss` (old, deprecated in 10.x).
- **`selector.py`**: `select_region(parent)` hides pokerlab's own window,
  photographs the monitor and shows it dimmed full screen; drag a rectangle,
  Return confirms, Esc cancels. **Tk coordinates and screenshot pixels are not
  assumed equal** (on a scaled Windows display they differ by the scale factor):
  `scale_to_pixels` converts by comparing the canvas with the picture. The
  picture goes to Tk as a PNG through `PhotoImage(data=...)`. A click without a
  drag is not a selection and leaves the overlay open.
  **It must always be closable.** The overlay is override-redirect, some Linux
  window managers give such a window no keyboard focus, and `focus_force`
  before the window is mapped does nothing — so Return and Esc could be ignored
  on a full-screen window holding the mouse. `present()` therefore waits
  for the window to be mapped (with a time limit; **never `wait_visibility`**, which
  blocks forever if it never maps), then grabs and focuses it; there are also
  on-screen Conferma/Annulla buttons, double-click to confirm, right-click to
  cancel, and a 180 s self-cancel.
- **The vision screen is compact and scrolls.** It carries no instructions, for
  space. The sections sit in a canvas (`VisionFrame.body`) under a fixed title
  bar and scroll with the wheel anywhere over them: the wheel is bound with
  `bind_all` because the event goes to the widget under the pointer (a button,
  a label), `_on_wheel` ignores events outside this screen or from a popup,
  and `destroy` unbinds so no other screen inherits it. Both wheel families
  are bound, each to its own direction (`<MouseWheel>` delta, X11
  `<Button-4/5>`).
- **In the GUI: a screen of its own** (`gui/vision_view.py::VisionFrame`, the
  "Collect vision data" button on the main menu, next to "Chiedi ai modelli"),
  so collecting examples does not crowd the table; `vision_view` reuses
  `CardPicker`/`place_near_pointer` from `spot_view`, never the other way
  pass. Tests in `tests/unit/test_gui_vision.py`. Its buttons: "Zona mie
  carte", "Zona board", "Anteprima" (shows what is captured now) and "Salva
  carte" / "Salva board" (one zone each, so a crop of the cards does not need a
  board zone set) — the examples the recognition is built from.
- **Dealer button: zones and examples.** The "Dealer (6
  giocatori)" section sets one zone per seat (`regions.dealer_region_name`,
  `dealer_6_<seat>` in `regions.json`; seat 0 is you at the bottom, then
  clockwise on screen from your left, the spot screen's chair order; 6-max and
  8-max, and 3-max, each with zones of its own, chosen by a "Tavolo" switch on both screens;
  `regions.DEFAULT_TABLE_SIZE` 6 is where they open). "Salva dealer" captures every zone set and
  opens `DealerLabeler`: all crops side by side, each "Presente"/"Non presente",
  at most one present (none is fine, between hands). On "Conferma" *every* crop
  is written -- the absent ones are examples too -- to **`vision_data/dealer/`**
  with a `{"zone", "dealer": bool}` label (`labels.save_dealer_label`), a folder
  and a label shape of its own so neither dataset is mistaken for the other.
  Card actions ("Salva carte/board") capture only the card
  zones, never the dealer ones that share the regions file.
- **Player seats: zones and examples.** The "Giocatori (6
  giocatori)" section sets one zone per seat around the player box (avatar,
  name, stack; `regions.player_region_name`, `player_6_<seat>`, same numbering
  as the dealer, seat 0 = you included since you can fold too). "Salva
  giocatori" opens a `SeatLabeler` with one state per seat
  (`labels.SEAT_STATES`): `in_gioco`, `fuori` (folded, or just joined and
  waiting), `sit_out` (seated but sitting out) and
  `libero` (empty seat); every crop is written on Conferma to
  **`vision_data/players/`** with `{"zone", "state"}`
  (`labels.save_player_label`). Each seat starts from the state it was given
  last time (`VisionFrame.last_seat_states`), since between captures only a
  seat or two changes; the very first capture starts blank and Conferma waits
  until every seat has a state.
  - **Recognition: `vision/seats.py`, colour rules plus one template**
    (`python -m pokerlab.vision.seats` lists every crop where rule and label
    disagree -- the place to find a mislabelled example). Measured on the
    labelled crops: an opponent in the hand shows pink-magenta card backs (share up to 0.59, 0
    for every other state; threshold 0.10); seat 0 in the hand is read from the
    white of *your* face-up cards (0.08-0.09 live, 0.00-0.02 folded and dimmed;
    threshold 0.05 -- not their colours, which a hand of two black spades
    lacks); an empty seat shows a green chair outline (0.026, 0 otherwise);
    sit-out is the grey "SIT OUT" pill, matched by shape against the lettering
    of labelled sit-out crops (`sit_out_templates`), so that one state needs an
    example; anything else is "fuori". Caveat: the two sit-out examples are the same seat, near-identical, so the
    template's reach to other seats is unverified (others score <= 0.26
    against a 0.6 threshold).
  - **Reactions** (`labels.SEAT_REACTION` "reazione", a fifth state in the labeller): an
    animated emoji a player sends covers the box -- cards and avatar -- so read as
    itself it made a player in the hand look out (a fold, the rebuild stuck) or the
    hero folded. `seats.read_seat` checks it first: an orange share >= `REACTION_SHARE`
    (0.20; the orange face 0.35, every other crop <= 0.07), or a thumbnail within
    `REACTION_MATCH` (20; the three labelled -- orange face, donkey, fish -- are >= 37.7 from any other crop) of a crop
    labelled "reazione", any zone. `screen_reader.keep_through_reactions` gives the
    seat the state it was last read in ("fuori" if never read), and the status line
    says so. Label every new reaction as it shows up: only the orange is a rule.
  - **Face-up cards of an opponent (a showdown) are "in gioco"**: white >=
    `OPPONENT_WHITE_IN_HAND` (0.05; 0.109 measured, out <= 0.023). Green clubs used to
    read as an empty chair: the chair is a thin outline (0.027-0.033), so a green share
    above `CHAIR_MAX` (0.08) is not one.
  - **An empty seat at the 8-max client is bare table**, no chair outline, so the
    player zone recognises it only from labelled empty crops *of that zone*; where there
    are none it read "fuori", the newcomer inherited the statistics of the one who left
    and the seat was dealt in folding every hand. `screen_reader.empty_by_stack`: an
    opponent read "fuori" with nothing written in their stack zone (read 0) is
    `libero` -- a seated player always has a stack written. Unreadable (missing) changes
    nothing; your seat never.
  - **Wired into the spot screen's 0.5 s scan** (`ScreenReader._read_seats`,
    `ScreenReading.seats`). Seated = every seat but `libero`/`sit_out`
    (`screen_reader.seated_seats`): a folded player is still at the table, and
    one picture cannot tell "out, folded" from "out, waiting to join", so a
    newcomer is seated until the next hand. **Seating is applied only at a new
    hand** (button moved, new hole cards) or on the first reading -- mid-hand
    it would wipe the actions being typed every time someone stood up -- and
    only on the chairs mapped to client seats. **Folds show at once**:
    `_mark_seat_states` tags a seated player read `fuori`/`sit_out`/`libero`
    ("fold", "sit-out", "uscito"; grey border and a dark box, `SEAT_MARKS`, `_paint_box`,
    which also darkens every seat that folded in the rebuilt hand); the FOLD itself goes
    into the actions when their turn comes (`action_sync`, `TableView.out`). A
    player who vanishes mid-hand (the seat read `libero`: left, disconnected) is
    one of them -- without it the rebuild waited on them for ever. The button is
    put back on its chair if seating moved it.
  - **One screen grab per reading** (`capture.grab_regions`: the bounding
    rectangle of every zone, captured once and cut up). Fourteen
    `grab_region`s -- 2 card zones, 6 dealer, 6 player -- took 233 ms on the Tk
    thread on every reading, a visible stutter; one grab takes ~60 ms.
  - **Dealer and player zones are separate and read separately**: the button
    only in `dealer_*` zones, the seat state only in `player_*` zones. The two
    sections' buttons read "Gettone N" / "Giocatore N" so they are not confused,
    the selector overlay names the zone being set (`select_region(label=...)`),
    and a dealer zone with a side over
    `regions.DEALER_ZONE_MAX_SIDE` (80) is flagged in the vision screen and
    **skipped by `ScreenReader`**, since a player box contains a gold stack
    chip that the dealer rule would take for the button.
  - `SeatLabeler` is the one labelling window for per-seat states;
    `DealerLabeler` is it with "Presente"/"Non presente" and an
    at-most-one-present check.
- **Bets and pot: zones and examples.** The "Puntate e
  piatto (6 giocatori)" section sets a `pot` zone and one `bet_6_<seat>` per
  seat (`regions.POT`, `regions.bet_region_name`), round where the number is
  written. "Salva puntate" opens `AmountLabeler`: the crops side by side, pot
  first, each with a text field for the amount **exactly as written on screen**
  -- separators and K/M suffixes kept, "" for nothing shown -- because how the
  client writes numbers is what a reader has to learn (`labels.AMOUNT_PATTERN`
  allows digits, `.`/`,` and an optional K/M). Written on Conferma to
  **`vision_data/amounts/`** as `{"zone", "text"}` (`labels.save_amount_label`).
- **Reading them: `vision/amounts.py`** (`python -m pokerlab.vision.amounts`,
  leave-one-out). The client writes the amount in big blinds, white on a dark
  pill, **always followed by "BB"**, decimals with a **comma** ("18,5 BB");
  labels hold the number only. White blobs left to right; the last two are the
  "BB" (a reading not ending in two B-height blobs is not trusted); a blob under
  `COMMA_MAX_HEIGHT` of the digit height is the comma; each other blob is a
  digit, 1-NN by normalised correlation (`recognize.normalise_glyph`). A zone
  with no blob as tall as a digit (`DIGIT_MIN_HEIGHT`) is "no amount" -- chips
  lying there have white stripes, 3-5 px against ~18.
  - **Two-stage digit match.** The card ranks are the same typeface, but pooled
    with the bets' digits they can out-match the right answer, so: the bets'
    own digits first, and only when their best match is below `OWN_SURE` 0.8
    the card ranks alone -- and only for digits the bets have no example of. That
    covers digits 2-9 never seen in a bet; 0 and 1 have no card source (a ten
    is one merged glyph). The restriction is because a pot "0,7" whose 0 matched
    the bets' zeros at 0.79 was sent to the cards, which have no 0, and read "9,7".
  - **Loops decide 3 vs 8** (`glyph_holes`, applied in `_Matcher`): candidates
    are restricted to examples with the same number of closed loops -- 8 has
    two; 0, 4, 6, 9 one; 1, 2, 3, 5, 7 none, measured identical for every
    example in the bets *and* the card ranks. Correlation alone is a coin toss
    between them (same right half). A ±1 px shift-tolerant match tied them
    exactly and grey-level glyphs halved the margin on every other digit, so
    both were rejected. If no example shares
    the loop count (a stray mark broke a loop) all are considered again.
  - The vision screen's amounts "Anteprima" captions each zone with its reading.
- **Stacks: zones, examples, a reader awaiting its first crops.** The "Stack (6
  giocatori)" section sets `stack_6_<seat>` zones (`regions.stack_region_name`)
  and labels crops like the amounts (`AmountLabeler`, `labels.STACKS_DIR` =
  `vision_data/stacks/`, same `{"zone", "text"}` shape). **The stacks are
  written in yellow**, so `amounts.text_mask` picks the
  lettering's colour by zone -- `yellow_mask` for `stack_*`, white otherwise --
  and then everything is shared: digits are compared as black-and-white
  shapes, so white bet digits and yellow stack digits lend each other examples
  (`build_reader` is fed both folders; `python -m pokerlab.vision.amounts`
  checks both). The yellow band (`YELLOW_HUE` 15-40, S > 80, V > 140) isolates
  the lettering, and a stack is written "103,5 BB" like a bet
  (`STACK_SUFFIX_BLOBS` = 2). Evaluate the two folders *together*: run on
  `vision_data/stacks` alone, a digit with a single example has none left once
  it is excluded, which is an artefact of the check, not of the app, which pools
  both. Live, a full reading with stacks takes ~76 ms.
  - The spot screen sets each seated player's stack **at a new hand only**,
    with the seating (`SpotFrame._apply_stacks`): the stack shown plus the
    chips already in front (the blinds, preflop). Never mid-hand: the chair's
    field (now labelled "inizio BB") is the hand's *starting* stack, and the
    engine takes every bet off it itself, so rewriting it after a bet would
    take that bet off twice. Stacks are still *read* every 0.5 s, for a
    check: each chair shows "resta X BB" -- what the engine leaves it -- and
    "≠ schermo Y BB" when the stack read now differs (`_screen_stacks`,
    redrawn whenever it moves), which is how a missed or misread action shows.
- **The spot screen rebuilds the actions from the screen** (rather than a
  show-and-compare mode): `gui/action_sync.py`, pure Python over
  `gui/spot.py`, run on every 0.5 s reading after cards/seats/dealer are applied
  (`SpotFrame._sync_actions`). `ScreenReader` now also reads every bet zone and
  the pot, in big blinds (`ScreenReading.bets`/`.pot`); the spot converts them
  to chips with its own big blind.
  - **States, not events.** Several players can act between two readings, so
    nothing tries to *see* an action: while the engine's player to act can be
    proven to have acted already, that action is appended and the engine asked
    again; the first seat with no proof stops it until the next reading. Proof:
    out of the hand -> FOLD (after first matching chips already put in);
    chips in front above the engine's -> CALL / BET / RAISE to that amount /
    ALL_IN; the board further on than the engine's street -> the street closed,
    so CALL facing a bet, CHECK otherwise; someone due *after* this seat has
    acted -> with chips unchanged it can only have been a CHECK. An action the
    engine refuses, or an amount it cannot make, stops it without inventing.
  - **Your countdown bar proves the checks.** A check leaves nothing on the
    table, so a pass of checks would be discovered only when the next card
    came. The vision screen's "Mio turno (barra del tempo)" section collects a
    `turn_timer` zone with "Presente"/"Non presente" crops
    (`vision_data/turn/`, `labels.save_turn_label`); `vision/turn.py` reads it
    with a **fixed colour rule**: the bar is bright green on a dark track, tens
    of per cent saturated-and-bright pixels with it and exactly 0 % without, so
    `PRESENT_SHARE` is 1 % -- low enough for a bar nearly spent -- and *any* hue
    counts, since countdown bars commonly turn yellow then red. Needs no
    examples (`python -m pokerlab.vision.turn` checks it on the labelled ones). `ScreenReading.my_turn` feeds
    `TableView.my_turn`: while it is up and the engine still waits on a seat
    before yours, that seat acted -- a CHECK with chips unchanged, a FOLD if
    out; facing a bet with nothing changed it is still not guessed. **Your own check
    the same way**: when the engine waits on you and your bar, seen for that decision
    (`SpotFrame._my_turn_mark`, `TableView.my_turn_seen`), is gone with nothing in front
    of you, nothing to call **and your stack unchanged**, you checked (the client takes the
    chips off the stack a moment before it draws them in front: without that guard a bet
    became a check and the hand was lost; the inferred checks of the others have the same
    guard) -- before this the screen waited on you
    until someone after you acted or the next card came. The bar has to have been seen:
    a bar the client has not drawn yet would otherwise read as a check never made.
    **A bar up means "you are deciding" only on the engine's street**: with the board
    further on it is your turn on the next street, and the decision the engine waits on
    was made -- CALL if you are still in (your cards say so better than your stack),
    FOLD if out, CHECK with nothing to call. Heads-up, a call that closes the street
    brings the card and your turn back at once, the bar never goes, and the screen
    used to wait on that call for ever.
  - **No "Chiedi ai modelli" button inside the spot screen**: the models answer by themselves whenever it is your turn
    with both cards known. The main menu's "Chiedi ai modelli (spot)" button,
    which opens the screen, stays.
  - **The client's pot excludes the current bets** (it reads empty preflop with
    the blinds still in front). So the check
    `_pot_check` compares pot + bets in front with the engine's pot and prints
    "ATTENZIONE piatto" on a mismatch -- which is how a reconstruction gone
    wrong shows.
  - **A screen behind the engine is no evidence**: the action that closes a street moves
    the engine to the next one at once, while the client keeps the chips in front until
    it deals the card. Until then the chips belong to the street just closed, and the
    rebuild waits ("attendo la carta"). Read as the new street's, the big blind's call
    that closed the preflop came back as a flop bet and call, over and over, and the
    hand was lost from there -- it looked like the tracking stopped once you folded.
  - **The stacks are evidence too** (`TableView.stacks`, chips behind, read every
    0.5 s): a bet seen in front always wins, but when the table cannot show the chips
    -- swept into the pot as the next card came, or a bet zone not read -- the drop in
    a player's stack is what they put in (`_street_chips`), and a new card with a stack
    that never moved is a check (nothing to call) or a fold (facing a bet) -- **unless
    the player still has cards in front** (`TableView.in_hand`, seats read `in_gioco`):
    then facing a bet they called, whatever the stack. The client updates a stack a
    moment after the card, and a call swept into the pot used to become a fold that
    ended the hand. One street
    ahead the chips in front on the new street are taken off the drop; two or more
    ahead it cannot be split and only "nothing at all" is used. Only chairs whose
    starting stack this hand came from the screen (`SpotFrame._stacks_from_screen`):
    against a default 100 BB, a stack read later would "drop" by a bet nobody made. A
    stack read as 0 is not used (empty zone or all-in). Amounts within half of the
    0,1 BB the screen writes count as equal (`TableView.tolerance`).
  - **A showdown closes the betting** (`TableView.shown`, from `SeatReading.face_up`: an
    opponent in the hand with *no magenta card back* -- white does not tell face up from face
    down, both have it). **Only with the whole board out** (`SpotFrame._table_view`): at the 3-seat client
    the card backs are not magenta, cards held face down read as face up, and taken as a
    showdown every hand became calls and checks the moment it was dealt (the engine on the
    flop, the bets in front never drawn). The log line carries `shown=`. Read like a new card: whoever still holds cards called what it faced
    or checked, whoever is out folded. On the river no card comes and a call goes straight into
    the pot, so before this the rebuild waited on it for ever; a river call with the cards
    mucked is read off the stack drop (facing a bet, nothing in front, stack down). The actions
    box then ends with "Showdown: X e Y" (everyone the rebuilt hand still has in).
  - **At the next deal the last hand is completed from the stacks** (`SpotFrame._complete_hand`,
    `TableView.hand_over`, before it is recorded and archived): the end of a hand is where the
    rebuild falls short -- on the river no card proves a call, and a player who mucks reads
    "out" like one who folded. Each pending decision is read off that player's stack in the
    last picture of the hand: up (won the pot: called, or checked), down (called or bet that
    much), unchanged (folded facing a bet, checked otherwise). Only the stack: no stack read,
    nothing guessed, and the rebuild stops there. The actions box adds "(fine mano dedotta
    dagli stack)". **Never past the board the last picture showed**: an unchanged stack proves
    no check on a street whose cards that picture did not have (`next_action`, `needed`), so a
    hand that ended -- or a screen that jumped to the next deal -- before the flop is not
    completed as nine checks on flop, turn and river (it was: a limped pot, "nothing had
    happened", came out as a full hand of checks and was recorded in the statistics and the
    memory). A board not read at all (`board_cards` None) keeps the old behaviour.
  - **A wrong FOLD or ALL_IN is taken back** (`SpotFrame._heal_script`, before every
    rebuild): one the screen contradicts for `HEAL_READINGS` (3) readings in a row --
    the player still holding cards (`in_hand`), still chips behind -- goes, with all
    that came after it, and `action_sync` rebuilds from there. **Never an ALL_IN once the
    rebuilt hand is over**: the pot is paid, a winning shover has chips again, and taking it
    back recorded the hand without the shove (a VPIP of 0). Before, nothing scripted
    was ever undone: one fold from a misread frame ended the rebuilt hand while the real
    one went on, nobody lit up, your turn was not seen, until the next deal. A rebuilt
    hand that is over now says "mano conclusa" on the status line instead of nothing.
  - **Every reading that changed something is logged** while the screen is read
    (`_log_reading`, `hand_histories/spot_screen.log`, gitignored, rolled to `.log.1` at
    5 MB): what was read, the script, where the rebuild stands and its note. The place
    to look when the rebuild gets stuck.
  - **Limits, by construction**: a raise swept into the pot before any reading
    saw it is visible only through the stacks (above); the hero's own action is
    taken the same way, from the screen.
    Manual edits are overridden by the screen on the next reading, since the
    screen is the source of truth. Tests: `tests/unit/test_gui_action_sync.py`
    and the spot-frame test in `test_gui_screen_reader.py`.
- **Dealer recognition: `vision/dealer.py`, a fixed colour rule.** The button
  is a gold disc with a "D" on green felt: share of gold pixels (HSV H 15-35,
  S >= 100, V >= 120) >= `PRESENT_FRACTION` 0.20. On the labelled crops
  present reads well above that and absent exactly 0 % (felt H 67-70); the rule
  needs no "present" example.
  `find_dealer` takes the most gold zone and flags `ambiguous` if several pass.
  `python -m pokerlab.vision.dealer` checks it on `vision_data/dealer/`. Shown
  in the vision screen's dealer "Anteprima" (gold share per seat).
- **The spot screen reads the dealer in the same 0.5 s scan** (`ScreenReader`
  `._read_dealer`, `ScreenReading.dealer` = client seat). Client seats map to
  the spot's 8 chairs by nearest angle (`spot_table.CLIENT_SEAT_CHAIRS`: 8-max seat k
  is chair k; 6-max is 0,1,3,4,5,7, each 15 degrees off its chair but seat 3, straight
  across, on chair 4; 3-max is 0,3,5, the other two in the top corners -- assumed, not
  measured on the client). A move puts the button on that chair, **seating a player there if it
  was empty** (the button is always in front of someone), and clears the
  actions (a new hand) -- unless the screen reads that seat empty (`libero`): its
  player has gone (a dead button), nobody is seated for it and the button passes to
  the player before (`TableLayout.previous_occupied`), which keeps the blinds on the
  same two players. `TableLayout.remove` does the same when the dealer's chair is
  emptied (it used to hand the button to you). A dealer who vanishes mid-hand stays
  seated, folded, until the next hand: moving the button mid-hand would change the
  blinds of a hand already rebuilt. Compared with the *last seat it was seen on*
  (`_last_dealer`), so the button vanishing between hands and reappearing on
  the same seat is not a move, and a manual dealer correction sticks. An
  ambiguous reading is not applied. The dealer is read even when no card crop
  exists yet, since its rule needs no examples.
- **A crop is written only together with its label, on "Conferma"**
  (`vision_view.py::CropLabeler`, one window per captured zone, in turn). The
  capture is held in memory; the window shows it and the visible cards are
  chosen with the same `CardPicker` buttons, **left to right as on screen**, the
  slots filling in order so a label has no gaps. Conferma stays disabled until
  the count is valid: hole cards 0 or 2, board 0/3/4/5 (`VALID_COUNTS`). The
  "Nessuna carta visibile" tick is a real example (folded, street not dealt) and
  is confirmed the same way; "Annulla" writes nothing. Output goes to
  **`vision_data/crops/`** (`labels.CROPS_DIR`), deliberately *outside*
  `checkpoints/`: `<zone>-<timestamp>.png` plus a same-named JSON
  (`vision/labels.py`, pure Python: `{"zone", "cards": ["Th", "2c", ...]}`).
- **The client runs on the user's Windows PC**, where pokerlab's GUI also has to
  run. Keep pokerlab's own window off the captured zones. Not verified on Windows;
  capture and the preview/save path were checked on Linux/X11.
- **Card recognition: `vision/recognize.py`, pattern matching, no network.**
  `python -m pokerlab.vision.recognize` scores it on `vision_data/crops/` by
  leave-one-image-out (each crop read by a recogniser built from all the others);
  `--image <png>` reads one crop. The client uses a **four-colour deck**
  (spades dark grey, hearts red, diamonds blue, clubs green) on a fixed layout:
  - **Slices**: board 5 equal fifths; hand **not** halved but cut at 0.47
    (`SLOT_EDGES`). The right hole card overlaps the left and its rank starts at
    ~83/170 px, so an exact half would leave a 2-px sliver in the left slice that
    is read as its rank.
  - **Empty slot**: white-pixel share below 0.06 (empty slots sit well below it,
    cards well above). The board stops at its first gap; a hand is 2 cards or none.
  - **Rank**: topmost white blob *starting in the left 40% of the slice*, plus
    blobs touching it on the same row (a ten's two digits), padded square to
    32x32 and matched by normalised correlation, 1-NN over every labelled glyph
    (left, right and board pooled -- the slight rotations are covered by
    examples, not modelled). The left-40% and touching rules come from a client
    animation (a player's reaction) drawn white over a 9h, higher than the rank,
    which the looser "whole row" rule merged into a ten.
  - **Suit**: the card's background colour by a **fixed rule** (`SUIT_RULES`): spades
    black, diamonds blue, clubs bright green, hearts red; the symbols on top are
    white. Read as the median non-white colour around the rank glyph. Measured
    bands (HSV): spades S<=38 V 57-64, hearts H 3-4, clubs H 59-60 S ~200,
    diamonds H 106-108; the felt sits at H 66-90 S 45-165, so clubs are told
    from it by hue *and* saturation. The rule's bands are much wider than
    measured and still do not overlap. A colour matching none reads as suit "?".
    Rank and suit are matched **separately**, so a card never collected whole is
    still read, and a suit needs no examples at all. (Closest rank confusions:
    5 vs 6, 3 vs 8.)
  - **No test section in the vision screen**: readings are checked in the spot
    screen, which reads every zone every 0.5 s. There is an **"Anteprima" per
    section** (`_preview` card zones only,
    `_preview_dealer`, `_preview_players`, all through `_show_preview`), which
    shows that section's zones side by side as captured now, captioned with the
    quick reading (gold share for the button, the seat state for a player).
  - **The spot screen reads the screen by itself every 0.5 s** (`SCREEN_POLL_MS`;
    no button): `gui/screen_reader.py` (no Tk) captures both zones and
    recognises them; `SpotFrame.apply_reading` puts them into the spot. A
    reading costs tens of ms (more the first, which builds the recogniser), so
    it runs on the Tk thread with no worker. Rules, each tested:
    - **Applied only when the *screen* changed** (`diff_reading` compares with
      the previous reading, not with the spot), so a manual correction sticks
      until the client shows something else.
    - **Different hole cards = new hand: the actions are cleared** (they belonged
      to the last hand); seats, stacks and dealer stay. Recognised across a fold
      (cards, none, other cards), and the same cards returning after a flicker
      are not a new hand (`last_hand`). **Nor are cards sharing one with the last
      hand**: a card misread for a reading or two (Q read as 10) changed the pair and
      changed it back, each change a "deal", and the statistics jumped by several
      hands. Two real deals share a card ~1 time in 13; the button moving still
      marks those.
    - **Doubtful readings are not applied**: a suit "?", a card read in both hand
      and board, a board of 1-2 cards (the flop mid-animation). The line under
      the situation shows the reading, the time and any such problem.
    - The recogniser is rebuilt when the number of crops changes, and the zones
      are re-read every tick, so both can be updated from the vision screen
      without reopening this one. A missing vision extra stops the polling.
    - `SpotFrame(read_screen=...)` defaults to **off**; only `app.show_spot`
      turns it on. Tests must leave it off (`show_spot(read_screen=False)`), or
      they photograph whatever screen they happen to run on.

## Configuration file (`config.toml`, `pokerlab/config.py`)

One file of overrides for the fleet's parameters, in the project root (the NFS
export, so every machine reads the same one). The `DEFAULT_*` constants and their long comments stay exactly where they are as
the **defaults**; the file only overrides, and an absent key means the default.

- **Precedence: flag > `config.toml` > default in the code.** Implemented as
  `parser.set_defaults(...)` before `parse_args`, so argparse itself makes the flag
  win. **Five programs read it**: `poker-train`, `poker-loop`, `poker-elo`
  (`population_arena`), `benchmark_arena` and `poker-dashboard`. Each has a
  `build_parser()` and starts through `config.parse_with_config` (the three small
  ones through `config.resolve_cli`, which also handles the error exit and
  `--print-config`). Adding a sixth is `add_config_arguments` + `resolve_cli` + an
  entry in `rl/siblings.py`.
  - **One key, one meaning, in every program.** The file is a single flat namespace,
    so a name cannot mean two things. That is why the arenas call things what
    `poker-train` calls them (`--global-sample`, `--global-sessions`,
    `--global-lock-seconds`, `--global-trigger-size`,
    `--global-eliminate-fraction`, `--global-protect-percentile`, `--k-schedule`) and
    **not** `--sample`/`--hands`/..., where `--hands` is hands per training iteration
    in `poker-train` and the length of a session in an arena. What is specific to a
    tool has its own prefix: `arena_min_sessions`, `arena_max_sessions`,
    `arena_tolerance`, `arena_window`, `arena_checkpoint_sessions`, `elo_sessions`,
    `dashboard_port`, `dashboard_refresh`. `iterations` is shared with
    the dashboard on purpose: it scales every progress bar, and has to equal the
    loop's. Pinned by
    `test_a_key_shared_with_an_arena_or_the_dashboard_means_the_same_everywhere`
    (same type and default in every parser that owns the name).
  - **The torch-free ones read the file `lenient`ly.** `poker-elo`, `benchmark_arena`
    and the dashboard must not import torch (`rl/siblings.py::TORCH_FREE`), and
    `poker-train`'s parser lives in a module that does, so they see only each other
    and *skip* a key nobody they can see knows, instead of refusing it. The typo is
    still caught, by the first `poker-train`/`poker-loop` that reads the file, which
    see everyone. Pinned by
    `test_the_torch_free_clis_read_the_shipped_config_without_importing_torch`.
  - **Not adopted, on purpose: `global_arena`'s shard entry point.** A shard is a
    subprocess that `play_sharded` launches with every value it needs as an explicit
    flag, so the file already governs it through its parent; it is the same argument
    as "Workers never read the file" below.
  - **Per-invocation switches stay flags**: `--dry-run`, `--restore`,
    `--host` and above all `--prune` (`config.LOCAL_ONLY`): a shared file must not be
    able to turn on deletion of checkpoints for the whole fleet.
  - **What the file now governs on the arenas is the rating scale**: `k_schedule`
    and `session_hands` (the session length the Elo scale is defined by) apply
    to `poker-elo` and `benchmark_arena` exactly as they do to a training run, so a
    change is a change of scale for everyone: do it with a fleet reset.
- **A machine can have a file of its own**, `config.<machine>.toml` beside the shared one
  (`config.zebele.toml` next to `config.toml`; `config.machine_name`, `override_path`, read in
  `parse_with_config`). Same keys, same checks (an unknown key, a wrong type or a per-machine key such as
  a path or `machine` is refused in it too), and **only the keys it names replace the shared file's**:
  precedence is flag > the machine's file > `config.toml` > the code's default. The machine is
  `--machine` when the command line has it (`run.sh` always passes it) and this host's short name
  otherwise, so `poker-elo` and `benchmark_arena` run on a host pick up its file as well. No file for
  a machine means the shared one alone; `--config ""` reads neither. `--print-config` marks each key
  with the file that set it, and the startup line says `config: config.toml + config.zebele.toml`.
  The supervisor re-reads both every generation like the shared file, and workers get the resolved
  values as flags as before, so a per-machine **network shape** is the whole of a machine's change:
  its workers start from scratch until the store holds a model of that shape (parents are chosen
  among the worker's own network), and its models are judged among the best of *their* shape.
  Everything fleet-defining (`k_schedule`, `session_hands`, `table_weights`, the anchors) should
  stay in the shared file, since the ratings mean the same thing only if every machine plays them
  the same way.
- **TOML, not a `.py`, deliberately**: a supervisor re-reads it every generation for
  weeks, and a data file cannot run inside a live process. Stdlib `tomllib`.
- **A key is the long flag name with underscores**; `[sections]` are decoration (keys are
  flattened, a name may appear once). Values are type-checked against the flag they
  stand for (`hands = 1.5` is an error; `lr = 1` is fine).
- **Strict on purpose.** A key no CLI knows is an error with a "did you mean" (a typo
  that silently did nothing is the failure to prevent). A key the *other* CLI owns is
  accepted and left alone (`siblings=`), since the file is shared. **Per-machine
  keys are rejected** (`config.LOCAL_ONLY` plus every `Path`-typed flag: machine,
  workers, device, seeds, every directory): the file is fleet-wide and those are not.
  They stay flags, and `run.sh` derives them.
- **The sweep's axes in the file are the *starting point*, not decoration.** `lr`,
  `hands`, ... under `[starting-point]` are read by `poker-loop` as the settings a
  worker with no parent starts from (each then multiplied by 0.8/1.0/1.2, like any
  other worker's); workers that inherit start from their parent's and never read
  them. A hand-run `poker-train` uses them as they are. `config.ignore` and the
  "ignorato" line are gone with the one thing that used them.
- **Re-read every generation** (`loop.refresh_args`, called at the top of each
  generation in `run_loop`, given `reload=` by `main`). A file that cannot be read
  (half saved, a typo) prints `config: ...; tengo i valori precedenti` and the loop
  carries on unchanged; a change prints `config riletto, cambiato: key: a -> b`. At
  startup, by contrast, a bad file is a hard exit (code 2). Save the file in one go
  (write elsewhere, rename), not in place on the shared volume. `GameConfig` is
  rebuilt per generation for the same reason.
- **Two settings are *text*, not numbers: `k_schedule` and `parent_tiers`.** Both are
  strings (`"0:16, 20:11, ..."`, `"10, 100, 1000, all"`) so the flag, the file, the
  worker's command line and the `settings` recorded in a model are one
  representation. Their argparse `type=` (`pool_registry.k_schedule_text`,
  `training_pool.parent_tiers_text`) validates and returns the canonical string, and
  `config._coerce` calls a flag's own `type=` on a file value, so the file is refused
  with the flag's message. `k_schedule` is read by the learner, `rate_against_benchmark`
  and the population merge (`run_population_sessions(k_schedule=)`); the supervisor
  forwards it to every worker. `parent_tiers` is read only by the supervisor
  (`inheritance_plan(tiers=)`). `poker-elo` and `benchmark_arena` read `k_schedule` too.
  **Changing `k_schedule` changes what every
  rating means** -- do it with a fleet reset.
- **Workers never read the file**: `launch_worker` passes `--config ""` (empty = no
  file) and every value as an explicit flag, resolved by the supervisor when the
  generation started. A worker reading it again would only add a way to die between
  two reads, and workers of one generation could disagree.
- **A run records what it resolved to**: `run_metadata` now carries
  `settings` (`config.resolved_settings`: every fleet-wide value, no paths or
  per-machine ones) inside the published model, because with a file a run's
  parameters are no longer recoverable from its command line. The worker log's
  `iperparametri:` line is unchanged.
- **`poker-loop --print-config` / `poker-train --print-config`** print every parameter as
  it resolves, as `key = value` ready to paste into the file, marking the ones the
  file set. Every value in the shipped file is active, so a default that moves in the
  code does *not* reach the fleet until the file is changed too.
- **`run.sh` must pin none of the keys `config.toml` sets** (game,
  `--iterations`, `--pool-models`). `POKER_ITERATIONS` and
  `POKER_POOL_MODELS` still override for a one-off run, and `status`/`watch` pass
  the former so the bars scale. Pinned by `test_run_sh_pins_nothing_the_config_file_sets`.
  The rule from "Every worker inherits weights" generalises: a flag only governs
  what it overrides.
- **Tests**: `tests/unit/test_config.py` (no torch: precedence, validation,
  siblings, which file) and the `config.toml` section at the end of
  `test_rl_loop.py` (the shipped file is valid for *both* CLIs, reload behaviour).
  The e2e loop test passes `--config ""` so it does not inherit production values.

## Setup and running things

Classic venv (not uv — deliberate user preference):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Linux (AlmaLinux 9 training box)

Same classic venv/pip workflow, with one wrinkle: `requires-python = ">=3.13"`
and AlmaLinux 9 ships only 3.9 and 3.12. `uv` is used *solely* to fetch a 3.13
interpreter — the environment itself is still a plain venv, and `uv pip` /
`uv run` are not used:

```bash
uv python install 3.13
"$(uv python find 3.13)" -m venv .venv
.venv/bin/pip install -e ".[dev,rl]"
```

The code byte-compiles cleanly under 3.12 and uses no 3.13-only API, so
relaxing `requires-python` to `>=3.12` and using `/usr/bin/python3.12` is a
viable fallback if `uv` is ever unavailable. Don't do it silently — it changes
project metadata.

**Always install the CUDA build of torch (plain `pip install torch` from
PyPI), never the CPU-only wheel from `download.pytorch.org/whl/cpu`**, even on
a box with no GPU. The CUDA build runs fine on CPU (`torch.cuda.is_available()`
is just `False`, and `poker-train` already defaults `--device` to `cpu` in that
case), so the same venv keeps working when training moves to a GPU machine.
The cost is only disk: the venv lands at ~5.4 GB, versus a couple hundred MB
CPU-only.

**Set `OMP_NUM_THREADS=1` for training.** The policy is a small MLP and the
real bottleneck is the pure-Python engine, so torch's default intra-op
parallelism just oversubscribes: on a 32-core box the default 32 threads burn
~18x more CPU than one thread for the same wall time and identical results (same
seed) — which is what makes it practical to run many independent training runs in
parallel across the cores instead of one run hogging all of them.

**Device: `--device` defaults to `auto` in every CLI that runs a network** (`rl/device.py::resolve_device`:
`cuda` if torch sees a GPU, else `cpu`; the torch-free programs resolve it only where they load a model).
`poker-loop` forwards `auto` to its workers. Know the cost before leaving it on a box with a GPU: a
batch-1 forward of this small MLP is not faster on a GPU than on a core, the engine is most of a hand,
and every worker process opens its own CUDA context, so twenty-five workers on one GPU mean twenty-five
contexts. Set `device = "cpu"` in the `[fleet]` section of `config.toml` (or `--device cpu`) where that matters.

Throughput single-threaded was of the order of **50 hands/s** at a 6-handed table;
a hand costs about as much as it has seats, so the default mixture (4.35 seats on
average) should be faster. Measure it on the machine before planning a run's length.

```bash
mkdir -p checkpoints/logs
OMP_NUM_THREADS=1 nohup .venv/bin/poker-train \
    --iterations 200 --hands 512 --seed 42 \
    --eval-every 100 \
    > checkpoints/logs/run-$(date +%Y%m%d-%H%M%S).log 2>&1 &
```

Logs go under `checkpoints/logs/`, which is already covered by the
`checkpoints/` gitignore entry.

#### Parallel sweeps (many seeds at once)

"Use all the threads" means **N single-threaded runs, one per core** — not one
run with N torch threads, which is measurably slower (see above). One run pins
one core, so the box takes about as many concurrent runs as it has cores.

Memory, not cores, is what you have to measure first, and the naive number is
wrong: a `poker-train` process shows a large RSS, but most of that is torch's
shared pages, so the *incremental* cost of one more run is much smaller (measure
it by launching a few and differencing `free -m`). Always measure the increment
with a small probe batch before saturating — do not divide total RAM by RSS.

Each run in a sweep needs **its own `--checkpoint`, its own `--scratch-dir` and
its own `--archive-prefix`**. The checkpoint is obvious (they would overwrite each
other). The scratch dir and prefix matter because the run id is only
second-resolution: runs launched in the same second would share a scratch file
and would try to publish under the same name (the later one finds it taken and
its model is not published). Note that every run in a sweep draws its opponents from the *same* shared store and publishes into
it, so runs do see each other's published models; if a sweep must stay isolated
for a controlled comparison, give each its own `--models-dir` and `--global-dir`
(and `--no-global-elo`).

```bash
for s in $(seq 1 29); do
  OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 setsid nohup poker-train \
      --iterations 200 --hands 512 --seed $s \
      --eval-every 100 \
      --checkpoint "checkpoints/seeds/agent-seed$s.pt" \
      --scratch-dir "checkpoints/seeds/scratch-seed$s" \
      --archive-prefix "seed$s" \
      > "checkpoints/logs/seed$s.log" 2>&1 < /dev/null &
done
```

Progress across a whole sweep: `for s in $(seq 1 29); do echo "$s
$(grep -c '^iter' checkpoints/logs/seed$s.log)"; done`. Note `setsid` makes bash
print `[1]+ Done` for each job as it detaches — that is job-control noise, not a
failed run; count the live processes with
`pgrep -f '\.venv/bin/python \.venv/bin/poker-train' | wc -l` instead. **Pass `PYTHONUNBUFFERED=1`** (or `python -u`)
whenever the run is redirected to a file: `poker-train` reports progress with
plain `print`, and Python block-buffers stdout when it is not a tty, so without
it the log stays at 0 bytes for minutes at a time and the run looks hung when
it is perfectly healthy. `setsid` keeps the run alive independently of the
shell that launched it.

```powershell
pytest -v                                    # full suite
pytest --cov=pokerlab                        # with coverage
ruff check .                                 # lint

poker-gui                                    # Tkinter desktop app

poker-train --iterations 200 --hands 512     # self-play PPO (needs the `rl` extra)
poker-train --resume --device cuda
# every run draws its own opponents from checkpoints/models/ and publishes its
# final model there when it ends
poker-train --pool-models 8
# a validation pass is --eval-sessions rated sessions of 1000 hands against the
# drawn opponents (their ratings are fixed reference points; only the learner's
# rating moves), and the count continues into the pass against the frozen anchors
poker-train --pool-models 20 --eval-every 100 --eval-sessions 10
poker-train --benchmark-sessions 500                # the pass that sets the published rating

poker-loop --workers 8                      # continuous training until stopped
poker-loop --status                          # per-worker table
poker-loop --status --watch 30               # live, redraws in place
poker-dashboard                              # browser view of every machine, http://127.0.0.1:8770
poker-dashboard --host 0.0.0.0 --iterations 1000   # reachable from the other machines
# --status/--watch need --iterations to match the running loop's, or every
# progress bar is scaled against the wrong target (the default is 1000 everywhere; `POKER_ITERATIONS` overrides in run.sh)
# the held-out models in checkpoints/benchmark/ are never seated in training
./run.sh stop                                # stop after the current generation (can be ~20 min)
./run.sh kill                                # stop everything NOW, whatever stage it is in
./run.sh kill-dry                            # ... list what that would kill, and kill nothing
# every worker also tries a cross-machine population Elo pass at the end of
# its run (on by default -- see "Continuous training loop" above)
poker-loop --workers 8 --no-global-elo   # opt out fleet-wide
```

Re-run `pip install -e ".[dev]"` after pulling changes that add a new
`[project.scripts]` entry point (like `poker-gui` was) — an editable
install doesn't pick up a newly added console script until reinstalled.

Hand histories are written to `hand_histories/session_<id>.jsonl` (gitignored).
Trained models go to `checkpoints/` (also gitignored): `agent.pt` is the live
one, overwritten each save; `checkpoints/models/` is the shared store of every
published model (write-once), which later training runs draw their opponents from
and which the ratings in `checkpoints/global/` refer to.

## TODO — decided to postpone, not forgotten

Each item below was discussed and consciously left for later. None is a bug; the
current behaviour is coherent. Any figure quoted comes from a measurement that
must be repeated on the population it will be used against: models change, and so
do the numbers.

- **Style constraints on the models, to keep the population's strategies diverse
  (idea, not yet designed).** Every model is trained toward the same objective
  (bb won against the drawn field) and the fleet's selection pressure is a single
  number, the Elo, so the population tends to collapse onto one style. The idea:
  impose constraints on playing-style metrics during training, so that different
  lineages are trained to different profiles and the pool keeps genuinely
  different opponents instead of near-copies. `HP_AXES` diversifies only the
  *settings*, not the resulting *behaviour*.
  - **Things to decide first.** (1) *How to constrain*: a penalty or Lagrangian
    term in the PPO loss on the measured metric vs. a target band, a reward
    bonus, or masking/biasing action bins — the first is the cleanest, the last
    repeats the "masked, never clamped" argument in reverse. (2) *Where the
    target lives*: a per-run hyperparameter (a new axis of `HP_AXES`,
    inherited and perturbed like the others) or a fixed list of named profiles.
    (3) *How a style interacts with the Elo*: a constrained model will rate below
    an unconstrained one, so `pick_parents` (top 100 by rating) would discard
    every constrained lineage — selection would have to be per-style, or rate
    relative to the style's own niche (quality-diversity in the MAP-Elites
    sense). (4) *Measuring the metrics*: done, the nine statistics of `engine/stats.py`
    are measured for every model (`style` in each member and published model;
    `studies/agents/agent_study.py` for one model in depth).
  - **Measure first whether the population already differs**: the spread of
    VPIP/PFR/3-bet across the members' `style`. If it is small, the opponent statistics
    have nothing to adapt to, and this item is what would give them something.
  - Constraining only the loss changes no shape and keeps every stored model
    loadable; a style target given to the network as an input feature changes
    `OBS_DIM`.
- **Opponents with random styles, so the models have an HUD worth reading (coded, off,
  scales not yet set, never trained with).** The models barely use the opponent statistics:
  `studies/agents/hud_study.py` finds the HUD moves their actions only 2-5% between
  profiles (12-20% between "known" and "unknown", which they read as presence of
  information, not content), and `archetype_study.py` finds that reading the real HUD of a
  nit, a maniac or a calling station earns nothing measurable (-3.7, -1.7, +2.4 bb/100,
  each +-6-11). The likely cause: the opponents in training look alike (half the seats are
  copies of the learner, the rest the same population), so there is nothing to learn from
  telling them apart. The idea: give a share of the pool-model seats a **style**, the
  model's own logits pushed along a few axes (`rl/styles.py`), drawn at random per table
  and kept for its hands so the statistics fill in over it.
  - **Two different "small shifts", not to be confused.** How little the models *react* to
    an HUD is the problem this item is about. How little a push moves the *pushed* model's
    own statistics is mechanical (a policy with decisive logits is bent little by a push of
    +-2) and is what the calibration measures; the scales exist to make the styles differ
    enough to produce different HUDs.
  - **Decided, with the user.** No fixed archetypes: a fixed nit/maniac/station set would
    teach the learner to exploit three artificial deformations (a nit that folds aces) and
    not to read anyone. A continuous space instead: five axes (looseness preflop,
    aggression preflop, aggression postflop, tenacity facing a bet -- gives up <-> calling
    station --, bet size), a temperature (erratic <-> mechanical) and noise on the shape of
    the push, each axis normal around 0 and cut at +-1 so most styles are mild; looseness
    moves the marginal hands more than the best and the worst. A minority of the seats
    (`style_share`), the rest real models, which are what the Elo measures. **Not done, by
    decision: the bluff-vs-value axis, which would need a new HUD statistic (W$SD)** -- the
    most profitable thing to exploit in poker and the one the HUD cannot show today.
  - **What exists.** `rl/styles.py` (axes, `StyleConfig`, `--style-*` flags forwarded by
    `poker-loop`; `RLAgentPlayer(style=)`, `make_policy_fn` adds the push and divides by the
    temperature; the learner is never given one, so PPO sees its own policy), the collector
    seating them (`SelfPlayCollector(styles=)`, `styled_seats`/`opponent_seats`),
    `studies/agents/style_calibration.py` (per axis and strength: the style it buys and its
    cost in bb/100 paired hand by hand, against the cost of being the #20/#50/#100 instead of
    the #1) and the `hud_study`/`archetype_study` that measure whether it works. Memory is
    not a concern: a style is 11 numbers on top of a model loaded once.
  - **Calibrated (model #1 of 2026-10-08, rating 1892, 80,000 hands a cell, strengths up to
    8; `checkpoints/studies/style_calibration.json`).** Costs are paired hand by hand, +-4-5
    bb/100; being the #20, #50 or #100 instead of the #1 costs -3.8, -11.2 and -11.4. Scale of
    an axis = the strength where its extreme (+-1) costs what the #50 does, the lower of the
    two signs: looseness 5.8 (-: 7.7), preflop aggression >8, postflop aggression >8, tenacity
    4.0 (-: it is the costly sign: giving up) and 5.9 (+), bet size 5.9; written rounded down
    in `config.toml` `[styles]` as `style_scales = [5.5, 8, 8, 4, 5.5]`. Findings: up to
    strength 2 nothing costs more than noise, and the styles barely move (VPIP 44-51% for
    looseness +-2), which is why the scales are so much larger than 1; a preflop-aggression
    push of -8 gives PFR 5% for no cost (the model calls instead); tenacity -8 costs -32.
    **The ranking moves while the fleet trains** (`#1` was another model a day earlier and
    mixing two in one file gave nonsense): the calibration pins the labels in its file and
    `--restart` discards it. Recalibrate when the population has moved far.
  - **Ten axes of detail (2026-11-17, the user's request: more parameters and detail)**:
    `DETAIL_AXES` after the first five (`LEGACY_AXES`): `posizione` (looser and more aggressive
    the later it acts, `position_of`), `aggressivita_flop/_turn/_river` (one street's aggression),
    `bluff` (bets and raises with nothing, `strength_of`'s `debole`) and `slowplay` (checks and calls
    with `forte`; negative fast-plays), `tre_bet`, `fold_al_tre_bet`, `check_raise`, `shove_corto`
    (from 25 bb down). A list of five scales means the first five and leaves the detail at 0, off
    (`full_scales`), so `config.toml`'s five keep the fleet's opponents as they were; fifteen switch
    it on. **Calibrated** (`checkpoints/studies/style_calibration-detail.json`, the #1 of
    2026-11-17, 40,000 hands a cell, strengths 2-32): nothing costs anything up to strength 8 and the
    statistics barely move (the models' logits are decisive); the scale where the costlier sign's
    extreme costs what the #50 does (-16.8 bb/100, a noisy reference: #20 and #100 read +5.1 and
    +3.1), rounded down: posizione 20, flop 24, turn 32, river 20, bluff 28, slowplay 32, tre_bet 28,
    fold_al_tre_bet 24, check_raise 16, shove_corto 32 -- `--style-scales 5 8 8 4 8 20 24 32 20 28
    32 28 24 16 32`. At those strengths the styles are visible: c-bet 3-90%, 3-bet 1-40%, fold to a
    3-bet 0-80%, steal 17-50%. **On in `config.toml` since 2026-11-17**, one line an axis, the ten new ones
    at **60% of their calibration**: each axis was calibrated alone, and fifteen add up. A random style
    at `style_spread` 0.75 (paired hands, 40,000 a setting, against the same baseline) costs +0.5 +- 5.5
    bb/100 with the first five alone, -1.5 +- 6.0 with the new ones at 40%, -14 +- 6.7 at 60% (about
    the #50, the calibration's own yardstick) and -44 +- 7.9 at 100%. The second belief data set was
    played at 100%, spread 0.75, temperature spread 0.3, jitter 0.2: harsher than the fleet's styles,
    on purpose (the network should read players more varied than the ones it will meet).
  - **Share, spread, temperature spread and jitter are axes of the sweep** (`HP_AXES`, values in
    `[starting-point]`): each lineage inherits and perturbs its own, so the optimizer can say whether
    styled opponents pay. The scales stay fleet-wide (`[styles]`). A share of 0 stays 0.
  - **To do.** (1) Switch on (`style_share` ~0.2-0.3, off in the shipped file) on one
    machine with `--style-share` on its command line (a flag beats the shared file) and
    compare with the rest. (2) Judge it by:
    `anchors/100` and the Elo not falling (the styled seats must not take the learner away
    from the opponents that count); `archetype_study` against archetypes *never seen in
    training* (the three fixed ones, kept out on purpose) showing the real HUD earning more
    than the population's; the `hud_study` shift between profiles rising above 2-5%. If
    they do not move, the models cannot use the HUD as built and the item becomes the
    learned history encoder (see the next entry).
  - **Long term**: styles *trained* with the constraint in the PPO loss (the entry on style
    constraints above) have no artificial defects to exploit, unlike a push on the logits;
    the push is the cheap way to get diversity now.
- **Encode the action *sequence*, not per-street aggregates -- done in feature version 4** (the
  parts that remain are below). Version 3's `_history_aggregates` compressed the whole betting
  history into 40 numbers, which lost the order inside a street, who did what and each bet's size.
  Version 4 keeps them and appends the last 20 actions as rows, behind a **versioned encoder**
  (version 3 is still served; see "The encoding is versioned" in the RL section for what was
  built, how it is scaled and what it costs). Still to do:
  - **Measure it.** An ablation of version 4 against version 3 at equal compute (rating against
    the anchors, `ancore/100`), one factor at a time if it does not win: the sequence, the single
    scale, the `to_act` flag. Nothing says yet that the extra inputs are used; the HUD statistics
    were not (see the `hud_study` findings).
  - **Re-measure the window of 20** if the table size or stack depth changes (median 12 actions a
    hand, max ~25 with the blinds): a nine-handed preflop with raises can already truncate.
  - **The memory of the features** (1222 Python floats a decision): the compact `array('f')` in the
    memory note.
  - **The direction for later (the user's): an embedding of the player's past actions,
    from an encoder of its own.** The plan is to pass the policy a learned vector that
    represents how each player has played, the way it is already passed the equity
    encoder's 32 numbers in place of the card planes. That needs an action-history encoder
    to be built:
    - **Two kinds of history, two inputs.** The current hand's actions stay the flat slots
      of Part 2 (the policy reads them directly; a hand is short). The history across
      hands is the encoder's job, and its output reaches the policy as numbers per seat,
      the way the opponent statistics do today: the table puts each seat's vector in the
      `Observation` (`seat_stats` now), `features.py` lays it out in the seat block, all
      behind `FEATURE_VERSION`. So Part 1 is still the prerequisite.
    - **Its own study, its own file.** Designed and trained apart (a `studies/<name>` like
      `studies/equity_net`), copied into `rl/` because `src/` cannot import from
      `studies/`, one fleet-wide checkpoint like the equity network's (a key in
      `[network]`). It runs outside the model (see below), so a published model does not
      carry it: the model records *which* encoder fed it (its shape and a fingerprint of
      the file), `check_compatible` refuses a mismatch, and a change of encoder is a
      fleet reset.
    - **Decided: each player's history across every hand played at the table, read by a
      recurrent encoder.** A learned summary of how each opponent has played, in place of
      (or next to) the nine hand-picked rates of `engine/stats.py`, which it subsumes.
      What follows from the two choices together:
      - **The state is kept, not recomputed.** Re-reading hundreds of hands at every
        decision is out of the question, so each player has a hidden state that one
        recurrent step updates per action it takes (or per hand it finishes), and a
        decision reads the current state of every seat. That state is memory across
        hands, which the `Observation` deliberately has none of: it lives in a tracker
        beside the table, the way the `StatsTracker` keeps the per-player windows today,
        keyed by `player_id` and started afresh when the players change (every
        `table_hands` table in training, every rated session) -- the same lifecycle,
        already in place. The engine stays torch-free, so this tracker belongs on the
        `rl/` side, fed by the table's existing hooks (`on_action_applied`, the finished
        `HandHistory`), and the GUI and the spot screen need one too (see the TODO on
        their statistics).
      - **Frozen, trained apart, shared by the table.** End-to-end training with PPO
        would mean backpropagating through hundreds of hands of a state carried across
        episodes (each hand is an episode); a frozen encoder makes the states plain
        inputs, computed once at rollout and stored with the decision like
        `critic_extra`. And because it is one fleet-wide file, like the equity network,
        every model at a table reads the *same* per-player states: one tracker per
        table, not one per model.
      - **Still to decide**: what it is trained on (predict the player's next action, or
        its hand strength from its actions -- in self-play every hole card is known, so
        the encoder learns to read a range -- or both); what one recurrent step sees (one
        action with its context: street, pot, sizes, position; or a whole hand); the
        state's size, which is the number of inputs per seat the policy gains; and how
        it treats a player it has never seen (a learned initial state, the analogue of
        the statistics' "unknown"). Measure its cost per step like the network shapes:
        it runs at every action of every player.
    - This retires the old objection to a recurrent encoder ("it changes
      `PokerActorCritic`'s architecture"): it does not touch the policy network at all.
      The policy only gains inputs per seat; the recurrence lives in the tracker.
- **Re-derive the K staircase and the session variance on the table mixture.**
  `DEFAULT_K_SCHEDULE` and the 238-point session sd behind it were measured at one
  6-handed table with identical 100 bb stacks. A session now has a drawn size
  (heads-up is one Bernoulli, 9-handed is eight correlated ones) and per-seat
  stacks that change how many chips a seat can move, so the real `V` is a mixture
  and almost surely larger. Start from the current staircase and re-measure `V`
  with `duel_power --mode field` per table size once a trained population exists
  (`duel_power` itself still plays one fixed table: give it the mixture first),
  then re-derive the numbers from the formula rather than editing them.
- **The critic on short stacks (`<10` bb effective).** On the first v2 run its explained
  variance there is a median 0.03, negative for a quarter of the workers, against ~0.18 on
  the deeper groups, with the stake weighting of the time (power 1.4) on (see "Value
  diagnostics" in the RL section). The classifier critic (on since 2026-11-16, unweighted)
  explained this group 0.38 -> 0.43 offline; read it again in the fleet first. Not understood: the critic is given every
  player's equity, and a short stack's hand mostly ends all-in and is trained on the mean
  over runouts (`allin_runouts`), so this group should be among the easiest. Find out
  why before reaching for a remedy (the per-hand scale the from-scratch study preferred
  changes the policy's objective).
- **Make the Elo update take the bb difference into account.** `pairwise_elo_delta`
  reads only the *sign* of each pair's chip delta, so winning by one chip counts as
  much as winning by 100 bb. Decided to do, not yet done. The design has to avoid
  what two earlier variants found when simulated against a synthetic population
  whose true skill is known:
  - A continuous score `0.5 + 0.5 * clip(margin / S, -1, 1)` gained nothing under
    heavy-tailed session noise (one session in ten dominated by a monster pot) and
    a loose `S` hurt it.
  - Multiplying the delta by `|chip delta| / starting_stack` flips the sign unless
    `abs()` is taken and capped, and with the cap its whole gain is a lower
    effective K in disguise (identical to scaling K by the mean weight).
  - `|chip delta|` measures how *eventful* a session was, not how *well* the model
    played; the direction is already in the sign, so an unsigned magnitude adds
    variance, not signal. The new rule has to be judged by whether it orders a
    population of *known* skill better than the sign rule, not by looking
    sensible.
  - K dominates in simulation: with the sign rule unchanged, lowering the whole
    schedule moved the ordering far more than either scoring change. The K
    staircase is now derived rather than tuned (see its section), so any new rule
    means re-deriving it.
  - Whatever is chosen touches the scale everything rests on (the Elo scale is
    defined by how often a 1,000-hand session picks the stronger model, see
    `--session-hands`), so the K staircase and the anchors' ratings would need
    re-deriving, and earlier readings are not comparable.
  - **First, study how many bb/100 a model should earn for a given Elo gap.**
    Nobody has measured the exchange rate between rating points and chip winnings,
    and the update needs it. Play pairs of models spanning a range of Elo gaps with
    `studies/agents/duel_power.py` (duplicate decks, which is what resolves a few bb/100),
    enough pairs per gap to fit a relation, and report the edge with its interval
    per gap. It has to settle whether the relation is roughly linear or saturates,
    how much it depends on the field (`--mode field` vs the 3v3 duel), and whether
    it holds at the top. **The tool exists: `studies/agents/elo_bb_grid.py`**
    (`PYTHONPATH=src:studies/agents python studies/agents/elo_bb_grid.py --hands 10000 --jobs 20`, results in
    `checkpoints/studies/elo_bb_grid.json`, resumable). Every benchmark model
    against every other and against itself, 3v3 at a 6-seat table, duplicate
    decks, one cell per unordered pair (the grid is antisymmetric); the diagonal is
    the noise floor; it prints a through-the-origin fit of bb/100 on the Elo gap.
    **A cell is the row model's own bb/100 per seat, which is half the head-to-head
    margin `duel_power` reports.** The cost grows with the square of the anchor
    count, so `--max-models` exists for a first look.
- **RL**: implemented end to end (see the "RL" section above). Natural next
  steps, roughly in order of value: duplicate/mirror deals (replay a
  seeded deck with rotated seats and average) for variance reduction; and the
  per-action history encoder specified in the TODO section. (Suit-isomorphic
  canonicalisation is done where the cards are read: the equity encoder puts the suits
  in canonical order, `equity_net.canonical_suits`, before the policy sees them.)
  **Trained models are seatable by path**: `model:<path>` is the only bot spec
  `build_players`/`validate_bot_key` understand, so a bad path fails only for
  whoever asked for it. `discover_trained_models()` (pure Python — `pool_registry`
  carries no torch) ranks the checkpoints found across *every* machine's pool,
  since the best model is usually not on the host you are sitting at; torch is
  imported only inside `make_model_bot`, so the GUI still runs
  without the `rl` extra until someone actually picks a model. `build_players`
  takes an optional `game: GameConfig` for this: `RLAgentPlayer` normalises its
  features by `big_blind`/`starting_stack`, which an `Observation` deliberately
  does not carry, so seating a model without it raises rather than guessing.
  **The stack constant is the model's, not the table's**: `make_model_bot` takes
  `feature_stack_bb(checkpoint) * big_blind` (100 bb in training), not
  `game.starting_stack` -- a GUI table of 250 bb stacks normalised by 250 showed every
  model stacks and pots at 40% of what it learned them as.
- **Vision**: see the "Vision (`vision/`)" section above for what exists. The
  integration points are unchanged: an `Observation`-compatible read or a
  `HandHistory`-style record, no engine changes.
- **GUI**: implemented — see the "GUI" section above. Remaining rough edges are
  documented inline: there's no mid-hand stop.

## Testing strategy already in place

**Run only the tests a change can affect.** The full suite takes ~3 minutes, almost
all of it the `rl` area and the real-subprocess e2e. Every test file carries an
area marker taken from its name (`tests/conftest.py`: `test_gui_*` -> `gui`,
`test_vision_*` -> `vision`, `test_rl_*` -> `rl`, `test_config*` -> `config`,
`test_study_*` -> `study`, everything else `engine`; `slow` marks the e2e loop test). Use
`python tests/affected.py <changed files> [-- pytest args]` (no arguments: the files
`git diff HEAD` lists), or `pytest -m gui`, `pytest -m "rl and not slow"`, a single
file. Engine/cards/evaluator/players changes fan out to engine+rl+gui; GUI-only
changes run nothing else. The full suite is for before a commit, after a change to
`tests/conftest.py`/`support.py`, or when `affected.py` says it does not recognise
the change. Add a new area by naming the file with its prefix, not by decorating.


Ordered by correctness risk (highest first — see `tests/unit/`):
`test_evaluator.py` (hand ranking), `test_side_pots.py` (side-pot math and
uncalled-bet refund), `test_betting_legal_actions.py` (legal actions,
min-raise/short-all-in), `test_blinds_and_stacks.py` (button rotation, short
blinds, busted players), `test_hand_history.py` (JSONL round-trip).
`tests/integration/test_full_hand_flow.py` fuzzes 2-9 players across 5 seeds
each with a chip-conservation invariant on every single hand — this is the
test most likely to catch a subtle new bug, run it after any engine change.
These engine-level tests fill their non-learner seats with the minimal
`make_random_legal_bot`/`make_always_call_bot` in `tests/support.py` rather than
any product-facing bot.

For the RL section the equivalent gate is
`tests/integration/test_rl_env_flow.py` (same 2-9 × 5-seed fuzz, asserting the
policy's action bins never produce an `IllegalActionError`); run it after any
change to `rl/action_space.py` or `rl/features.py`. `test_rl_policy.py` is the
only test file that needs the `rl` extra and skips itself cleanly without it.
`test_rl_global_arena.py` covers the cross-machine population Elo/pruning
system (see "Continuous training loop" above); its discovery/
sampling/lock/promotion/member-store tests need no torch, only the
`play_global_sessions`/`run_population_sessions` tests do.
