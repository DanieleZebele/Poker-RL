"""Read the hand and the board off the poker client, for the spot screen.

`ScreenReader.read()` captures the two zones saved in `vision_data/regions.json`
and reads them with `vision.recognize`, built from the labelled crops in
`vision_data/crops/`. The spot screen calls it every half second; nothing
here touches Tk, so the whole decision of *what* gets applied is testable.

A reading is deliberately conservative: a zone whose suit could not be read
(`?`), or a card read in both the hand and the board, is reported as unreadable
rather than half-applied -- the screen then keeps what it had.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from pokerlab.vision.labels import VALID_COUNTS
from pokerlab.vision.regions import (
    BOARD,
    DEALER_ZONE_MAX_SIDE,
    HOLE_CARDS,
    POT,
    TURN_TIMER,
    bet_region_name,
    dealer_region_name,
    load_regions,
    player_region_name,
    stack_region_name,
)

# The table size whose per-seat zones are read unless told otherwise; the spot
# screen chooses 3, 6 or 8 (`regions.DEALER_TABLE_SIZES`).
DEALER_PLAYERS = 6


@dataclass
class ScreenReading:
    """What is on screen now. `None` for a zone means "not known" (not set,
    capture failed, or unreadable) -- not the same as `[]`, "no card there"."""

    hole: list[str] | None = None
    board: list[str] | None = None
    # The client seat holding the dealer button (0 = you, clockwise on screen),
    # or None when no zone shows it or the dealer zones are not set.
    dealer: int | None = None
    # The state of each client seat whose player zone is set (`labels.SEAT_STATES`),
    # or None when no player zone is set.
    seats: dict[int, str] | None = None
    # Chips in front of each client seat, in big blinds (0.0 when the zone shows
    # none); a seat whose amount could not be read is missing. None when no bet
    # zone is set. `pot` is what the client shows as the pot: the earlier
    # streets only, the current bets are not in it.
    bets: dict[int, float] | None = None
    pot: float | None = None
    # Your countdown bar is showing: it is your turn. None when the zone is not
    # set or there are not yet examples of both kinds to tell them apart.
    my_turn: bool | None = None
    # Each client seat's stack (chips behind, not counting what is in front of
    # it), in big blinds; a seat whose stack could not be read is missing.
    # None when no stack zone is set.
    stacks: dict[int, float] | None = None
    # The client seats showing their cards face up (a showdown); None when no player
    # zone is set.
    shown: set[int] | None = None
    # The cards read on the client seats showing theirs face up at a showdown (never your own
    # seat, whose hand is `hole`); a seat whose cards could not be read with confidence is missing.
    shown_cards: dict[int, list[str]] | None = None
    problems: list[str] = field(default_factory=list)


class VisionNotAvailable(Exception):
    """The vision extra is missing: reading the screen cannot work at all."""


# How many recent readings of a hand the vote looks at (the screen is read every 0.5 s).
VOTE_WINDOW = 12
# A card read with a rank score under this is not trusted: something lies over it (a client
# popup hid the ranks and read 0.5 and 0.67; correct reads are 0.91-1.0, a rank half covered by
# the action button 0.86). The reading is dropped and the screen keeps what it had.
MIN_RANK_SCORE = 0.75
UNCERTAIN_SUSPECT_GAP_SECONDS = 5.0
# Frames kept of readings the vote overruled, per run of the screen reader.
MAX_SUSPECTS = 300
# Showdown frames of an opponent's face-up cards, kept for a reader of them to be built from:
# per seat and hand (the cards turn over with an animation, so a few frames), and per run.
SHOWDOWN_FRAMES_PER_SEAT = 3
SHOWDOWN_FRAME_GAP_SECONDS = 0.8
# 0 = no frames saved: the 160 kept (2026-12-03) were checked by eye, none read wrong (the misses are
# refused, never accepted), so more of the same teach nothing; raise it to collect again.
MAX_SHOWDOWN_FRAMES = 0
# A try at reading them with the hand's recogniser is named in the file only above this score.
SHOWDOWN_READ_SCORE = 0.7
# What a showdown hand needs to be trusted (and so used by the spot's memory of the players):
# this many readings of the seat, this share of them agreeing, and cards that can all be there.
SHOWDOWN_MIN_READS = 3
SHOWDOWN_MIN_AGREEMENT = 0.75
# A seat face up whose cards cannot be read this many readings in a row is kept as a suspect.
SHOWDOWN_UNREAD_READINGS = 4


@dataclass
class ShowdownRead:
    """An opponent's face-up cards at a showdown: the vote, the frame's own reading, and whether
    the vote is settled enough to use."""

    cards: list[str]
    raw: list[str]
    trusted: bool


class CardVoter:
    """One hand's cards by plurality over its recent readings.

    A single frame misreads a rank now and then (Q for 9, J for 7, A for 6) and the wrong value can
    stay for a few readings while the real one is the majority of the hand's. The cards of a hand
    do not change, so what is reported is the value seen most often since the hand began; on a tie
    the earlier one stays. A new hand is a reading sharing no card with the last one, or the
    button moving (`new_hand()`), and starts a fresh vote; an empty reading ends the vote too
    (folded, or between hands). The board is voted card by card: a card never changes once dealt.
    """

    def __init__(self, window: int = VOTE_WINDOW) -> None:
        self.window = window
        self._hole: list[tuple[str, ...]] = []
        self._board: list[tuple[str, ...]] = []

    def new_hand(self) -> None:
        self._hole.clear()
        self._board.clear()

    def support(self) -> tuple[int, int]:
        """(readings agreeing with the hole cards' vote, readings in it): how settled it is."""
        if not self._hole:
            return 0, 0
        winner = self._plurality(self._hole)
        return sum(read == winner for read in self._hole), len(self._hole)

    def hole(self, cards: list[str]) -> list[str]:
        """The vote including `cards`, a reading of two cards (or none)."""
        if not cards:
            self.new_hand()
            return cards
        if self._hole and not set(cards) & set(self._hole[-1]) and not self._same_suits(cards):
            self.new_hand()
        self._hole.append(tuple(cards))
        del self._hole[: -self.window]
        return list(self._plurality(self._hole))

    def board(self, cards: list[str]) -> list[str]:
        """The board's vote including `cards`: a board that got shorter is a new hand."""
        if not cards:
            self._board.clear()
            return cards
        if self._board and len(cards) < len(self._board[-1]):
            self._board.clear()
        self._board.append(tuple(cards))
        del self._board[: -self.window]
        return [
            self._plurality([read[i : i + 1] for read in self._board if len(read) > i])[0]
            for i in range(len(cards))
        ]

    def _same_suits(self, cards: list[str]) -> bool:
        """Both ranks misread at once (9h Qs read as Th 8s) leaves the suits, which a fixed colour
        rule reads reliably: the same suits in the same places are the same hand."""
        return all(a[1] == b[1] for a, b in zip(self._hole[-1], cards, strict=True))

    @staticmethod
    def _plurality(reads: list[tuple[str, ...]]) -> tuple[str, ...]:
        counts: dict[tuple[str, ...], int] = {}
        for read in reads:
            counts[read] = counts.get(read, 0) + 1
        best = max(counts.values())
        return next(read for read in reads if counts[read] == best)  # the earliest of the leaders


class ScreenReader:
    def __init__(self, crops_dir: Path | None = None, players: int = DEALER_PLAYERS) -> None:
        """`players`: the table size whose seat zones are read (`dealer_<players>_*`,
        `player_<players>_*`, ...); it can be changed between two readings."""
        self.players = players
        try:
            from pokerlab.vision import recognize
        except ImportError as exc:
            raise VisionNotAvailable(f"serve l'extra vision: {exc}") from exc
        self._recognize = recognize
        self.crops_dir = Path(crops_dir) if crops_dir is not None else recognize.CROPS_DIR
        self._recognizer = None
        self._crop_count = -1
        self._sit_out_templates: list = []
        self._empty_backgrounds: dict = {}  # zone -> that zone's empty-seat thumbnails
        self._reactions: list = []  # thumbnails of the crops labelled "reazione"
        # Each seat's last state that was not a reaction, kept while one covers the seat.
        self._seat_states: dict[int, str] = {}
        self._seat_crop_count = -1
        self._amount_reader = None
        self._amount_crop_count = -1
        self._turn_reader = None
        self._turn_crop_count = -1
        self._voter = CardVoter()
        self._voted_dealer: int | None = None
        self._suspects_saved = 0
        self._uncertain_at = float("-inf")
        self._showdown_frames: dict[tuple, tuple[int, float]] = {}  # (hand, seat) -> (saved, last time)
        self._showdown_saved = 0
        self._showdown_voters: dict[int, CardVoter] = {}
        self._showdown_unread: dict[int, int] = {}
        self._showdown_flagged: set[tuple] = set()

    def _save_showdown(self, seats: dict, reading: ScreenReading) -> None:
        """Keep the player-zone frame of every opponent showing cards face up at a showdown
        (`vision_data/showdown/`), with a try at reading them as a hand: the examples to build
        a reader of opponents' cards from, which the reading of your own hand does not cover (a
        smaller layout, the avatar and name around it). Only with the whole board out, as the
        spot screen takes a showdown, and never for your own seat."""
        if not reading.shown or not reading.board or len(reading.board) != 5:
            self._showdown_voters.clear()  # no showdown: the next one is another hand's
            self._showdown_unread.clear()
            self._showdown_flagged.clear()
            return
        hand = (tuple(reading.hole or ()), tuple(reading.board))
        now = time.monotonic()
        stable: dict[int, list[str]] = {}
        raw_read: dict[int, str] = {}
        for seat in sorted(reading.shown):
            if seat == 0 or seat not in seats:
                continue
            found = self._read_showdown_cards(seats[seat][1], seat)
            if found is not None:
                raw_read[seat] = "".join(found.raw)
                if found.trusted:
                    stable[seat] = found.cards
        # Cards that cannot all be on the table (one twice among the opponents, your hand and the
        # board) mean a misreading: none of the seats involved is used.
        clashes = self._clashing_seats(stable, reading)
        for seat in clashes:
            self._flag_once(("conflict", hand, seat), seats[seat][1], ["".join(stable[seat])], ["conflict"])
            del stable[seat]
        reading.shown_cards = stable
        for seat in sorted(reading.shown):
            if seat == 0 or seat not in seats:
                continue
            found = stable.get(seat)
            if self._showdown_saved >= MAX_SHOWDOWN_FRAMES:
                continue
            saved, last = self._showdown_frames.get((hand, seat), (0, 0.0))
            if saved >= SHOWDOWN_FRAMES_PER_SEAT or now - last < SHOWDOWN_FRAME_GAP_SECONDS:
                continue
            try:
                from pokerlab.vision.capture import save_png

                frame = seats[seat][1]
                folder = self.crops_dir.parent / "showdown"
                tried = "read-" + "".join(found) if found else (
                    "read-" + raw_read[seat] + "-unsure" if seat in raw_read else "unread"
                )
                stamp = time.strftime("%Y%m%d-%H%M%S")
                save_png(frame, folder / (
                    f"{stamp}-{self.players}p-seat{seat}-{saved}-hand-{''.join(reading.hole or ())}-board-{''.join(reading.board)}-{tried}.png"
                ))
            except Exception:  # noqa: BLE001 - a diagnostic must never break the reading
                self._showdown_saved = MAX_SHOWDOWN_FRAMES
                return
            self._showdown_frames[(hand, seat)] = (saved + 1, now)
            self._showdown_saved += 1

    def _read_showdown_cards(self, frame, seat: int):
        """What the hand's recogniser makes of an opponent's face-up cards (the same two-card
        layout, a little smaller: scores of 0.73-0.90 against 0.94-1.0 for your own), voted
        over the showdown's readings like your own hand. `None` if it does not read two cards
        with confidence; a `ShowdownRead` otherwise, `trusted` once the vote has enough
        readings and agreement. Frames the vote overruled, and seats that stay unreadable while
        face up, go to `vision_data/suspect/`."""
        recognizer = self._get_recognizer()
        if recognizer is None:
            return None
        try:
            found = recognizer.recognize_shown_hand(frame)
        except Exception:  # noqa: BLE001
            found = []
        if len(found) != 2 or any(m.rank_score < SHOWDOWN_READ_SCORE or m.card.endswith("?") for m in found):
            misses = self._showdown_unread.get(seat, 0) + 1
            self._showdown_unread[seat] = misses
            if misses == SHOWDOWN_UNREAD_READINGS:
                self._flag_once(("unread", seat), frame, ["unread"], ["unread"])
            return None
        self._showdown_unread[seat] = 0
        raw = [m.card for m in found]
        voter = self._showdown_voters.setdefault(seat, CardVoter())
        voted = voter.hole(raw)
        if voted != raw:
            self._flag_once(("vote", seat, tuple(raw)), frame, raw, voted)
        agree, total = voter.support()
        trusted = total >= SHOWDOWN_MIN_READS and agree / total >= SHOWDOWN_MIN_AGREEMENT
        return ShowdownRead(voted, raw, trusted)

    def _flag_once(self, key: tuple, frame, read: list[str], voted: list[str]) -> None:
        """A showdown suspect, saved once per kind and seat (and hand, for a clash)."""
        if key not in self._showdown_flagged:
            self._showdown_flagged.add(key)
            self._save_suspect(frame, "showdown", read, voted)

    @staticmethod
    def _clashing_seats(stable: dict[int, list[str]], reading: ScreenReading) -> set[int]:
        """The seats holding a card another seat, your hand or the board also has."""
        seen: dict[str, int] = {card: -1 for card in [*(reading.hole or ()), *(reading.board or ())]}
        clashes: set[int] = set()
        for seat, cards in sorted(stable.items()):
            for card in cards:
                if card in seen:
                    clashes.add(seat)
                    if seen[card] >= 0:
                        clashes.add(seen[card])
                else:
                    seen[card] = seat
        return clashes

    def _save_suspect(self, frame, zone: str, read: list[str], voted: list[str]) -> None:
        """Keep the frame whose reading the vote overruled (`vision_data/suspect/`, named with
        what was read and what the vote said), at most `MAX_SUSPECTS` a run: these are the
        misreads in the wild, the examples to label and learn from (or to train a detector on)."""
        if self._suspects_saved >= MAX_SUSPECTS:
            return
        try:
            from pokerlab.vision.capture import save_png

            folder = self.crops_dir.parent / "suspect"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            save_png(frame, folder / f"{zone}-{stamp}-{self._suspects_saved:03d}-read-{''.join(read)}-vote-{''.join(voted)}.png")
            self._suspects_saved += 1
        except Exception:  # noqa: BLE001 - a diagnostic must never break the reading
            self._suspects_saved = MAX_SUSPECTS

    def _get_recognizer(self):
        """The recogniser, rebuilt whenever the number of saved crops changes,
        so an example collected meanwhile counts on the next reading."""
        count = len(list(self.crops_dir.glob("*.png")))
        if self._recognizer is None or count != self._crop_count:
            self._crop_count = count
            try:
                self._recognizer = self._recognize.build_recognizer(self._recognize.load_dataset(self.crops_dir))
            except ValueError:
                self._recognizer = None
        return self._recognizer

    def read(self) -> ScreenReading:
        from pokerlab.vision.capture import VisionUnavailable, grab_regions

        reading = ScreenReading()
        regions = load_regions()  # re-read each time: zones set meanwhile count at once
        if not regions.regions:
            reading.problems.append("zone non impostate (Collect vision data)")
            return reading
        for seat in range(self.players):
            region = regions.get(dealer_region_name(self.players, seat))
            if region is not None and max(region.width, region.height) > DEALER_ZONE_MAX_SIDE:
                # A player box drawn as a dealer zone: its stack chip is gold too.
                regions.clear(dealer_region_name(self.players, seat))
                reading.problems.append(f"zona gettone del posto {seat} troppo grande, ignorata: rifalla")
        # Every zone in one grab (`grab_regions`): one capture per zone cost 233 ms.
        wanted = {name: region for name, region in regions.regions.items() if name in self._zones_read()}
        try:
            frames = dict(zip(wanted, grab_regions(list(wanted.values())), strict=True))
        except VisionUnavailable as exc:
            raise VisionNotAvailable(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - a screen grab can fail in many ways
            reading.problems.append(f"cattura non riuscita: {exc}")
            return reading
        self._read_dealer(frames, reading)
        if reading.dealer is not None and reading.dealer != self._voted_dealer:
            self._voter.new_hand()  # the button moved: a new hand, whatever its cards
        if reading.dealer is not None:
            self._voted_dealer = reading.dealer
        self._read_cards(frames, reading)
        self._read_seats(frames, reading)
        self._read_amounts(frames, reading)
        if reading.seats is not None and reading.stacks is not None:
            reading.seats = empty_by_stack(reading.seats, reading.stacks)
        self._read_turn(frames, reading)
        return reading

    def _zones_read(self) -> set[str]:
        names = {HOLE_CARDS, BOARD}
        for seat in range(self.players):
            names.add(dealer_region_name(self.players, seat))
            names.add(player_region_name(self.players, seat))
            names.add(bet_region_name(self.players, seat))
            names.add(stack_region_name(self.players, seat))
        names.add(POT)
        names.add(TURN_TIMER)
        return names

    def _read_cards(self, frames: dict, reading: ScreenReading) -> None:
        if HOLE_CARDS not in frames and BOARD not in frames:
            return
        recognizer = self._get_recognizer()
        if recognizer is None:
            # The cards need examples; the dealer and seat rules do not.
            reading.problems.append("nessun ritaglio di carte etichettato (Collect vision data)")
            return
        for zone in (HOLE_CARDS, BOARD):
            frame = frames.get(zone)
            if frame is None:
                continue
            matches = recognizer.recognize(frame, zone)
            cards = [m.card for m in matches]
            where = "mano" if zone == HOLE_CARDS else "board"
            weakest = min((m.rank_score for m in matches), default=1.0)
            if weakest < MIN_RANK_SCORE:
                reading.problems.append(f"{where} poco leggibile (valore {weakest:.2f}), attendo")
                if time.monotonic() - self._uncertain_at >= UNCERTAIN_SUSPECT_GAP_SECONDS:
                    self._uncertain_at = time.monotonic()
                    self._save_suspect(frame, zone, cards, ["uncertain"])
                continue
            if any(card.endswith("?") for card in cards):
                reading.problems.append(f"seme non riconosciuto in {where}")
                continue
            if len(cards) not in VALID_COUNTS[zone]:
                # A board of 1-2 cards does not exist: it is the flop half dealt.
                reading.problems.append(f"{where} a metà ({len(cards)} carte), attendo")
                continue
            voted = self._voter.hole(cards) if zone == HOLE_CARDS else self._voter.board(cards)
            if voted != cards:
                self._save_suspect(frame, zone, cards, voted)
            if zone == HOLE_CARDS:
                reading.hole = voted
            else:
                reading.board = voted
        if reading.hole and reading.board and set(reading.hole) & set(reading.board):
            reading.problems.append("la stessa carta letta in mano e sul board")
            reading.hole = reading.board = None

    def _read_dealer(self, frames: dict, reading: ScreenReading) -> None:
        """Which seat shows the button; nothing if no dealer zone is set. Two
        zones showing one is a reading not to trust, so it is not applied."""
        from pokerlab.vision.dealer import find_dealer

        seats = {
            seat: frames[name] for seat in range(self.players)
            if (name := dealer_region_name(self.players, seat)) in frames
        }
        if not seats:
            return
        found = find_dealer(seats)
        if found.ambiguous:
            reading.problems.append("dealer in più di un posto, attendo")
            return
        reading.dealer = found.seat

    def _get_sit_out_templates(self) -> list:
        """The "SIT OUT" lettering of the labelled seat crops, reloaded when
        their number changes; the empty-seat backgrounds are reloaded with it."""
        from pokerlab.vision.labels import PLAYERS_DIR
        from pokerlab.vision.seats import (
            empty_backgrounds,
            load_seats,
            reaction_thumbnails,
            sit_out_templates,
        )

        count = len(list(PLAYERS_DIR.glob("*.png")))
        if count != self._seat_crop_count:
            self._seat_crop_count = count
            labelled = load_seats(PLAYERS_DIR)
            self._sit_out_templates = sit_out_templates(labelled)
            self._empty_backgrounds = empty_backgrounds(labelled)
            self._reactions = reaction_thumbnails(labelled)
        return self._sit_out_templates

    def _read_seats(self, frames: dict, reading: ScreenReading) -> None:
        """The state of every seat whose player zone is set."""
        from pokerlab.vision.labels import SEAT_REACTION
        from pokerlab.vision.seats import read_seat

        seats = {
            seat: (name, frames[name]) for seat in range(self.players)
            if (name := player_region_name(self.players, seat)) in frames
        }
        if not seats:
            return
        templates = self._get_sit_out_templates()
        readings = {
            seat: read_seat(frame, seat, templates, self._empty_backgrounds.get(name), self._reactions)
            for seat, (name, frame) in seats.items()
        }
        read = {seat: r.state for seat, r in readings.items()}
        reading.shown = {seat for seat, r in readings.items() if r.face_up}
        self._save_showdown(seats, reading)
        reading.seats = keep_through_reactions(read, self._seat_states)
        reacting = sorted(seat for seat, state in read.items() if state == SEAT_REACTION)
        if reacting:
            reading.problems.append(f"reazione sul posto {', '.join(map(str, reacting))}: tengo lo stato di prima")


    def _get_amount_reader(self):
        """The bet/pot reader, rebuilt when the number of labelled amount crops
        changes (the card ranks are its fallback for unseen digits)."""
        from pokerlab.vision.amounts import build_reader, load_amounts
        from pokerlab.vision.labels import AMOUNTS_DIR, STACKS_DIR

        # Bets and stacks are written in the same digits, so both lend examples.
        count = len(list(AMOUNTS_DIR.glob("*.png"))) + len(list(STACKS_DIR.glob("*.png")))
        if self._amount_reader is None or count != self._amount_crop_count:
            self._amount_crop_count = count
            self._amount_reader = build_reader(load_amounts(AMOUNTS_DIR) + load_amounts(STACKS_DIR))
        return self._amount_reader

    def _read_amounts(self, frames: dict, reading: ScreenReading) -> None:
        """Every bet zone and the pot zone set, in big blinds."""
        from pokerlab.vision.amounts import amount_value

        zones = {seat: bet_region_name(self.players, seat) for seat in range(self.players)}
        stack_zones = {seat: stack_region_name(self.players, seat) for seat in range(self.players)}
        if not any(name in frames for name in [*zones.values(), *stack_zones.values(), POT]):
            return
        reader = self._get_amount_reader()

        def value(frame, zone: str = "") -> float | None:
            got = reader.read(frame, zone)
            if got is None:
                return None
            return 0.0 if not got.text else amount_value(got.text)

        bets = {}
        for seat, name in zones.items():
            if name in frames:
                amount = value(frames[name])
                if amount is None:
                    reading.problems.append(f"puntata del posto {seat} non leggibile")
                else:
                    bets[seat] = amount
        if any(name in frames for name in zones.values()):
            reading.bets = bets
        if POT in frames:
            reading.pot = value(frames[POT])
        stacks = {}
        for seat, name in stack_zones.items():
            if name in frames:
                amount = value(frames[name], name)
                if amount is None:
                    reading.problems.append(f"stack del posto {seat} non leggibile")
                else:
                    stacks[seat] = amount
        if any(name in frames for name in stack_zones.values()):
            reading.stacks = stacks


    def _read_turn(self, frames: dict, reading: ScreenReading) -> None:
        """Whether your countdown bar is showing; the reader is rebuilt when the
        number of labelled timer crops changes."""
        if TURN_TIMER not in frames:
            return
        from pokerlab.vision.labels import TURN_DIR
        from pokerlab.vision.turn import TurnReader, load_turns

        count = len(list(TURN_DIR.glob("*.png")))
        if self._turn_reader is None or count != self._turn_crop_count:
            self._turn_crop_count = count
            self._turn_reader = TurnReader(load_turns(TURN_DIR))
        reading.my_turn = self._turn_reader.read(frames[TURN_TIMER])


@dataclass
class ReadingChange:
    """What a new reading changes in the spot, compared with the last one."""

    hole: list[str] | None = None  # set when the hand changed
    board: list[str] | None = None  # set when the board changed
    dealer: int | None = None  # set when the button moved (client seat)
    seats: dict[int, str] | None = None  # set when any seat's state changed
    bets: dict[int, float] | None = None  # set when any amount changed
    new_hand: bool = False  # different hole cards: the old actions are stale

    @property
    def any(self) -> bool:
        return (self.hole is not None or self.board is not None or self.dealer is not None
                or self.seats is not None or self.bets is not None)


def diff_reading(previous: ScreenReading | None, current: ScreenReading,
                 last_hand: list[str] | None, last_dealer: int | None = None) -> ReadingChange:
    """Only what *the screen* changed since the previous reading.

    Comparing with the last reading rather than with the spot is what lets a
    manual correction stick: an unchanged screen changes nothing. A zone not
    known now (`None`) changes nothing either. `last_hand` is the last non-empty
    hand read, so a new hand is recognised even across a fold (cards, none,
    other cards) -- and the same cards coming back after a flicker are not one.

    Nor is a hand that keeps a card of the last one: a card misread for a reading or two
    (a queen read as a ten) changes the pair and changes it back, and each change counted
    as a deal, so the statistics jumped by several hands. Two real deals share a card
    about one time in thirteen, and then the button moving still marks the new hand."""
    change = ReadingChange()
    before_hole = previous.hole if previous else None
    before_board = previous.board if previous else None
    if current.hole is not None and current.hole != before_hole:
        change.hole = current.hole
        change.new_hand = bool(current.hole) and not set(current.hole) & set(last_hand or ())
    if current.board is not None and current.board != before_board:
        change.board = current.board
    # No button seen (between hands, mid-animation) moves nothing, and the
    # button reappearing where it was is not a move: compared with the last
    # seat it was seen on, not with the previous reading.
    if current.dealer is not None and current.dealer != last_dealer:
        change.dealer = current.dealer
    if current.seats is not None and current.seats != (previous.seats if previous else None):
        change.seats = current.seats
    if current.bets is not None and current.bets != (previous.bets if previous else None):
        change.bets = current.bets
    return change


def keep_through_reactions(read: dict[int, str], last: dict[int, str]) -> dict[int, str]:
    """The seats as read, with a seat covered by a reaction given the state it was last
    read in; `last` is updated with every other seat. A reaction hides cards and avatar
    alike, so read as itself it made a player in the hand look out of it (a fold) and
    an empty seat look taken. A seat never read before gets "fuori": seated, and nothing
    claimed about the hand."""
    from pokerlab.vision.labels import SEAT_OUT, SEAT_REACTION

    seats = {}
    for seat, state in read.items():
        if state == SEAT_REACTION:
            seats[seat] = last.get(seat, SEAT_OUT)
        else:
            seats[seat] = last[seat] = state
    return seats


def empty_by_stack(seats: dict[int, str], stacks: dict[int, float]) -> dict[int, str]:
    """`seats` with every opponent read out of the hand and *no stack written* (read as 0)
    made an empty seat.

    At the 8-max client an empty seat is bare table -- no chair outline -- so the player
    zone tells it apart only by labelled examples of that very zone; where there are none
    it reads "out", like a player who folded. Then whoever sat down there next inherited
    the statistics of the one who left (never forgotten), and the seat was dealt in as a
    player folding every hand. A seated player always has a stack written under them;
    an empty seat has none. A stack not readable (letters, say "All-in") is missing from
    `stacks`, not 0, and changes nothing, and so does a seat whose stack zone is not set.
    Your own seat never: you are always at the table."""
    from pokerlab.vision.labels import SEAT_EMPTY, SEAT_OUT

    return {  # client seat 0 is you
        seat: SEAT_EMPTY if (state == SEAT_OUT and seat != 0 and stacks.get(seat) == 0.0) else state
        for seat, state in seats.items()
    }


def sit_out_blinds(seats: dict[int, str], bets: dict[int, float] | None) -> set[int]:
    """The players sitting out who have chips in front of them: a player in
    sit-out can still be the small or the big blind, posted for them, and the
    table only plays right with them in it -- otherwise the engine would hand
    their blind to the next player round."""
    from pokerlab.vision.labels import SEAT_SIT_OUT

    return {
        seat for seat, state in seats.items()
        if state == SEAT_SIT_OUT and (bets or {}).get(seat, 0.0) > 0
    }


def waiting_seats(
    seats: dict[int, str], bets: dict[int, float] | None, hole: list[str] | None, dealer: int | None,
    board: list[str] | None = None,
) -> set[int]:
    """The players waiting for the big blind to join: seated, but not dealt in.

    They show no sit-out label, and from one picture they look like a player who
    folded ("fuori") -- but read at the start of a hand, with your cards just dealt
    and nobody having acted, a player with no cards is not in it. They are not dealt,
    pay no blind and must not be counted: left at the table, the engine dealt them
    in, asked them to act or gave them the small blind. Only meaningful preflop, with
    your hole cards on screen and at least one opponent holding cards; never the
    dealer's seat (the button is in front of someone) nor a seat with chips in front."""
    from pokerlab.vision.labels import SEAT_IN_HAND, SEAT_OUT

    if not hole or board or not seats:
        return set()
    if not any(state == SEAT_IN_HAND for seat, state in seats.items() if seat != 0):
        return set()
    return {
        seat for seat, state in seats.items()
        if state == SEAT_OUT and seat != 0 and seat != dealer and (bets or {}).get(seat, 0.0) <= 0
    }


def seated_seats(
    seats: dict[int, str], bets: dict[int, float] | None = None, *, antes: bool = False,
    waiting: set[int] | frozenset[int] = frozenset(),
) -> set[int]:
    """The client seats to put at the table: everyone but empty seats and
    players sitting out. A folded player is still at the table (only out of
    this hand), and from one picture "out, folded" and "out, waiting to join"
    look the same -- so a newcomer is seated until the next hand shows better.
    A player sitting out *is* seated when a blind is in front of them
    (`sit_out_blinds`), and with `antes` always: at a tournament table they are
    dealt in and pay the ante like everyone else. Being out of the hand, they
    fold when their turn comes."""
    from pokerlab.vision.labels import SEAT_EMPTY, SEAT_SIT_OUT

    seated = {seat for seat, state in seats.items() if state not in (SEAT_EMPTY, SEAT_SIT_OUT)}
    if antes:
        seated |= {seat for seat, state in seats.items() if state == SEAT_SIT_OUT}
    return (seated | sit_out_blinds(seats, bets)) - set(waiting)


def ante_from_pot(seats: dict[int, str], pot: float | None, board: list | None) -> float | None:
    """The ante each player paid, in big blinds, from a preflop reading: the client's
    pot leaves out the bets still in front of the players, so before the flop it holds
    the antes alone, paid by every seat that is not empty. None when the reading cannot
    tell (not preflop, no pot read, fewer than two players)."""
    from pokerlab.vision.labels import SEAT_EMPTY

    if pot is None or board is None or board:
        return None
    dealt = sum(1 for state in seats.values() if state != SEAT_EMPTY)
    if dealt < 2:
        return None
    return pot / dealt
