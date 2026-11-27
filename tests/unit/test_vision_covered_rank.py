"""The action button ("CHIAMA", "PUNTA") lies over the bottom of the right card's rank: what shows
of the glyph is its top, and it used to be read as another rank (2 as Q, 4 as J)."""

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from pokerlab.vision import recognize  # noqa: E402


def covered(crop, keep: float):
    """The crop with the bottom of the right card's rank painted over in the card's own colour."""
    image = crop.image.copy()
    slots = recognize.split_slots(image, crop.zone)
    offset = round(recognize.SLOT_EDGES[crop.zone][0] * image.shape[1])
    slot = slots[1]
    mask = recognize.white_mask(slot)
    x, y, w, h = recognize.rank_glyph_box(mask)
    colour = recognize.read_slot(slot).colour
    cut = y + max(3, round(h * keep))
    image[cut : y + h + 1, offset + x : offset + x + w + 1] = colour.astype(np.uint8)
    return image


def test_a_rank_whose_bottom_is_covered_is_still_read():
    crops = [c for c in recognize.load_dataset() if c.zone == "hole_cards" and len(c.cards) == 2]
    assert len(crops) > 20
    right = total = 0
    for crop in crops:
        recognizer = recognize.build_recognizer(recognize.load_dataset(), exclude=crop.path)
        read = [m.card for m in recognizer.recognize(covered(crop, 0.7), crop.zone)]
        total += 1
        right += read == crop.cards
    # Not every rank survives losing its bottom third (3 against 8, say), but nearly all do;
    # before the covered match it was a few of them.
    assert right / total >= 0.85, f"{right}/{total}"


def _hole_crops():
    return [c for c in recognize.load_dataset() if c.zone == "hole_cards" and len(c.cards) == 2]


def test_a_fleck_of_white_above_the_rank_is_not_the_rank():
    """At a showdown an 11-pixel fleck above the A was the topmost blob: read as a 9 at 0.17."""
    crops = _hole_crops()
    dataset = recognize.load_dataset()
    right = 0
    for crop in crops[:12]:
        image = crop.image.copy()
        slot = recognize.split_slots(image, crop.zone)[0]
        x, y, w, h = recognize.rank_glyph_box(recognize.white_mask(slot))
        image[max(0, y - 6) : max(0, y - 4), x + 2 : x + 8] = 255  # a 6x2 white fleck above the glyph
        recognizer = recognize.build_recognizer(dataset, exclude=crop.path)
        right += [m.card for m in recognizer.recognize(image, crop.zone)] == crop.cards
    assert right >= 11, right


def test_an_opponents_hand_shifted_in_its_box_is_read_by_finding_the_cut():
    """The cards of a seat sit further left in its zone than your own: the fixed cut falls inside the
    right card's rank. `recognize_shown_hand` finds the cut from the two glyphs."""
    crops = _hole_crops()
    dataset = recognize.load_dataset()
    right = fixed = 0
    for crop in crops[:12]:
        shift = 10
        image = np.full_like(crop.image, crop.image[2:6, -6:].reshape(-1, 3).mean(axis=0).astype(np.uint8))
        image[:, : image.shape[1] - shift] = crop.image[:, shift:]
        recognizer = recognize.build_recognizer(dataset, exclude=crop.path)
        right += [m.card for m in recognizer.recognize_shown_hand(image)] == crop.cards
        fixed += [m.card for m in recognizer.recognize(image, crop.zone)] == crop.cards
    assert right >= 10 and right > fixed, (right, fixed)
