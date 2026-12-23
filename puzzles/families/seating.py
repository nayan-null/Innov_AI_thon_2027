"""Seating: a row facing north or south, or a circle facing the centre.

Geometry is fixed in one place. Seats are numbered 1 to n from west to east in
a row, and clockwise in a circle. Facing north, a person's right hand points
east, so their right is the next seat up; facing south it is the next seat
down. Sitting on a circle facing the centre, the seat on someone's left is the
next one clockwise, so their right is the next one anticlockwise.
"""

import random

from puzzles.core import NAMES, Generator, interleaved, ordinal, register
from puzzles.csp import (
    EXACT_GIVEAWAY_MAX,
    Clue,
    all_solutions,
    answered_by_one_clue,
    deduce,
)

PHRASINGS = 3
NAME_ONLY = "Answer with the name only."
NUMBER_ONLY = "Answer with the seat number only."
COUNT_ONLY = "Answer with the number of people only."
LAYOUTS = ("row_north", "row_south", "circle")


def _step(layout: str, side: str) -> int:
    """How the seat number changes with one step to someone's left or right."""
    towards_right = -1 if layout in ("row_south", "circle") else 1
    return towards_right if side == "right" else -towards_right


def _reach(layout: str, size: int, seat: int, side: str, distance: int) -> int | None:
    """The seat `distance` places to one side, or None if the row ends first."""
    moved = seat + _step(layout, side) * distance
    if layout == "circle":
        return (moved - 1) % size + 1
    return moved if 1 <= moved <= size else None


def _apart(layout: str, size: int, here: int, there: int) -> bool:
    """Are two seats neighbours?"""
    gap = abs(here - there)
    return gap == 1 or (layout == "circle" and gap == size - 1)


def _side_of(clue, facts, size):
    a, b, side = clue["a"], clue["b"], clue["side"]
    return (
        f"{a} sits immediately to the {side} of {b}",
        f"{b} has {a} as the neighbour on their {side}",
        f"the person immediately to the {side} of {b} is {a}",
    )


def _places(clue, facts, size):
    a, b, side, k = clue["a"], clue["b"], clue["side"], clue["k"]
    return (
        f"{a} sits {ordinal(k)} to the {side} of {b}",
        f"counting {k} places to the {side} from {b} brings you to {a}",
        f"{_people(k - 1)} between {b} and {a}, with {a} on {b}'s {side}",
    )


def _beside(clue, facts, size):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} sits next to {b}",
        f"{a} and {b} are neighbours",
        f"{b} sits beside {a}",
    )


def _apart_from(clue, facts, size):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} does not sit next to {b}",
        f"{a} and {b} are not neighbours",
        f"{b} does not sit beside {a}",
    )


def _amid(clue, facts, size):
    c, a, b = clue["c"], clue["a"], clue["b"]
    # Never a bare "sits between": this clue means the two seats either side,
    # while `ranking` uses those same words for anywhere in between. One word
    # cannot carry both senses in one training set.
    return (
        f"{a} and {b} sit on either side of {c}",
        f"{c} has {a} on one side and {b} on the other",
        f"{a} and {b} are the two neighbours of {c}",
    )


def _in_seat(clue, facts, size):
    a, k = clue["a"], clue["k"]
    return (
        f"{a} sits in seat {k}",
        f"seat number {k} is {a}'s",
        f"{a} occupies the {ordinal(k)} seat from the west end",
    )


def _at_end(clue, facts, size):
    a = clue["a"]
    return (
        f"{a} sits at one of the two ends of the row",
        f"{a} has only one neighbour",
        f"{a} is at an end of the row",
    )


WORDINGS = {
    "side": _side_of,
    "places": _places,
    "beside": _beside,
    "apart": _apart_from,
    "amid": _amid,
    "seat": _in_seat,
    "end": _at_end,
}


def _vars(clue):
    if clue["type"] == "amid":
        return (clue["c"], clue["a"], clue["b"])
    if clue["type"] in ("seat", "end"):
        return (clue["a"],)
    return (clue["a"], clue["b"])


def _check(clue, layout, size):
    kind = clue["type"]
    if kind == "side":
        side, distance = clue["side"], 1
        return lambda a, b: a == _reach(layout, size, b, side, distance)
    if kind == "places":
        side, distance = clue["side"], clue["k"]
        return lambda a, b: a == _reach(layout, size, b, side, distance)
    if kind == "beside":
        return lambda a, b: _apart(layout, size, a, b)
    if kind == "apart":
        return lambda a, b: not _apart(layout, size, a, b)
    if kind == "amid":
        return lambda c, a, b: {a, b} == {
            seat
            for seat in (_reach(layout, size, c, "left", 1), _reach(layout, size, c, "right", 1))
            if seat is not None
        }
    if kind == "seat":
        return lambda a, k=clue["k"]: a == k
    return lambda a: a in (1, size)


def _people(count: int) -> str:
    """"exactly 1 person sits", not "exactly 1 people sit"."""
    if count == 1:
        return "exactly 1 person sits"
    return f"exactly {count} people sit"


def _reaches(layout: str, size: int) -> list[int]:
    """Distances a "k-th to the left" clue may use, beyond the immediate seat.

    Round a table, counting more than half way is counting the short way round
    in the other direction, which reads as a trick rather than a clue.
    """
    furthest = (size - 1) // 2 if layout == "circle" else size - 2
    return list(range(2, furthest + 1))


def _gives_away(facts) -> bool:
    """Does one clue on its own answer the question? Then it is not a puzzle."""
    question, clues = facts["question"], facts["clues"]
    kind = question["type"]
    if kind == "seat_of":
        return any(c["type"] == "seat" and c["a"] == question["who"] for c in clues)
    if kind == "who_at":
        return any(c["type"] == "seat" and c["k"] == question["k"] for c in clues)
    if kind == "count_between":
        pair = {question["who"], question["and"]}
        return any(_pair_given(clue, pair) for clue in clues)
    who, side, distance = question["who"], question["side"], question["k"]
    for clue in clues:
        if clue["type"] == "side" and distance != 1:
            continue
        if clue["type"] == "places" and clue["k"] != distance:
            continue
        if clue["type"] not in ("side", "places"):
            continue
        said = clue["side"]
        if (clue["b"] == who and said == side) or (clue["a"] == who and said != side):
            return True
    return False


def _pair_given(clue, pair: set) -> bool:
    """Does this clue state how far apart the two people in `pair` sit?"""
    kind = clue["type"]
    if kind in ("beside", "side", "places"):
        return {clue["a"], clue["b"]} == pair
    if kind == "amid":
        return pair in (
            {clue["c"], clue["a"]},
            {clue["c"], clue["b"]},
            {clue["a"], clue["b"]},
        )
    return False


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _english(clue, facts):
    size = len(facts["people"])
    return WORDINGS[clue["type"]](clue, facts, size)[clue["say"]]


def clue_objects(facts) -> list[Clue]:
    """The clues as the solver and the tracer see them, numbered as in the prompt."""
    size = len(facts["people"])
    return [
        Clue(
            text=f"clue {number} ({_english(clue, facts)})",
            vars=_vars(clue),
            check=_check(clue, facts["layout"], size),
            short=f"clue {number}",
        )
        for number, clue in enumerate(facts["clues"], start=1)
    ]


def _domains(facts):
    """Seats open to each person.

    In a circle the first person named is pinned to seat 1. Only relative
    position is asked about there, so this fixes the free rotation rather than
    adding information, and the tracer says as much.
    """
    people = facts["people"]
    seats = list(range(1, len(people) + 1))
    domains = {person: list(seats) for person in people}
    if facts["layout"] == "circle":
        domains[people[0]] = [1]
    return domains


def _distinct(facts):
    return [tuple(facts["people"])]


def _answer(facts, seats: dict) -> str:
    question = facts["question"]
    kind = question["type"]
    size = len(facts["people"])
    layout = facts["layout"]
    if kind == "seat_of":
        return str(seats[question["who"]])
    if kind == "count_between":
        return str(abs(seats[question["who"]] - seats[question["and"]]) - 1)
    if kind == "who_at":
        wanted = question["k"]
    else:
        wanted = _reach(
            layout, size, seats[question["who"]], question["side"], question["k"]
        )
    return next((who for who, seat in seats.items() if seat == wanted), "nobody")


def _question_text(facts) -> str:
    question = facts["question"]
    kind = question["type"]
    if kind == "who_at":
        return f"Who sits in seat {question['k']}? {NAME_ONLY}"
    if kind == "seat_of":
        return f"Which seat does {question['who']} sit in? {NUMBER_ONLY}"
    if kind == "count_between":
        return (
            f"How many people sit between {question['who']} and "
            f"{question['and']}? {COUNT_ONLY}"
        )
    if question["k"] == 1:
        return (
            f"Who sits immediately to the {question['side']} of "
            f"{question['who']}? {NAME_ONLY}"
        )
    return (
        f"Who sits {ordinal(question['k'])} to the {question['side']} of "
        f"{question['who']}? {NAME_ONLY}"
    )


def _closing(facts, answer: str) -> str:
    question = facts["question"]
    kind = question["type"]
    if kind == "who_at":
        return f"Seat {question['k']} is {answer}'s."
    if kind == "seat_of":
        return f"{question['who']} sits in seat {answer}."
    if kind == "count_between":
        sit = "person sits" if answer == "1" else "people sit"
        return f"{answer} {sit} between {question['who']} and {question['and']}."
    place = "Immediately" if question["k"] == 1 else ordinal(question["k"])
    return f"{place} to the {question['side']} of {question['who']} is {answer}."


def _setting(facts) -> str:
    people = facts["people"]
    size = len(people)
    if facts["layout"] == "circle":
        return (
            f"{size} friends ({', '.join(people)}) sit around a round table, "
            "all facing the centre. Facing the centre, the seat on a person's "
            "left is the next one clockwise."
        )
    facing = "north" if facts["layout"] == "row_north" else "south"
    hand = "east" if facing == "north" else "west"
    return (
        f"{size} friends ({', '.join(people)}) sit in a row of {size} seats "
        f"numbered 1 to {size} from west to east, all facing {facing}. Facing "
        f"{facing}, a person's right hand points {hand}."
    )


@register
class Seating(Generator):
    name = "seating"
    levels = range(1, 7)
    styles = ("elimination", "cases")

    def solve(self, facts: dict) -> set[str]:
        seatings = all_solutions(_domains(facts), clue_objects(facts), _distinct(facts))
        return {_answer(facts, seats) for seats in seatings}

    def _prompt(self, facts: dict) -> str:
        lines = [_setting(facts)]
        lines += [
            f"{number}. {_capitalised(_english(clue, facts))}."
            for number, clue in enumerate(facts["clues"], start=1)
        ]
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        people = facts["people"]
        size = len(people)
        sentences, seats = deduce(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            style,
            label=lambda seat: f"seat {seat}",
        )
        answer = _answer(facts, seats)
        order = sorted(people, key=lambda person: seats[person])
        if facts["layout"] == "circle":
            opening = (
                f"Number the seats 1 to {size} clockwise and put {people[0]} in "
                f"seat 1; only who sits where relative to the others matters. "
                f"Facing the centre, left is the next seat clockwise, so to a "
                f"person's right the seat number goes down."
            )
            listing = f"Clockwise from seat 1: {', '.join(order)}."
        else:
            facing = "north" if facts["layout"] == "row_north" else "south"
            direction = "up" if facing == "north" else "down"
            opening = (
                f"Seats 1 to {size} run west to east and everyone faces {facing}, "
                f"so one step to a person's right takes the seat number {direction}."
            )
            listing = f"Seats 1 to {size}: {', '.join(order)}."
        lines = [opening, *sentences, listing, _closing(facts, answer), f"ANSWER: {answer}"]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        layout = rng.choice(LAYOUTS)
        if layout == "circle" and size < 4:
            return None
        people = rng.sample(NAMES, size)
        seats = list(range(1, size + 1))
        rng.shuffle(seats)
        order = dict(zip(people, seats))
        if layout == "circle":
            # Rotate so the first person named holds seat 1, the gauge the
            # solver and the trace both use. A rotation keeps every clue true.
            shift = order[people[0]] - 1
            order = {who: (seat - 1 - shift) % size + 1 for who, seat in order.items()}
        question = self._draw_question(rng, people, order, size, layout)
        if question is None:
            return None
        facts = {"layout": layout, "people": people, "clues": [], "question": question}
        clues = self._clue_set(rng, facts, order, size, layout)
        if clues is None:
            return None
        facts["clues"] = clues
        if _gives_away(facts) or self._trivial(facts):
            return None
        return facts

    def _trivial(self, facts) -> bool:
        """At small sizes, check exactly that no one clue already answers it."""
        if len(facts["people"]) > EXACT_GIVEAWAY_MAX:
            return False
        return answered_by_one_clue(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            lambda seats: _answer(facts, seats),
        )

    def _draw_question(self, rng, people, order, size, layout) -> dict:
        if layout == "circle":
            kinds = ["neighbour", "neighbour", "places_away"]
        else:
            kinds = ["who_at", "seat_of", "neighbour", "count_between"]
        kind = rng.choice(kinds)
        if kind == "who_at":
            return {"type": kind, "k": rng.randint(1, size)}
        if kind == "seat_of":
            return {"type": kind, "who": rng.choice(people)}
        if kind == "count_between":
            who, also = rng.sample(people, 2)
            return {"type": kind, "who": who, "and": also}
        side = rng.choice(("left", "right"))
        reaches = _reaches(layout, size)
        distance = 1 if kind == "neighbour" or not reaches else rng.choice(reaches)
        asked = [
            who
            for who in people
            if _reach(layout, size, order[who], side, distance) is not None
            and any(
                order[other] == _reach(layout, size, order[who], side, distance)
                for other in people
            )
        ]
        if not asked:
            return None  # a degenerate draw; `_draw` takes another
        return {"type": "neighbour", "who": rng.choice(asked), "side": side, "k": distance}

    def _clue_set(self, rng, facts, order, size, layout) -> list | None:
        """True clues, added until the seating is forced, then thinned out."""
        people = facts["people"]
        pairs = [(a, b) for a in people for b in people if a != b]
        anchors = []
        if layout != "circle":
            anchors = [
                {"type": "seat", "a": who, "k": order[who], "say": rng.randrange(PHRASINGS)}
                for who in people
            ] + [
                {"type": "end", "a": who, "say": rng.randrange(PHRASINGS)}
                for who in people
                if order[who] in (1, size)
            ]
        sides = [
            {"type": "side", "a": a, "b": b, "side": side, "say": rng.randrange(PHRASINGS)}
            for a, b in pairs
            for side in ("left", "right")
            if order[a] == _reach(layout, size, order[b], side, 1)
        ]
        places = [
            {"type": "places", "a": a, "b": b, "side": side, "k": k,
             "say": rng.randrange(2 if layout == "circle" else PHRASINGS)}
            for a, b in pairs
            for side in ("left", "right")
            for k in _reaches(layout, size)
            if order[a] == _reach(layout, size, order[b], side, k)
        ]
        besides = [
            {"type": "beside", "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for a, b in pairs
            if _apart(layout, size, order[a], order[b])
        ]
        aparts = [
            {"type": "apart", "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for a, b in pairs
            if not _apart(layout, size, order[a], order[b])
        ]
        amids = [
            {"type": "amid", "c": c, "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for c in people
            for a, b in pairs
            if a < b
            and {order[a], order[b]}
            == {
                seat
                for seat in (
                    _reach(layout, size, order[c], "left", 1),
                    _reach(layout, size, order[c], "right", 1),
                )
                if seat is not None
            }
        ]
        rng.shuffle(anchors)
        rest = interleaved(rng, [sides, places, besides, aparts, amids])
        chosen = anchors[: rng.randint(1, 2)] if anchors else []
        for clue in rest + anchors[2:]:
            if self._forced(facts, chosen):
                break
            chosen.append(clue)
        if not self._forced(facts, chosen):
            return None
        for clue in rng.sample(chosen, len(chosen)):
            thinner = [kept for kept in chosen if kept is not clue]
            if self._forced(facts, thinner):
                chosen = thinner
        return chosen

    def _forced(self, facts, clues) -> bool:
        trial = dict(facts, clues=clues)
        found = all_solutions(
            _domains(trial), clue_objects(trial), _distinct(trial), limit=2
        )
        return len(found) == 1
