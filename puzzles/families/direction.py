"""Direction sense: a walk made of compass legs and turns.

The walk is replayed with exact coordinates. East is measured along the first
axis and north along the second, and a diagonal leg of d km changes each axis
by d * sqrt(2) / 2. So each coordinate is kept as a pair (a, b) standing for
a + b * sqrt(2) / 2, with a and b rational: two such numbers are equal only
when both parts match, because sqrt(2) is irrational. Nothing is rounded
until the distance is printed.

The compass word for a finishing point is the one an aptitude book uses: a
point exactly due north of home is "north", and anything in the quarter
between north and east is "north-east". The prompt says so, because a reader
could otherwise take "north-east" to mean a bearing of exactly 45 degrees.
"""

import random
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

from puzzles.core import NAMES, Generator, register

PHRASINGS = 3
ZERO = (Fraction(0), Fraction(0))

# Compass bearings, clockwise from north. A turn is a difference of bearings.
BEARINGS = {
    "north": 0,
    "north-east": 45,
    "east": 90,
    "south-east": 135,
    "south": 180,
    "south-west": 225,
    "west": 270,
    "north-west": 315,
}
AXIS = ("north", "east", "south", "west")

# One km travelled, as ((east_a, east_b), (north_a, north_b)).
STEPS = {
    "north": ((0, 0), (1, 0)),
    "north-east": ((0, 1), (0, 1)),
    "east": ((1, 0), (0, 0)),
    "south-east": ((0, 1), (0, -1)),
    "south": ((0, 0), (-1, 0)),
    "south-west": ((0, -1), (0, -1)),
    "west": ((-1, 0), (0, 0)),
    "north-west": ((0, -1), (0, 1)),
}

TURNS = {
    45: "turns 45 degrees to the right",
    90: "turns to the right",
    135: "turns 135 degrees to the right",
    180: "turns around",
    225: "turns 135 degrees to the left",
    270: "turns to the left",
    315: "turns 45 degrees to the left",
}

MOVES = {1: 2, 2: 3, 3: 4, 4: 6, 5: 8, 6: 10}
DIAGONAL_FROM = 4
KINDS = ("direction", "distance", "facing")

DIRECTION_RULE = (
    "Name the compass direction of the finishing point as seen from home: "
    "north, south, east or west when the finishing point is exactly due "
    "north, due south, due east or due west of home, and otherwise "
    "north-east, north-west, south-east or south-west according to the "
    "quarter it falls in. Answer with the direction word only, hyphenated "
    "like north-east."
)
DISTANCE_RULE = (
    "Give the straight-line distance in kilometres, rounded to 2 decimal "
    "places. Answer with the number only."
)
FACING_RULE = (
    "Answer with the compass direction only, hyphenated like north-east."
)
ROOT_NOTE = (
    "A diagonal leg of d km moves the walker d x 0.7071 km on each of its two "
    "axes, 0.7071 being root 2 / 2."
)


# --- exact arithmetic on a + b * sqrt(2) / 2 ------------------------------


def _pair(a, b) -> tuple:
    return (Fraction(a), Fraction(b))


def _add(one: tuple, other: tuple) -> tuple:
    return (one[0] + other[0], one[1] + other[1])


def _negated(pair: tuple) -> tuple:
    return (-pair[0], -pair[1])


def _square(pair: tuple) -> tuple:
    """(a + b*r/2)^2 where r = sqrt(2), which is again of the same shape."""
    a, b = pair
    return (a * a + b * b / 2, 2 * a * b)


def _sign(pair: tuple) -> int:
    """The sign of a + b * sqrt(2) / 2, decided exactly."""
    a, b = pair
    if a == 0 and b == 0:
        return 0
    if a >= 0 and b >= 0:
        return 1
    if a <= 0 and b <= 0:
        return -1
    # One part each way: a + b*sqrt(2)/2 is positive exactly when a^2 beats
    # b^2 / 2 on the side that a sits. The two can never be equal, since
    # sqrt(2) is irrational and both parts are non-zero rationals.
    bigger = 2 * a * a > b * b
    if a > 0:
        return 1 if bigger else -1
    return -1 if bigger else 1


def _value(pair: tuple) -> Decimal:
    """The pair as a Decimal, at whatever precision the context allows."""
    a, b = pair
    root = Decimal(2).sqrt()
    return (
        Decimal(a.numerator) / Decimal(a.denominator)
        + Decimal(b.numerator) / Decimal(b.denominator) * root / 2
    )


def _text(pair: tuple) -> str:
    """A pair written out, to at most 4 decimal places."""
    with localcontext() as ctx:
        ctx.prec = 60
        return _trimmed(_value(pair))


def _trimmed(number: Decimal) -> str:
    text = f"{number.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP):f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _signed(pair: tuple) -> str:
    text = _text(pair)
    return text if text.startswith("-") else f"+{text}"


# --- the walk -------------------------------------------------------------


def _leg(direction: str, km) -> tuple:
    east, north = STEPS[direction]
    distance = Fraction(km)
    return (
        (distance * east[0], distance * east[1]),
        (distance * north[0], distance * north[1]),
    )


def _walk(moves: list) -> tuple:
    """The finishing point as (east, north), both exact."""
    east, north = ZERO, ZERO
    for move in moves:
        step_east, step_north = _leg(move["dir"], move["km"])
        east, north = _add(east, step_east), _add(north, step_north)
    return east, north


def _compass(east: tuple, north: tuple) -> str | None:
    """The compass word for a point, by the rule the prompt states."""
    across, up = _sign(east), _sign(north)
    if across == 0 and up == 0:
        return None
    if across == 0:
        return "north" if up > 0 else "south"
    if up == 0:
        return "east" if across > 0 else "west"
    return f"{'north' if up > 0 else 'south'}-{'east' if across > 0 else 'west'}"


def _squared_distance(east: tuple, north: tuple) -> tuple:
    return _add(_square(east), _square(north))


def _distance(east: tuple, north: tuple) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        return +_value(_squared_distance(east, north)).sqrt()


def _two_places(number: Decimal) -> str:
    return f"{number.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):f}"


def _on_a_rounding_edge(number: Decimal) -> bool:
    """Is the distance a hair from the half-way point between two answers?"""
    with localcontext() as ctx:
        ctx.prec = 60
        scaled = number * 100
        below = scaled.to_integral_value(rounding=ROUND_FLOOR)
        return abs(scaled - below - Decimal("0.5")) < Decimal("1e-30")


def _answer(facts: dict) -> str | None:
    kind = facts["question"]["type"]
    if kind == "facing":
        return facts["moves"][-1]["dir"]
    east, north = _walk(facts["moves"])
    if kind == "direction":
        return _compass(east, north)
    if _sign(east) == 0 and _sign(north) == 0:
        return "0.00"
    return _two_places(_distance(east, north))


def _has_diagonal(facts: dict) -> bool:
    return any(move["dir"] not in AXIS for move in facts["moves"])


# --- wording --------------------------------------------------------------


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _first_move(name: str, direction: str, km) -> tuple:
    return (
        f"{name} starts from home and walks {km} km towards the {direction}",
        f"{name} sets out from home, going {km} km to the {direction}",
        f"starting from home, {name} travels {km} km in the {direction} direction",
    )


def _later_move(name: str, direction: str, km) -> tuple:
    return (
        f"{name} then walks {km} km towards the {direction}",
        f"from there {name} goes {km} km to the {direction}",
        f"next {name} travels {km} km in the {direction} direction",
    )


def _turning_move(name: str, turn: str, km) -> tuple:
    return (
        f"{name} then {turn} and walks {km} km",
        f"{name} now {turn} and covers another {km} km",
        f"after that {name} {turn}, going {km} km further",
    )


def _move_text(facts: dict, index: int) -> str:
    moves = facts["moves"]
    move = moves[index]
    name, say = facts["walker"], move["say"]
    if index == 0:
        return _first_move(name, move["dir"], move["km"])[say % PHRASINGS]
    if not move["rel"]:
        return _later_move(name, move["dir"], move["km"])[say % PHRASINGS]
    turn = TURNS[(BEARINGS[move["dir"]] - BEARINGS[moves[index - 1]["dir"]]) % 360]
    return _turning_move(name, turn, move["km"])[say % PHRASINGS]


def _question_text(facts: dict) -> str:
    question = facts["question"]
    name, say = facts["walker"], question["say"] % PHRASINGS
    if question["type"] == "direction":
        asked = (
            f"In which direction is {name} now from home?",
            f"{name}'s finishing point lies in which direction from home?",
            f"Relative to home, in which direction has {name} ended up?",
        )
        return f"{asked[say]} {DIRECTION_RULE}"
    if question["type"] == "distance":
        asked = (
            f"How far is {name} from home in a straight line?",
            f"What is the straight-line distance from home to {name}'s "
            f"finishing point?",
            f"As the crow flies, how far from home is {name} now?",
        )
        return f"{asked[say]} {DISTANCE_RULE}"
    asked = (
        f"Which direction is {name} facing at the end of the walk?",
        f"In which direction is {name} walking on the last leg?",
        f"At the end of the walk, {name} is heading in which direction?",
    )
    return f"{asked[say]} {FACING_RULE}"


def _offset_sentence(east: tuple, north: tuple) -> str:
    parts = []
    up, across = _sign(north), _sign(east)
    if up:
        side = "north" if up > 0 else "south"
        shown = north if up > 0 else _negated(north)
        parts.append(f"{_text(shown)} km {side}")
    if across:
        side = "east" if across > 0 else "west"
        shown = east if across > 0 else _negated(east)
        parts.append(f"{_text(shown)} km {side}")
    if not parts:
        return "The finish is home itself."
    return f"So the finish is {' and '.join(parts)} of home."


# --- traces ---------------------------------------------------------------


def _coordinate_lines(facts: dict) -> list:
    lines = [
        "Put home at (0, 0), with the first number measuring east and the "
        "second measuring north."
    ]
    if _has_diagonal(facts):
        lines.append(ROOT_NOTE)
    east, north = ZERO, ZERO
    for number, move in enumerate(facts["moves"], start=1):
        step_east, step_north = _leg(move["dir"], move["km"])
        east, north = _add(east, step_east), _add(north, step_north)
        lines.append(
            f"Leg {number}, {move['km']} km {move['dir']}: "
            f"({_text(east)}, {_text(north)})."
        )
    lines.append(_offset_sentence(east, north))
    return lines


def _leg_lines(facts: dict) -> list:
    lines = [
        "Settle the two axes separately, counting north and east as positive "
        "and south and west as negative."
    ]
    if _has_diagonal(facts):
        lines.append(ROOT_NOTE)
    east, north = ZERO, ZERO
    northward, eastward = [], []
    for number, move in enumerate(facts["moves"], start=1):
        step_east, step_north = _leg(move["dir"], move["km"])
        if step_north != ZERO:
            northward.append(f"{_signed(step_north)} (leg {number})")
        if step_east != ZERO:
            eastward.append(f"{_signed(step_east)} (leg {number})")
        east, north = _add(east, step_east), _add(north, step_north)
    lines.append(
        f"North axis: {', '.join(northward)} = {_text(north)}."
        if northward
        else "North axis: no leg goes north or south, so 0."
    )
    lines.append(
        f"East axis: {', '.join(eastward)} = {_text(east)}."
        if eastward
        else "East axis: no leg goes east or west, so 0."
    )
    lines.append(_offset_sentence(east, north))
    return lines


def _facing_bearing_lines(facts: dict) -> list:
    moves = facts["moves"]
    lines = [
        "Track the bearing, measured clockwise from north: north is 0, east "
        "is 90, south is 180 and west is 270."
    ]
    lines.append(f"Leg 1 is {moves[0]['dir']}, bearing {BEARINGS[moves[0]['dir']]}.")
    for number, move in enumerate(moves[1:], start=2):
        before = BEARINGS[moves[number - 2]["dir"]]
        turn = (BEARINGS[move["dir"]] - before) % 360
        # A left turn takes the bearing down, so show it as a subtraction;
        # "180 + 225 = 45" would read as arithmetic that does not hold.
        change = turn if turn <= 180 else turn - 360
        raw = before + change
        sum_text = f"{before} {'+' if change >= 0 else '-'} {abs(change)} = {raw}"
        if not 0 <= raw < 360:
            whole = "taking out" if raw >= 360 else "adding"
            sum_text += f", which is {raw % 360} after {whole} a whole turn"
        lines.append(f"Leg {number}: {TURNS[turn]}, so {sum_text}: {move['dir']}.")
    return lines


def _facing_word_lines(facts: dict) -> list:
    moves = facts["moves"]
    lines = [f"The walk starts off towards the {moves[0]['dir']}."]
    for number, move in enumerate(moves[1:], start=2):
        before = moves[number - 2]["dir"]
        turn = TURNS[(BEARINGS[move["dir"]] - BEARINGS[before]) % 360]
        lines.append(
            f"Leg {number}: facing {before}, the walker {turn}, which points "
            f"{move['dir']}."
        )
    return lines


def _closing(facts: dict, answer: str) -> list:
    question = facts["question"]
    name = facts["walker"]
    if question["type"] == "facing":
        return [f"At the end {name} is heading {answer}."]
    east, north = _walk(facts["moves"])
    if question["type"] == "direction":
        if "-" in answer:
            first, second = answer.split("-")
            return [
                f"Being both {first} of home and {second} of home, the "
                f"finishing point lies {answer} of home."
            ]
        return [f"That is exactly due {answer} of home."]
    across = east if _sign(east) >= 0 else _negated(east)
    up = north if _sign(north) >= 0 else _negated(north)
    return [
        f"Distance = root({_text(across)}^2 + {_text(up)}^2) = "
        f"root({_text(_squared_distance(east, north))}) = {answer} km."
    ]


@register
class Direction(Generator):
    name = "direction"
    levels = range(1, 7)
    styles = ("coordinates", "legs")

    def solve(self, facts: dict) -> set[str]:
        answer = _answer(facts)
        return set() if answer is None else {answer}

    def _prompt(self, facts: dict) -> str:
        lead = (
            "Every direction named below is a compass direction, and every "
            "turn is relative to the direction last walked."
        )
        story = " ".join(
            f"{_capitalised(_move_text(facts, index))}."
            for index in range(len(facts["moves"]))
        )
        return f"{lead}\n{story}\n{_question_text(facts)}"

    def _trace(self, facts: dict, style: str) -> str:
        kind = facts["question"]["type"]
        if kind == "facing":
            lines = (
                _facing_bearing_lines(facts)
                if style == "coordinates"
                else _facing_word_lines(facts)
            )
        elif style == "coordinates":
            lines = _coordinate_lines(facts)
        else:
            lines = _leg_lines(facts)
        answer = _answer(facts)
        lines = lines + _closing(facts, answer) + [f"ANSWER: {answer}"]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        count = MOVES[level]
        directions = AXIS if level < DIAGONAL_FROM else tuple(BEARINGS)
        kind = rng.choice(KINDS)
        moves = []
        previous = None
        for index in range(count):
            direction = rng.choice([d for d in directions if d != previous])
            moves.append(
                {
                    "dir": direction,
                    "km": rng.randint(1, 12 if level < DIAGONAL_FROM else 20),
                    "rel": index > 0 and (kind == "facing" or rng.random() < 0.5),
                    "say": rng.randrange(PHRASINGS),
                }
            )
            previous = direction
        facts = {
            "walker": rng.choice(NAMES),
            "moves": moves,
            "question": {"type": kind, "say": rng.randrange(PHRASINGS)},
        }
        east, north = _walk(moves)
        if kind != "facing" and _sign(east) == 0 and _sign(north) == 0:
            return None  # the walk came home: no direction, no distance
        if kind == "distance" and _on_a_rounding_edge(_distance(east, north)):
            return None  # too close to call at 2 decimal places
        return facts
