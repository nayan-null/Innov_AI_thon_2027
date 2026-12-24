"""Word problems that come down to two or three linear equations.

Three settings share one engine: ages now and in n years, counts of coins of
two or three denominations, and counts of animals or vehicles told through their
heads and their legs or wheels. A puzzle is drawn by choosing the answer first
-- the actual counts or ages -- and then writing down facts that are true of it,
so every number in the prompt is a stated input and none of it is guessed.

`solve` knows nothing of that. It brute-forces the non-negative integers, one
unknown at a time, and the search is complete because every puzzle carries one
equation whose coefficients are all 1 (the heads, the number of coins, the sum
of the ages): any solution at all has its unknowns summing to that constant, so
nothing outside the searched box can satisfy the system. A draw is kept only if
exactly one assignment survives.

The trace is produced by exact integer row arithmetic over the same equations,
in one of two styles -- combining whole equations, or substituting one unknown
out -- so every sum, product and quotient printed in it is one that was really
computed. `substitution` needs an unknown whose coefficient is 1 at each stage;
when the draw does not offer one it raises `NeedsSplit` and the puzzle is drawn
again.
"""

import random
from fractions import Fraction
from math import gcd

from puzzles.core import NAMES, Generator, NeedsSplit, and_list, register

PHRASINGS = 3

# Coins: rupee denominations, so every value in the puzzle is a whole rupee.
DENOMINATIONS = (1, 2, 5, 10, 20)
CONTAINERS = ("purse", "cash box", "money bag", "till", "tin")

# Animals and vehicles, each with the number of legs or wheels one of them has.
HERDS = (
    {
        "kinds": (("hens", "hen", 2), ("goats", "goat", 4)),
        "place": "a farmyard", "heads": "animals", "legs": "legs",
    },
    {
        "kinds": (("ducks", "duck", 2), ("cows", "cow", 4)),
        "place": "a village pen", "heads": "animals", "legs": "legs",
    },
    {
        "kinds": (("pigeons", "pigeon", 2), ("dogs", "dog", 4)),
        "place": "an animal shelter", "heads": "animals", "legs": "legs",
    },
    {
        "kinds": (("bicycles", "bicycle", 2), ("cars", "car", 4)),
        "place": "a parking lot", "heads": "vehicles", "legs": "wheels",
    },
    {
        "kinds": (("stools", "stool", 3), ("chairs", "chair", 4)),
        "place": "a carpenter's shop", "heads": "pieces of furniture",
        "legs": "legs",
    },
    {
        "kinds": (
            ("bicycles", "bicycle", 2), ("tricycles", "tricycle", 3),
            ("cars", "car", 4),
        ),
        "place": "a parking lot", "heads": "vehicles", "legs": "wheels",
    },
    {
        "kinds": (
            ("hens", "hen", 2), ("goats", "goat", 4), ("spiders", "spider", 8),
        ),
        "place": "a pet shop", "heads": "creatures", "legs": "legs",
    },
)

# The largest each unknown may be, by level, and the cap on their sum. The sum
# bounds the search, so it is what keeps `solve` quick.
TOPS = {1: 14, 2: 24, 3: 40, 4: 14, 5: 18, 6: 24}
SUM_CAP = {2: 120, 3: 60}
AHEAD = 12  # the most years a puzzle looks forward or back


# --------------------------------------------------------------------------
# the unknowns


def _labels(facts) -> list[str]:
    """What each unknown counts, as a noun phrase for the prompt."""
    scenario = facts["scenario"]
    if scenario == "ages":
        return [f"{person}'s present age" for person in facts["people"]]
    if scenario == "coins":
        return [f"{coin}-rupee coins" for coin in facts["coins"]]
    return [kind[0] for kind in facts["kinds"]]


def _size(facts) -> int:
    return len(_labels(facts))


def _weights(facts) -> list[int]:
    """What one of each unknown is worth: rupees, or legs and wheels."""
    if facts["scenario"] == "coins":
        return list(facts["coins"])
    return [kind[2] for kind in facts["kinds"]]


def _symbols(facts) -> list[str]:
    """One letter per unknown, never `x`, which the trace uses for times."""
    scenario = facts["scenario"]
    if scenario == "ages":
        letters = [person[0].lower() for person in facts["people"]]
    elif scenario == "coins":
        letters = ["a", "b", "c"][: _size(facts)]
    else:
        letters = [kind[0][0] for kind in facts["kinds"]]
    if len(set(letters)) == len(letters) and "x" not in letters:
        return letters
    return ["p", "q", "r"][: _size(facts)]


def _meaning(facts, index: int) -> str:
    """How the opening line of the trace introduces one symbol."""
    scenario = facts["scenario"]
    if scenario == "ages":
        return f"{facts['people'][index]}'s age now in years"
    return f"the number of {_labels(facts)[index]}"


# --------------------------------------------------------------------------
# the equations


def _coeffs(facts, equation: dict) -> tuple[list[int], int]:
    """One equation as integer coefficients and a constant, from its inputs."""
    size = _size(facts)
    kind = equation["type"]
    if kind == "total":
        return [1] * size, equation["n"]
    if kind == "value":
        return _weights(facts), equation["v"]
    coeffs = [0] * size
    coeffs[equation["a"]] = 1
    if kind == "diff":
        coeffs[equation["b"]] = -1
        const = equation["d"]
    else:
        coeffs[equation["b"]] = -equation["k"]
        shift = equation["n"] * (equation["k"] - 1) if kind != "times" else 0
        const = shift if kind != "times_ago" else -shift
    return _leading(coeffs, const)


def _leading(coeffs: list[int], const: int) -> tuple[list[int], int]:
    """The same equation written so that its first term is not a minus.

    "4a - k = 0" rather than "-4a + k = 0": the relation may name the larger
    quantity first, and an equation that opens on a minus sign is harder to
    read in every line that follows it.
    """
    first = next((coeff for coeff in coeffs if coeff), 1)
    if first > 0:
        return coeffs, const
    return [-coeff for coeff in coeffs], -const


def _system(facts) -> list[tuple[list[int], int]]:
    return [_coeffs(facts, equation) for equation in facts["equations"]]


def _solutions(facts) -> list[tuple[int, ...]]:
    """Every assignment of non-negative integers that satisfies the system.

    The unknowns are taken one at a time, and an equation is tested as soon as
    the last unknown it mentions has a value, which is what keeps the walk
    small. `bound` caps their sum; see the module docstring for why no solution
    can lie outside it.
    """
    size = _size(facts)
    bound = facts["bound"]
    buckets: list[list[tuple[list[int], int]]] = [[] for _ in range(size)]
    for coeffs, const in _system(facts):
        last = max((index for index, c in enumerate(coeffs) if c), default=0)
        buckets[last].append((coeffs, const))
    found: list[tuple[int, ...]] = []
    values = [0] * size

    def walk(index: int, left: int) -> None:
        if index == size:
            found.append(tuple(values))
            return
        for value in range(left + 1):
            values[index] = value
            if all(
                sum(coeffs[spot] * values[spot] for spot in range(index + 1)) == const
                for coeffs, const in buckets[index]
            ):
                walk(index + 1, left - value)
        values[index] = 0

    walk(0, bound)
    return found


def _singular(facts) -> bool:
    """True if the equations do not pin one rational point: no clean working."""
    rows = [[*coeffs, const] for coeffs, const in _system(facts)]
    size = _size(facts)
    if len(rows) != size:
        return True
    work = [[Fraction(cell) for cell in row] for row in rows]
    for column in range(size):
        pivot = next(
            (index for index in range(column, size) if work[index][column]), None
        )
        if pivot is None:
            return True
        work[column], work[pivot] = work[pivot], work[column]
        for index in range(column + 1, size):
            factor = work[index][column] / work[column][column]
            work[index] = [
                cell - factor * above for cell, above in zip(work[index], work[column])
            ]
    return False


# --------------------------------------------------------------------------
# English


def _years(count: int) -> str:
    return "1 year" if count == 1 else f"{count} years"


def _ages_total(equation, facts):
    years = _years(equation["n"])
    return (
        f"their present ages add up to {years}",
        f"the sum of their present ages is {years}",
        f"their ages today come to {years} in total",
    )


def _ages_diff(equation, facts):
    elder = facts["people"][equation["a"]]
    younger = facts["people"][equation["b"]]
    years = _years(equation["d"])
    return (
        f"{elder} is {years} older than {younger}",
        f"{younger} is {years} younger than {elder}",
        f"{elder}'s age exceeds {younger}'s by {years}",
    )


def _ages_times(equation, facts):
    elder = facts["people"][equation["a"]]
    younger = facts["people"][equation["b"]]
    times = equation["k"]
    return (
        f"{elder} is now {times} times as old as {younger}",
        f"{younger}'s present age multiplied by {times} is {elder}'s present age",
        f"{elder}'s age today is {times} times {younger}'s",
    )


def _ages_times_in(equation, facts):
    elder = facts["people"][equation["a"]]
    younger = facts["people"][equation["b"]]
    times, years = equation["k"], _years(equation["n"])
    return (
        f"in {years} {elder} will be {times} times as old as {younger}",
        f"{years} from now, {elder}'s age will be {times} times "
        f"{younger}'s age then",
        f"after {years} {elder} will be exactly {times} times as old as "
        f"{younger} is at that time",
    )


def _ages_times_ago(equation, facts):
    elder = facts["people"][equation["a"]]
    younger = facts["people"][equation["b"]]
    times, years = equation["k"], _years(equation["n"])
    return (
        f"{years} ago {elder} was {times} times as old as {younger}",
        f"{times} times {younger}'s age {years} ago was {elder}'s age then",
        f"{years} back, {elder} was exactly {times} times as old as "
        f"{younger} was at that time",
    )


def _count_total(equation, facts):
    number = equation["n"]
    if facts["scenario"] == "coins":
        where = facts["container"]
        return (
            f"there are {number} coins in the {where} in all",
            f"the {where} holds {number} coins altogether",
            f"{number} coins lie in the {where}",
        )
    heads = facts["heads"]
    return (
        f"there are {number} {heads} in all",
        f"the {heads} number {number} altogether",
        f"{number} {heads} are there in total",
    )


def _count_value(equation, facts):
    total = equation["v"]
    if facts["scenario"] == "coins":
        where = facts["container"]
        return (
            f"the coins come to {total} rupees altogether",
            f"the money in the {where} is {total} rupees",
            f"the {where} holds {total} rupees in all",
        )
    legs = facts["legs"]
    return (
        f"between them they have {total} {legs}",
        f"the {legs} number {total} in all",
        f"{total} {legs} can be counted in all",
    )


def _count_diff(equation, facts):
    more = _labels(facts)[equation["a"]]
    fewer = _labels(facts)[equation["b"]]
    number = equation["d"]
    return (
        f"there are {number} more {more} than {fewer}",
        f"the {more} outnumber the {fewer} by {number}",
        f"there are {number} fewer {fewer} than {more}",
    )


def _count_times(equation, facts):
    many = _labels(facts)[equation["a"]]
    few = _labels(facts)[equation["b"]]
    times = equation["k"]
    return (
        f"there are {times} times as many {many} as {few}",
        f"the {many} are {times} times as numerous as the {few}",
        f"for every one of the {few} there are {times} of the {many}",
    )


WORDINGS = {
    "ages": {
        "total": _ages_total,
        "diff": _ages_diff,
        "times": _ages_times,
        "times_in": _ages_times_in,
        "times_ago": _ages_times_ago,
    },
    "counts": {
        "total": _count_total,
        "value": _count_value,
        "diff": _count_diff,
        "times": _count_times,
    },
}


def _english(facts, equation) -> str:
    table = WORDINGS["ages" if facts["scenario"] == "ages" else "counts"]
    return table[equation["type"]](equation, facts)[equation["say"]]


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _setting(facts) -> str:
    scenario = facts["scenario"]
    if scenario == "ages":
        people = facts["people"]
        sayings = (
            f"{and_list(people)} are {len(people)} friends.",
            f"{and_list(people)} live on the same street.",
            f"{and_list(people)} belong to one family.",
        )
    elif scenario == "coins":
        coins = and_list(f"{coin}-rupee coins" for coin in facts["coins"])
        where, holder = facts["container"], facts["holder"]
        sayings = (
            f"{holder}'s {where} holds only {coins}, and nothing else.",
            f"{holder} keeps only {coins} in a {where}.",
            f"Inside {holder}'s {where} there are only {coins}.",
        )
    else:
        kinds = and_list(kind[0] for kind in facts["kinds"])
        place, legs = facts["place"], facts["legs"]
        counted = and_list(
            f"{kind[0]} have {kind[2]} {legs} each" for kind in facts["kinds"]
        )
        sayings = (
            f"{_capitalised(place)} holds only {kinds}. {_capitalised(counted)}.",
            f"There is nothing in {place} but {kinds}, and {counted}.",
            f"{_capitalised(place)} contains {kinds} and nothing else; {counted}.",
        )
    return sayings[facts["say"]]


def _question_text(facts) -> str:
    asked = facts["ask"]
    scenario = facts["scenario"]
    if scenario == "ages":
        person = facts["people"][asked]
        return (
            f"How old is {person} now, in years? "
            f"Answer with the age in years only."
        )
    if scenario == "coins":
        coin = facts["coins"][asked]
        return (
            f"How many {coin}-rupee coins are there? "
            f"Answer with the number of coins only."
        )
    plural = facts["kinds"][asked][0]
    return f"How many {plural} are there? Answer with the number of {plural} only."


def _closing(facts, answer: str) -> str:
    asked = facts["ask"]
    scenario = facts["scenario"]
    if scenario == "ages":
        return f"{facts['people'][asked]} is {answer} years old now."
    one = answer == "1"
    there = "There is" if one else "There are"
    if scenario == "coins":
        coin = facts["coins"][asked]
        return f"{there} {answer} {coin}-rupee coin{'' if one else 's'}."
    plural, singular = facts["kinds"][asked][0], facts["kinds"][asked][1]
    return f"{there} {answer} {singular if one else plural}."


# --------------------------------------------------------------------------
# rendering the algebra


def _term(coeff: int, symbol: str, first: bool) -> str:
    body = symbol if abs(coeff) == 1 else f"{abs(coeff)}{symbol}"
    if first:
        return body if coeff > 0 else f"-{body}"
    return f" + {body}" if coeff > 0 else f" - {body}"


def _side(coeffs, symbols, const: int = 0) -> str:
    """A linear expression: "22 - 2g", or "h + g" when there is no constant."""
    parts = []
    first = True
    if const:
        parts.append(str(const))
        first = False
    for coeff, symbol in zip(coeffs, symbols):
        if coeff:
            parts.append(_term(coeff, symbol, first))
            first = False
    return "".join(parts) or "0"


def _equation(coeffs, const: int, symbols) -> str:
    return f"{_side(coeffs, symbols)} = {const}"


def _product(coeff: int, value: int) -> str:
    return str(value) if abs(coeff) == 1 else f"{abs(coeff)} x {value}"


def _sum_text(coeffs, values, symbols, const: int = 0) -> str:
    """The same expression with numbers in: "22 - 2 x 6"."""
    parts = []
    first = True
    if const:
        parts.append(str(const))
        first = False
    for coeff, value in zip(coeffs, values):
        if not coeff:
            continue
        shown = _product(coeff, value)
        if first:
            parts.append(shown if coeff > 0 else f"-{shown}")
        else:
            parts.append(f" + {shown}" if coeff > 0 else f" - {shown}")
        first = False
    return "".join(parts) or "0"


def _value_of(coeffs, values, const: int = 0) -> int:
    return const + sum(coeff * value for coeff, value in zip(coeffs, values))


class _Row:
    """One equation of the working, with the number the trace calls it by."""

    def __init__(self, coeffs: list[int], const: int, number: int):
        self.coeffs = coeffs
        self.const = const
        self.number = number

    def holds(self) -> list[int]:
        return [index for index, coeff in enumerate(self.coeffs) if coeff]

    def text(self, symbols) -> str:
        return _equation(self.coeffs, self.const, symbols)


def _times(count: int, what: str) -> str:
    return what if count == 1 else f"{count} times {what}"


def _combine(
    target: _Row, pivot: _Row, spot: int, number: int
) -> tuple[_Row, int, int]:
    """target x mr - pivot x mp, chosen so the unknown at `spot` drops out."""
    a, b = target.coeffs[spot], pivot.coeffs[spot]
    share = gcd(abs(a), abs(b))
    mr = abs(b) // share
    mp = (a // share) * (1 if b > 0 else -1)
    coeffs = [
        mr * here - mp * there for here, there in zip(target.coeffs, pivot.coeffs)
    ]
    return _Row(coeffs, mr * target.const - mp * pivot.const, number), mr, mp


def _eliminated(target, pivot, spot, made, mr, mp, symbols) -> str:
    """The sentence for one row combination; every number in it was computed."""
    verb = "Subtracting" if mp > 0 else "Adding"
    joining = "from" if mp > 0 else "to"
    amount = _times(abs(mp), f"equation {pivot.number}")
    if mr == 1:
        opening = f"{verb} {amount} {joining} equation {target.number}"
    else:
        doing = "subtracting" if mp > 0 else "adding"
        opening = (
            f"Multiplying equation {target.number} by {mr} and {doing} {amount}"
        )
    return (
        f"{opening} clears {symbols[spot]}: equation {made.number} is "
        f"{made.text(symbols)}."
    )


def _substituted(target, expression, spot, made, symbols) -> str:
    """The sentence for substituting one unknown out, with the expansion shown."""
    const, coeffs = expression
    a = target.coeffs[spot]
    bracket = _side(coeffs, symbols, const)
    parts = []
    first = True
    for index, coeff in enumerate(target.coeffs):
        if not coeff:
            continue
        if index == spot:
            size = "" if abs(a) == 1 else str(abs(a))
            group = f"{size}({bracket})"
            if first:
                parts.append(group if a > 0 else f"-{group}")
            else:
                parts.append(f"{' + ' if a > 0 else ' - '}{group}")
        else:
            parts.append(_term(coeff, symbols[index], first))
        first = False
    opened = f"{''.join(parts)} = {target.const}"
    carried = a * const
    middle = f"{_side(made.coeffs, symbols, carried)} = {target.const}"
    tidy = f"equation {made.number} is {made.text(symbols)}"
    head = f"Putting that into equation {target.number}: {opened}"
    if carried:
        return f"{head}, that is {middle}, so {tidy}."
    return f"{head}, so {tidy}."


def _read_off(
    row: _Row, spot: int, values, symbols, style: str, last: bool = False
) -> tuple[str, int]:
    """Solve one row for the unknown at `spot`, with every other value known."""
    coeff = row.coeffs[spot]
    others = [c if index != spot else 0 for index, c in enumerate(row.coeffs)]
    moved = [-c for c in others]
    right = _value_of(moved, values, row.const)
    assert right % coeff == 0, "the system does not have an integer solution"
    value = right // coeff
    shown = f"{_side([coeff], [symbols[spot]])}"
    arithmetic = _sum_text(moved, values, symbols, row.const)
    if arithmetic != str(right):
        arithmetic = f"{arithmetic} = {right}"
    if last:
        opening = f"Equation {row.number} is down to one unknown:"
    elif style == "elimination":
        opening = f"Equation {row.number} then gives"
    else:
        opening = f"Back in equation {row.number}:"
    if coeff == 1:
        return f"{opening} {symbols[spot]} = {arithmetic}.", value
    if coeff < 0:
        # "-2k = -22, so k = -22 / -2" is true but nobody divides like that.
        flipped = _side([-coeff], [symbols[spot]])
        if coeff == -1:
            return (
                f"{opening} {shown} = {arithmetic}, that is "
                f"{symbols[spot]} = {value}.",
                value,
            )
        return (
            f"{opening} {shown} = {arithmetic}, that is {flipped} = {-right}, so "
            f"{symbols[spot]} = {-right} / {-coeff} = {value}.",
            value,
        )
    return (
        f"{opening} {shown} = {arithmetic}, so {symbols[spot]} = {right} / {coeff}"
        f" = {value}.",
        value,
    )


def _check_line(facts, values, symbols) -> str:
    """One line that puts the answer back into every stated equation."""
    shown = [
        f"{_sum_text(coeffs, values, symbols)} = {_value_of(coeffs, values)}"
        for coeffs, const in _system(facts)
    ]
    return f"Check: {and_list(shown)}."


def _pivot(rows: list[_Row], style: str) -> tuple[int, int]:
    """Which row to use, and which unknown it clears, at this stage."""
    best = None
    for place, row in enumerate(rows):
        for spot in row.holds():
            if style == "substitution" and abs(row.coeffs[spot]) != 1:
                continue
            rank = (abs(row.coeffs[spot]) != 1, len(row.holds()), place, spot)
            if best is None or rank < best[0]:
                best = (rank, place, spot)
    if best is None:
        raise NeedsSplit("no unknown can be cleared without fractions")
    return best[1], best[2]


def _working(facts, style: str) -> tuple[list[str], list[int]]:
    """The whole write-up, and the values it ends on, by exact integer steps."""
    size = _size(facts)
    symbols = _symbols(facts)
    rows = [
        _Row(list(coeffs), const, number)
        for number, (coeffs, const) in enumerate(_system(facts), start=1)
    ]
    lines = [f"Equation {row.number}: {row.text(symbols)}." for row in rows]
    used: list[tuple[_Row, int]] = []
    made = len(rows)
    while len(rows) > 1:
        place, spot = _pivot(rows, style)
        pivot = rows[place]
        rest = [row for index, row in enumerate(rows) if index != place]
        told = False
        if style == "substitution":
            coeff = pivot.coeffs[spot]
            const = pivot.const * coeff
            coeffs = [
                -c * coeff if index != spot else 0
                for index, c in enumerate(pivot.coeffs)
            ]
            told = not any(coeffs)
            lines.append(
                f"Equation {pivot.number} gives {symbols[spot]} = "
                f"{_side(coeffs, symbols, const)}."
            )
        if all(not row.coeffs[spot] for row in rest):
            raise NeedsSplit(f"nothing to clear {symbols[spot]} from")
        fresh = []
        for row in rest:
            if not row.coeffs[spot]:
                fresh.append(row)
                continue
            made += 1
            built, mr, mp = _combine(row, pivot, spot, made)
            if style == "substitution":
                lines.append(_substituted(row, (const, coeffs), spot, built, symbols))
            else:
                lines.append(_eliminated(row, pivot, spot, built, mr, mp, symbols))
            fresh.append(built)
        used.append((pivot, spot, told))
        rows = fresh
    (last,) = rows
    holds = last.holds()
    if len(holds) != 1:
        raise NeedsSplit("the working does not end on a single unknown")
    values = [0] * size
    sentence, value = _read_off(last, holds[0], values, symbols, style, last=True)
    lines.append(sentence)
    values[holds[0]] = value
    for row, spot, told in reversed(used):
        sentence, value = _read_off(row, spot, values, symbols, style)
        if not told:
            lines.append(sentence)
        values[spot] = value
    lines.append(_check_line(facts, values, symbols))
    return lines, values


# --------------------------------------------------------------------------


@register
class AgeCoinLegs(Generator):
    """Ages, coins and legs.

    The unknowns are quantities, not a cast of people, so the level sets how
    many equations there are -- two up to level 3 and three above it -- and how
    large the numbers grow, rather than a count of names.
    """

    name = "age_coin_legs"
    levels = range(1, 7)
    styles = ("elimination", "substitution")
    attempts = 200

    def solve(self, facts: dict) -> set[str]:
        """Brute-force the equations; see the module docstring on completeness."""
        asked = facts["ask"]
        return {str(solution[asked]) for solution in _solutions(facts)}

    def _prompt(self, facts: dict) -> str:
        told = [
            _capitalised(_english(facts, equation))
            for equation in facts["equations"]
        ]
        story = " ".join(f"{sentence}." for sentence in told)
        return f"{_setting(facts)} {story}\n{_question_text(facts)}"

    def _trace(self, facts: dict, style: str) -> str:
        symbols = _symbols(facts)
        opening = and_list(
            f"{symbol} be {_meaning(facts, index)}"
            for index, symbol in enumerate(symbols)
        )
        lines, values = _working(facts, style)
        answer = str(values[facts["ask"]])
        return "\n".join(
            [f"Let {opening}.", *lines, _closing(facts, answer), f"ANSWER: {answer}"]
        )

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = 2 if level <= 3 else 3
        top = TOPS[level]
        scenario = rng.choice(("ages", "coins", "legs"))
        facts = {"scenario": scenario, "say": rng.randrange(PHRASINGS)}
        if scenario == "ages":
            facts["people"] = rng.sample(NAMES, size)
        elif scenario == "coins":
            facts["coins"] = sorted(rng.sample(DENOMINATIONS, size))
            facts["container"] = rng.choice(CONTAINERS)
            facts["holder"] = rng.choice(NAMES)
        else:
            herds = [herd for herd in HERDS if len(herd["kinds"]) == size]
            herd = rng.choice(herds)
            facts["kinds"] = [list(kind) for kind in herd["kinds"]]
            facts["place"] = herd["place"]
            facts["heads"] = herd["heads"]
            facts["legs"] = herd["legs"]
        least = 4 if scenario == "ages" else 2
        counts = [rng.randint(least, top) for _ in range(size)]
        if sum(counts) > SUM_CAP[size] or len(set(counts)) != size:
            return None
        equations = self._equations(rng, facts, counts, level, size)
        if equations is None:
            return None
        facts["equations"] = equations
        facts["bound"] = equations[0]["n"]
        facts["ask"] = rng.randrange(size)
        if _singular(facts):
            return None
        found = _solutions(facts)
        if found != [tuple(counts)]:
            return None
        return facts

    def _equations(self, rng, facts, counts, level, size) -> list | None:
        """The stated facts: a total, maybe a value, and enough relations."""
        def say():
            return rng.randrange(PHRASINGS)

        equations = [{"type": "total", "n": sum(counts), "say": say()}]
        if facts["scenario"] != "ages":
            equations.append(
                {
                    "type": "value",
                    "v": sum(
                        weight * count
                        for weight, count in zip(_weights(facts), counts)
                    ),
                    "say": say(),
                }
            )
        wanted = size - len(equations)
        if wanted < 0:
            return None
        pool = self._relations(rng, facts, counts, level, size)
        if len(pool) < wanted:
            return None
        return equations + rng.sample(pool, wanted)

    def _relations(self, rng, facts, counts, level, size) -> list:
        """Every true relation between two of the unknowns, with its phrasing."""
        def say():
            return rng.randrange(PHRASINGS)

        pool = []
        for a in range(size):
            for b in range(size):
                if a == b:
                    continue
                if counts[a] > counts[b]:
                    pool.append({
                        "type": "diff", "a": a, "b": b,
                        "d": counts[a] - counts[b], "say": say(),
                    })
                whole = counts[b] and counts[a] % counts[b] == 0
                if whole and counts[a] // counts[b] >= 2:
                    pool.append({
                        "type": "times", "a": a, "b": b,
                        "k": counts[a] // counts[b], "say": say(),
                    })
                if facts["scenario"] != "ages" or level < 3:
                    continue
                for ahead in range(1, AHEAD + 1):
                    later = counts[b] + ahead
                    if later and (counts[a] + ahead) % later == 0:
                        times = (counts[a] + ahead) // later
                        if times >= 2:
                            pool.append({
                                "type": "times_in", "a": a, "b": b,
                                "k": times, "n": ahead, "say": say(),
                            })
                    earlier = counts[b] - ahead
                    if earlier >= 1 and (counts[a] - ahead) % earlier == 0:
                        times = (counts[a] - ahead) // earlier
                        if times >= 2:
                            pool.append({
                                "type": "times_ago", "a": a, "b": b,
                                "k": times, "n": ahead, "say": say(),
                            })
        return pool
