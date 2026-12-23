"""Arithmetic: a chain of ratio, percentage, work-rate and speed/distance steps.

One puzzle is a pipeline. A starting quantity (a count of goods, a distance in
kilometres, or a job length in hours) passes through 2 to 7 steps, each of
which replaces it with a new quantity. Every value is carried as a
`fractions.Fraction`, so the answer is exact and the working printed in the
trace is the same arithmetic the solver did, never numbers written by hand.

Two rules keep each puzzle to one defensible answer:

* Each sentence acts on the latest value, and the sentence that picks one of
  two shares says which share is followed from here on. A percentage is always
  written as "increased by p%", "reduced by p%" or "p% of", never as the
  ambiguous "p% more than".
* The question names the unit, and so does the "Answer with" line. The answer
  is a bare number in that unit, which is what `evalkit.answers` normalises to.

Every intermediate value is a positive integer; only the last step may land on
a two-decimal value, and a draw whose exact answer needs more decimals than
that is rejected. See `_ok`.
"""

import random
from fractions import Fraction
from math import gcd

from puzzles.core import NAMES, Generator, register

PHRASINGS = 3

# (plural, singular) for the goods a count-flavoured chain moves around.
ITEMS = (
    ("parcels", "parcel"), ("crates", "crate"), ("cartons", "carton"),
    ("sacks", "sack"), ("envelopes", "envelope"), ("tins", "tin"),
    ("bundles", "bundle"), ("reels", "reel"), ("trays", "tray"),
    ("drums", "drum"), ("rolls", "roll"), ("cans", "can"),
)
PLACES = (
    "warehouse", "depot", "workshop", "packing unit", "sorting centre",
    "textile mill", "cold store", "printing press",
)
CITIES = (
    "Pune", "Nagpur", "Kochi", "Indore", "Jaipur", "Surat", "Patna",
    "Raipur", "Guwahati", "Madurai", "Bhopal", "Ranchi",
)
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")

PERCENTS = (5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80)
PRICES = (4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100)
SPEEDS = (
    4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 25, 30, 32, 36, 40, 45, 48, 50,
    60, 64, 72, 75, 80, 90, 100, 120,
)
HOURS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24)
ALONE = tuple(range(2, 151))
# a : b with the two sides coprime and unequal, so no ratio is a no-op.
RATIOS = tuple(
    (a, total - a)
    for total in range(3, 13)
    for a in range(1, total)
    if gcd(a, total - a) == 1 and a != total - a
)

# What each unit is called, and how a quantity in it reads.
SUBJECTS = {
    "count": "the number of {plural}",
    "money": "the amount",
    "km": "the distance",
    "hours": "the time",
    "kmph": "the speed",
}
POINTERS = {
    "count": "those {plural}",
    "money": "that amount",
    "km": "that distance",
    "hours": "that time",
    "kmph": "that speed",
}
UNIT_WORDS = {"money": "rupees", "km": "km", "hours": "hours", "kmph": "km/h"}

# Values that start a chain: round numbers, so the early steps divide cleanly.
START_VALUES = {
    "count": (
        120, 180, 240, 300, 360, 400, 420, 480, 500, 540, 600, 630, 720, 800,
        840, 900, 960, 1080, 1200, 1260, 1440, 1800, 2100, 2400,
    ),
    "km": (
        24, 30, 36, 40, 48, 60, 72, 80, 90, 96, 100, 120, 126, 144, 150, 180,
        200, 210, 240, 300, 360, 420,
    ),
    "hours": (6, 8, 10, 12, 15, 16, 18, 20, 24, 30, 36, 40, 48, 60, 72),
}
START_UNITS = ("count", "count", "count", "km", "km", "hours", "hours")

# The size a quantity in each unit must stay inside, so no step runs away.
BOUNDS = {
    "count": (4, 400_000),
    "money": (20, 8_000_000),
    "km": (3, 40_000),
    "hours": (1, 400),
    "kmph": (5, 300),
}

STEP_TYPES = (
    "pct_more", "pct_less", "pct_of", "ratio_part", "ratio_other",
    "unit_price", "km_to_hours", "hours_to_km", "km_to_kmph", "kmph_to_km",
    "work_pair",
)
# Two percentage steps in a row read as one dull step done twice, so a draw
# avoids them unless the current unit leaves nothing else.
GROUPS = {"pct_more": "percentage", "pct_less": "percentage", "pct_of": "percentage"}


def _group(kind: str | None) -> str | None:
    return GROUPS.get(kind, kind)


ALLOWED = {
    "count": ("pct_more", "pct_less", "pct_of", "ratio_part", "ratio_other", "unit_price"),
    "money": ("pct_more", "pct_less", "pct_of", "ratio_part"),
    "km": ("pct_more", "pct_less", "pct_of", "km_to_hours", "km_to_kmph"),
    "hours": ("pct_more", "pct_less", "pct_of", "work_pair", "hours_to_km"),
    "kmph": ("pct_more", "pct_less", "kmph_to_km"),
}


# --------------------------------------------------------------------------
# numbers


def _num(value: Fraction) -> str:
    """A positive exact value as a plain number, two decimal places at most.

    The written form is the one `evalkit.answers.normalise` maps to itself: no
    comma grouping, no unit, and no trailing zero after the point.
    """
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    hundredths = value * 100
    if hundredths.denominator != 1:
        raise ValueError(f"{value} needs more than 2 decimal places")
    whole, rest = divmod(hundredths.numerator, 100)
    return f"{whole}.{rest:02d}".rstrip("0")


def _fits(value: Fraction) -> bool:
    return value > 0 and (value * 100).denominator == 1


def _ok(value: Fraction, unit: str, final: bool) -> bool:
    """Is this a value a step may produce?

    Everything in the middle of a chain is a whole number, so that the trace
    never shows an awkward intermediate; the last step may land on two
    decimals, and nothing may need three.
    """
    if not _fits(value):
        return False
    if not final and value.denominator != 1:
        return False
    low, high = BOUNDS[unit]
    return low <= value <= high


# --------------------------------------------------------------------------
# the chain itself


def _apply(step: dict, value: Fraction, unit: str, item: tuple) -> tuple:
    """One step: the new value, the new unit and the new goods."""
    kind = step["type"]
    if kind == "pct_more":
        return value * (100 + step["p"]) / 100, unit, item
    if kind == "pct_less":
        return value * (100 - step["p"]) / 100, unit, item
    if kind == "pct_of":
        return value * step["p"] / 100, unit, item
    if kind == "ratio_part":
        return value * step["a"] / (step["a"] + step["b"]), unit, item
    if kind == "ratio_other":
        return value * step["b"] / step["a"], unit, tuple(step["item"])
    if kind == "unit_price":
        return value * step["k"], "money", item
    if kind == "km_to_hours":
        return value / step["s"], "hours", item
    if kind == "hours_to_km":
        return value * step["s"], "km", item
    if kind == "km_to_kmph":
        return value / step["t"], "kmph", item
    if kind == "kmph_to_km":
        return value * step["t"], "km", item
    if kind == "work_pair":
        return value * step["k"] / (value + step["k"]), unit, item
    raise ValueError(f"unknown step type {kind!r}")


def _walk(facts: dict) -> list[dict]:
    """Every step with the value, unit and goods either side of it."""
    start = facts["start"]
    value = Fraction(start["value"])
    unit = start["unit"]
    item = tuple(start["item"])
    out = []
    for step in facts["steps"]:
        after, unit_after, item_after = _apply(step, value, unit, item)
        out.append({
            "step": step,
            "before": value, "unit": unit, "item": item,
            "after": after, "unit_after": unit_after, "item_after": item_after,
        })
        value, unit, item = after, unit_after, item_after
    return out


def _end(facts: dict) -> tuple[Fraction, str, tuple]:
    """Where the chain finishes: value, unit and goods."""
    walk = _walk(facts)
    if not walk:
        start = facts["start"]
        return Fraction(start["value"]), start["unit"], tuple(start["item"])
    last = walk[-1]
    return last["after"], last["unit_after"], last["item_after"]


# --------------------------------------------------------------------------
# drawing a step


def _divides(value: Fraction, n: int) -> bool:
    return value % n == 0


def _viable(step: dict, value: Fraction, unit: str, item: tuple, final: bool) -> bool:
    kind = step["type"]
    # Both ratio steps are written out as "one part is ..." in the trace, so
    # the split has to be exact before the trace is asked to show it.
    if kind == "ratio_part" and not _divides(value, step["a"] + step["b"]):
        return False
    if kind == "ratio_other" and not _divides(value, step["a"]):
        return False
    if kind == "work_pair" and (value < 2 or value == step["k"]):
        return False
    after, unit_after, _ = _apply(step, value, unit, item)
    return _ok(after, unit_after, final)


def _candidates(
    kind: str, value: Fraction, unit: str, item: tuple, final: bool,
    names: list, spare: list | None,
) -> list[dict]:
    """Every parameter choice of this step type that keeps the chain clean."""
    if kind in ("pct_more", "pct_less", "pct_of"):
        drafts = [{"type": kind, "p": p} for p in PERCENTS]
    elif kind == "ratio_part":
        drafts = [
            {"type": kind, "a": a, "b": b, "x": names[0], "y": names[1]}
            for a, b in RATIOS
        ]
    elif kind == "ratio_other":
        if spare is None:
            return []
        drafts = [
            {"type": kind, "a": a, "b": b, "item": list(spare)} for a, b in RATIOS
        ]
    elif kind == "unit_price":
        drafts = [{"type": kind, "k": k} for k in PRICES]
    elif kind in ("km_to_hours", "hours_to_km"):
        drafts = [{"type": kind, "s": s} for s in SPEEDS]
    elif kind in ("km_to_kmph", "kmph_to_km"):
        drafts = [{"type": kind, "t": t} for t in HOURS]
    elif kind == "work_pair":
        drafts = [
            {"type": kind, "k": k, "x": names[0], "y": names[1]} for k in ALONE
        ]
    else:
        raise ValueError(f"unknown step type {kind!r}")
    return [draft for draft in drafts if _viable(draft, value, unit, item, final)]


# --------------------------------------------------------------------------
# English


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _subject(unit: str, item: tuple) -> str:
    return SUBJECTS[unit].format(plural=item[0])


def _pointer(unit: str, item: tuple) -> str:
    return POINTERS[unit].format(plural=item[0])


def _verb(unit: str) -> str:
    return "are" if unit == "count" else "is"


def _many(value: Fraction, singular: str, plural: str) -> str:
    """"1 hour", but "1.5 hours" and "2 hours"."""
    return f"{_num(value)} {singular if value == 1 else plural}"


def _unit_word(value: Fraction, unit: str, item: tuple) -> str:
    """The unit as it is written after this number."""
    if unit == "count":
        return item[1] if value == 1 else item[0]
    if unit == "hours":
        return "hour" if value == 1 else "hours"
    if unit == "money":
        return "rupee" if value == 1 else "rupees"
    return UNIT_WORDS[unit]


def _quantity(value: Fraction, unit: str, item: tuple) -> str:
    return f"{_num(value)} {_unit_word(value, unit, item)}"


def _opening(facts: dict) -> str:
    start = facts["start"]
    value = Fraction(start["value"])
    item = tuple(start["item"])
    place, city, day = facts["place"], facts["city"], facts["day"]
    amount = _num(value)
    if start["unit"] == "count":
        sayings = (
            f"A {place} in {city} took in {amount} {item[0]} on {day} morning.",
            f"On {day}, exactly {amount} {item[0]} arrived at a {place} in {city}.",
            f"A {place} in {city} began {day} with a stock of {amount} {item[0]}.",
        )
    elif start["unit"] == "km":
        sayings = (
            f"A delivery route out of {city} is exactly {amount} km long.",
            f"The road from {city} to the next town measures exactly {amount} km.",
            f"A courier's round from a {place} in {city} covers exactly {amount} km.",
        )
    else:
        sayings = (
            f"One machine at a {place} in {city} needs exactly {amount} hours "
            f"to finish a job on its own.",
            f"A single crew takes exactly {amount} hours to complete one job at "
            f"a {place} in {city}.",
            f"At a {place} in {city}, one job takes exactly {amount} hours when "
            f"a single team works on it alone.",
        )
    return sayings[start["say"]]


def _pct_more(step, info, facts):
    subject, p = _subject(info["unit"], info["item"]), step["p"]
    return (
        f"{subject} is then increased by exactly {p}%.",
        f"After that, {subject} goes up by {p}% of its own value.",
        f"{subject} is then raised by {p}% of what it was.",
    )


def _pct_less(step, info, facts):
    subject, p = _subject(info["unit"], info["item"]), step["p"]
    return (
        f"{subject} is then reduced by exactly {p}%.",
        f"After that, {subject} drops by {p}% of its own value.",
        f"{subject} then falls by {p}% of what it was.",
    )


def _pct_of(step, info, facts):
    pointer, verb, p = _pointer(info["unit"], info["item"]), _verb(info["unit"]), step["p"]
    return (
        f"Only {p}% of {pointer} {verb} taken forward.",
        f"Exactly {p}% of {pointer} {verb} selected, and the rest {verb} dropped.",
        f"{p}% of {pointer} {verb} kept, and the remainder is ignored.",
    )


def _ratio_part(step, info, facts):
    pointer, verb = _pointer(info["unit"], info["item"]), _verb(info["unit"])
    a, b, x, y = step["a"], step["b"], step["x"], step["y"]
    return (
        f"{_capitalised(pointer)} {verb} then shared between {x} and {y} in the "
        f"ratio {a} : {b}, and only {x}'s share is followed after that.",
        f"{x} and {y} then divide {pointer} in the ratio {a} : {b}, in that "
        f"order; only {x}'s part matters from here on.",
        f"{_capitalised(pointer)} {verb} then split in the ratio {a} : {b} "
        f"between {x} and {y} respectively. Follow {x}'s share only.",
    )


def _ratio_other(step, info, facts):
    plural = info["item"][0]
    fresh = step["item"][0]
    a, b, place = step["a"], step["b"], facts["place"]
    counted = _many(Fraction(b), step["item"][1], fresh)
    are = "is" if b == 1 else "are"
    return (
        f"The ratio of {plural} to {fresh} at the {place} is {a} : {b}.",
        f"For every {_many(Fraction(a), info['item'][1], plural)} at the "
        f"{place} there {are} exactly {counted}.",
        f"{_capitalised(fresh)} and {plural} are present in the ratio {b} : {a}.",
    )


def _unit_price(step, info, facts):
    plural, singular = info["item"]
    k = step["k"]
    return (
        f"Each of those {plural} is sold for {k} rupees, and the money from the "
        f"sale is added up.",
        f"Every {singular} fetches exactly {k} rupees, giving a total in rupees.",
        f"The price is {k} rupees per {singular}; all of them are sold and the "
        f"takings are totalled.",
    )


def _km_to_hours(step, info, facts):
    s = step["s"]
    return (
        f"A van covers that distance at a steady {s} km/h, and the time it takes "
        f"is noted in hours.",
        f"The whole distance is driven at a constant {s} km/h, and the driving "
        f"time is recorded in hours.",
        f"A rider travels the full distance without stopping at exactly {s} km/h, "
        f"and the hours taken are measured.",
    )


def _hours_to_km(step, info, facts):
    s = step["s"]
    return (
        f"A train then runs for that many hours at a steady {s} km/h, and the "
        f"distance it covers is noted in kilometres.",
        f"A bus travels at a constant {s} km/h for exactly that long, and the "
        f"distance in kilometres is recorded.",
        f"Moving at an unchanging {s} km/h for that time, a lorry covers a "
        f"distance that is then measured in kilometres.",
    )


def _km_to_kmph(step, info, facts):
    t = step["t"]
    return (
        f"A cyclist covers that distance in exactly {t} hours, and the average "
        f"speed is worked out in km/h.",
        f"That distance is covered in exactly {t} hours at one unchanging speed, "
        f"so a speed in km/h follows.",
        f"A scooter takes exactly {t} hours over that distance at a steady "
        f"speed, which is then recorded in km/h.",
    )


def _kmph_to_km(step, info, facts):
    t = step["t"]
    return (
        f"That speed is held for exactly {t} hours, and the distance covered is "
        f"noted in kilometres.",
        f"Travelling at that speed for exactly {t} hours gives a distance in "
        f"kilometres.",
        f"A driver keeps to that speed for exactly {t} hours, and the kilometres "
        f"covered are counted.",
    )


def _work_pair(step, info, facts):
    k, x, y = step["k"], step["x"], step["y"]
    return (
        f"{x} alone needs that many hours for one whole job and {y} alone needs "
        f"exactly {k} hours. Working together at those same steady rates, they "
        f"take less time over one such job.",
        f"That is how long {x} takes alone; {y} takes exactly {k} hours alone. "
        f"The two then do one such job together, each keeping their own steady "
        f"rate.",
        f"{x} would take that long on their own and {y} would take exactly {k} "
        f"hours on their own. They now share one job, each working at their own "
        f"unchanging rate.",
    )


WORDINGS = {
    "pct_more": _pct_more,
    "pct_less": _pct_less,
    "pct_of": _pct_of,
    "ratio_part": _ratio_part,
    "ratio_other": _ratio_other,
    "unit_price": _unit_price,
    "km_to_hours": _km_to_hours,
    "hours_to_km": _hours_to_km,
    "km_to_kmph": _km_to_kmph,
    "kmph_to_km": _kmph_to_km,
    "work_pair": _work_pair,
}


def _sentence(info: dict, facts: dict) -> str:
    step = info["step"]
    return WORDINGS[step["type"]](step, info, facts)[step["say"]]


QUESTIONS = {
    "count": (
        "After all of that, how many {plural} are there? "
        "Answer with the number of {plural} only, as a plain number."
    ),
    "money": (
        "After all of that, what is the amount in rupees? "
        "Answer with the amount in rupees only, as a plain number with no "
        "currency symbol."
    ),
    "km": (
        "After all of that, what is the distance in kilometres? "
        "Answer with the distance in kilometres only, as a plain number."
    ),
    "hours": (
        "After all of that, how many hours is it? "
        "Answer with the time in hours only, as a plain number."
    ),
    "kmph": (
        "After all of that, what is the speed in km/h? "
        "Answer with the speed in km/h only, as a plain number."
    ),
}


def _question_text(facts: dict) -> str:
    _, unit, item = _end(facts)
    return QUESTIONS[unit].format(plural=item[0])


def _closing(facts: dict, answer: str, style: str) -> str:
    value, unit, item = _end(facts)
    written = _quantity(value, unit, item)
    if style == "steps":
        if unit == "count":
            there = "there is" if value == 1 else "there are"
            return f"So {there} {written} at the end."
        return f"So {_subject(unit, item)} is {written}."
    if unit == "count":
        return f"That leaves {written}."
    return f"That gives {written}."


# --------------------------------------------------------------------------
# the working, in two styles


def _working(info: dict, number: int, style: str) -> str:
    """One line of the trace, computed from the same Fractions as the answer."""
    step = info["step"]
    kind = step["type"]
    before, after = info["before"], info["after"]
    was, now = _num(before), _num(after)
    unit_in = _unit_word(before, info["unit"], info["item"])
    unit_out = _unit_word(after, info["unit_after"], info["item_after"])
    head = f"Step {number}: "

    if kind in ("pct_more", "pct_less"):
        p = step["p"]
        change = before * p / 100
        sign = "+" if kind == "pct_more" else "-"
        kept = 100 + p if kind == "pct_more" else 100 - p
        if style == "steps":
            return (
                f"{head}{p}% of {was} is {was} x {p}/100 = {_num(change)}, so "
                f"{was} {sign} {_num(change)} = {now} {unit_out}."
            )
        verb = "Adding" if kind == "pct_more" else "Taking off"
        return (
            f"{verb} {p}% means {kept}% of it: {was} x {kept}/100 = {now} {unit_out}."
        )

    if kind == "pct_of":
        p = step["p"]
        if style == "steps":
            return f"{head}{p}% of {was} = {was} x {p}/100 = {now} {unit_out}."
        return f"Keeping {p}% of {was} gives {was} x {p}/100 = {now} {unit_out}."

    if kind == "ratio_part":
        a, b = step["a"], step["b"]
        parts = a + b
        each = before / parts
        if style == "steps":
            return (
                f"{head}{a} + {b} = {parts} parts, {was} / {parts} = {_num(each)} "
                f"per part, and {step['x']} takes "
                f"{_many(Fraction(a), 'part', 'parts')}: {_num(each)} x {a} = "
                f"{now} {unit_out}."
            )
        return (
            f"{step['x']}'s share is {a}/{parts} of {was}: {was} x {a}/{parts} = "
            f"{now} {unit_out}."
        )

    if kind == "ratio_other":
        a, b = step["a"], step["b"]
        groups = before / a
        if a == 1:
            # Writing out "/ 1 = ... groups" would teach a pointless division.
            if style == "steps":
                return (
                    f"{head}{was} {unit_in} at 1 : {b} gives {was} x {b} = "
                    f"{now} {unit_out}."
                )
            return (
                f"Scaling {was} {unit_in} up {b} times gives {was} x {b} = "
                f"{now} {unit_out}."
            )
        if style == "steps":
            return (
                f"{head}{was} {unit_in} at {a} : {b} is {was} / {a} = "
                f"{_many(groups, 'group', 'groups')}, so {_num(groups)} x {b} = "
                f"{now} {unit_out}."
            )
        return (
            f"Scaling {was} {unit_in} by {b}/{a} gives {was} x {b}/{a} = "
            f"{now} {unit_out}."
        )

    if kind == "unit_price":
        k = step["k"]
        if style == "steps":
            return f"{head}{was} {unit_in} at {k} rupees each: {was} x {k} = {now} rupees."
        return f"At {k} rupees each, {was} {unit_in} bring in {was} x {k} = {now} rupees."

    if kind == "km_to_hours":
        s = step["s"]
        if style == "steps":
            return f"{head}time = distance / speed = {was} / {s} = {now} hours."
        return f"Covering {was} km at {s} km/h takes {was} / {s} = {now} hours."

    if kind == "hours_to_km":
        s = step["s"]
        if style == "steps":
            return f"{head}distance = speed x time = {s} x {was} = {now} km."
        return f"Running {was} hours at {s} km/h covers {s} x {was} = {now} km."

    if kind == "km_to_kmph":
        t = step["t"]
        if style == "steps":
            return f"{head}speed = distance / time = {was} / {t} = {now} km/h."
        return f"Covering {was} km in {t} hours is {was} / {t} = {now} km/h."

    if kind == "kmph_to_km":
        t = step["t"]
        if style == "steps":
            return f"{head}distance = speed x time = {was} x {t} = {now} km."
        return f"Holding {was} km/h for {t} hours covers {was} x {t} = {now} km."

    k, x, y = step["k"], step["x"], step["y"]
    rate = 1 / before + Fraction(1, k)
    both = f"{rate.numerator}/{rate.denominator}"
    if style == "steps":
        return (
            f"{head}in one hour {x} does 1/{was} of the job and {y} does 1/{k}, "
            f"so together they do 1/{was} + 1/{k} = {both}; the job takes "
            f"1 / ({both}) = {now} hours."
        )
    shown = (
        f"{rate.denominator} hours"
        if rate.numerator == 1
        else f"{rate.denominator}/{rate.numerator} = {now} hours"
    )
    return (
        f"Their rates add: 1/{was} + 1/{k} = {both} of the job an hour, so "
        f"together they need {shown}."
    )


# --------------------------------------------------------------------------


@register
class Arithmetic(Generator):
    name = "arithmetic"
    levels = range(1, 7)
    styles = ("steps", "running")
    attempts = 200

    def solve(self, facts: dict) -> set[str]:
        """Re-evaluate the word problem from the stored numbers alone."""
        value, unit, _ = _end(facts)
        if not _ok(value, unit, final=True):
            return set()
        return {_num(value)}

    def _prompt(self, facts: dict) -> str:
        story = [_opening(facts)]
        story += [_capitalised(_sentence(info, facts)) for info in _walk(facts)]
        return " ".join(story) + "\n" + _question_text(facts)

    def _trace(self, facts: dict, style: str) -> str:
        start = facts["start"]
        first = _quantity(Fraction(start["value"]), start["unit"], tuple(start["item"]))
        opening = f"Start: {first}." if style == "steps" else f"Begin with {first}."
        lines = [opening]
        for number, info in enumerate(_walk(facts), start=1):
            lines.append(_working(info, number, style))
        (answer,) = self.solve(facts)
        lines.append(_closing(facts, answer, style))
        lines.append(f"ANSWER: {answer}")
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        wanted = level + 1  # 2 steps at level 1, 7 at level 6
        goods = [list(pair) for pair in rng.sample(ITEMS, 4)]
        place = rng.choice(PLACES)
        city = rng.choice(CITIES)
        day = rng.choice(DAYS)
        people = rng.sample(NAMES, 2 * wanted)
        # Mostly whole-number answers; a minority land on two decimals.
        decimals = rng.random() < 0.3
        unit = rng.choice(START_UNITS)
        value = Fraction(rng.choice(START_VALUES[unit]))
        start = {
            "value": int(value), "unit": unit, "item": goods[0],
            "say": rng.randrange(PHRASINGS),
        }
        item = tuple(goods[0])
        spare = goods[1:]
        steps = []
        previous = None
        for index in range(wanted):
            # Only the last step may end on a decimal, and only on the
            # draws that were marked for one.
            loose = index == wanted - 1 and decimals
            names = people[2 * index: 2 * index + 2]
            open_now = []
            for kind in STEP_TYPES:
                if kind not in ALLOWED[unit]:
                    continue
                found = _candidates(
                    kind, value, unit, item, loose, names,
                    spare[0] if spare else None,
                )
                if found:
                    open_now.append((kind, found))
            pool = [
                pair for pair in open_now if _group(pair[0]) != _group(previous)
            ]
            if not pool:
                pool = [pair for pair in open_now if pair[0] != previous]
            if not pool:
                return None
            kind, found = rng.choice(pool)
            step = dict(rng.choice(found), say=rng.randrange(PHRASINGS))
            if kind == "ratio_other":
                spare = spare[1:]
            value, unit, item = _apply(step, value, unit, item)
            steps.append(step)
            previous = kind
        return {
            "start": start, "place": place, "city": city, "day": day,
            "steps": steps,
        }
