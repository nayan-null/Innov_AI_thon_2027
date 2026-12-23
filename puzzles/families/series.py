"""Series: a few terms of one sequence, and the number that comes next.

Nothing in a list of numbers says which rule produced it, so a series puzzle is
only a puzzle when exactly one number can come next. This module keeps an
explicit list of rule forms -- the forms a human solver would try -- and fits
every one of them to the shown terms. A draw is kept only when every form that
fits predicts the same next term; when two fits disagree the draw is thrown
away and `generate` tries again. `solve` repeats that fitting from the terms
alone, so the published answer never depends on which rule `_draw` happened to
pick, and the trace explains the first form in `RULE_FORMS` that fits.

Every shown term is part of the evidence: a form is only tried once enough
terms are shown to pin its parameters (the minimum per form is in `_FITTERS`),
which is why, for instance, a constant second difference is not entertained
until five terms are on the table.
"""

import random

from puzzles.core import Generator, ordinal, register

LEADS = (
    "Find the number that comes next in this series.",
    "What number should come next in the series below?",
    "The series below follows one rule throughout. Give the term that comes next.",
    "Continue this series with the number that comes next.",
)
MARKERS = ("?", "__", "...")
CLOSINGS = (
    "Answer with the number only.",
    "Answer with just the number.",
    "Answer with the next number alone.",
)
LIMIT = 10**6  # a term the reader can hold in their head

RULE_FORMS = (
    "arithmetic",
    "geometric",
    "multiply_add",
    "alternating_step",
    "second_difference",
    "third_difference",
    "step_ratio",
    "sum_of_previous_two",
    "square_offset",
    "cube_offset",
    "interleaved",
)


# --- fitting ---------------------------------------------------------------


def _diffs(terms: list[int]) -> list[int]:
    return [later - earlier for earlier, later in zip(terms, terms[1:])]


def _all_equal(values: list[int]) -> bool:
    return all(value == values[0] for value in values)


def _fit_arithmetic(terms):
    if len(terms) < 3:
        return []
    gaps = _diffs(terms)
    if not _all_equal(gaps):
        return []
    return [{"form": "arithmetic", "step": gaps[0], "next": terms[-1] + gaps[0]}]


def _fit_geometric(terms):
    if len(terms) < 3 or terms[0] == 0 or terms[1] % terms[0] != 0:
        return []
    ratio = terms[1] // terms[0]
    if any(later != earlier * ratio for earlier, later in zip(terms, terms[1:])):
        return []
    return [{"form": "geometric", "ratio": ratio, "next": terms[-1] * ratio}]


def _fit_multiply_add(terms):
    """t(k+1) = a*t(k) + b. Four terms give three equations for two unknowns."""
    if len(terms) < 4:
        return []
    found = []
    for times in range(-5, 7):
        plus = terms[1] - times * terms[0]
        pairs = zip(terms, terms[1:])
        if all(later == times * earlier + plus for earlier, later in pairs):
            found.append(
                {
                    "form": "multiply_add",
                    "times": times,
                    "plus": plus,
                    "next": times * terms[-1] + plus,
                }
            )
    return found


def _fit_alternating_step(terms):
    if len(terms) < 5:
        return []
    gaps = _diffs(terms)
    if any(gap != gaps[index % 2] for index, gap in enumerate(gaps)):
        return []
    step = gaps[(len(terms) - 1) % 2]
    return [
        {
            "form": "alternating_step",
            "steps": [gaps[0], gaps[1]],
            "step": step,
            "next": terms[-1] + step,
        }
    ]


def _fit_second_difference(terms):
    if len(terms) < 5:
        return []
    gaps = _diffs(terms)
    growth = _diffs(gaps)
    if not _all_equal(growth):
        return []
    step = gaps[-1] + growth[0]
    return [
        {
            "form": "second_difference",
            "growth": growth[0],
            "step": step,
            "next": terms[-1] + step,
        }
    ]


def _fit_third_difference(terms):
    """A cubic read off its differences. Six terms give three equal ones."""
    if len(terms) < 6:
        return []
    gaps = _diffs(terms)
    growth = _diffs(gaps)
    third = _diffs(growth)
    if not _all_equal(third):
        return []
    step = gaps[-1] + growth[-1] + third[0]
    return [
        {
            "form": "third_difference",
            "third": third[0],
            "growth": growth[-1] + third[0],
            "step": step,
            "next": terms[-1] + step,
        }
    ]


def _fit_step_ratio(terms):
    """The gaps themselves form a geometric sequence."""
    if len(terms) < 5:
        return []
    gaps = _diffs(terms)
    if gaps[0] == 0 or gaps[1] % gaps[0] != 0:
        return []
    ratio = gaps[1] // gaps[0]
    if any(later != earlier * ratio for earlier, later in zip(gaps, gaps[1:])):
        return []
    step = gaps[-1] * ratio
    return [
        {"form": "step_ratio", "ratio": ratio, "step": step, "next": terms[-1] + step}
    ]


def _fit_sum_of_previous_two(terms):
    if len(terms) < 5:
        return []
    plus = terms[2] - terms[1] - terms[0]
    for index in range(2, len(terms)):
        if terms[index] != terms[index - 1] + terms[index - 2] + plus:
            return []
    return [
        {
            "form": "sum_of_previous_two",
            "plus": plus,
            "next": terms[-1] + terms[-2] + plus,
        }
    ]


def _fit_power_offset(terms, power: int, form: str):
    if len(terms) < 4:
        return []
    found = []
    for start in range(1, 11):
        plus = terms[0] - start**power
        if all(term == (start + at) ** power + plus for at, term in enumerate(terms)):
            found.append(
                {
                    "form": form,
                    "start": start,
                    "plus": plus,
                    "root": start + len(terms),
                    "next": (start + len(terms)) ** power + plus,
                }
            )
    return found


def _fit_square_offset(terms):
    return _fit_power_offset(terms, 2, "square_offset")


def _fit_cube_offset(terms):
    return _fit_power_offset(terms, 3, "cube_offset")


def _fit_interleaved(terms):
    """Alternate terms form two series of their own, each simple."""
    if len(terms) < 6:
        return []
    parts = [terms[0::2], terms[1::2]]
    which = len(terms) % 2  # the part the next term belongs to
    if min(len(parts[0]), len(parts[1])) < 3:
        return []
    others = _fit_arithmetic(parts[1 - which]) + _fit_geometric(parts[1 - which])
    if not others:
        return []
    found = []
    for part_fit in _fit_arithmetic(parts[which]) + _fit_geometric(parts[which]):
        found.append(
            {
                "form": "interleaved",
                "which": which,
                "parts": parts,
                "part": part_fit,
                "other": others[0],
                "next": part_fit["next"],
            }
        )
    return found


_FITTERS = {
    "arithmetic": _fit_arithmetic,
    "geometric": _fit_geometric,
    "multiply_add": _fit_multiply_add,
    "alternating_step": _fit_alternating_step,
    "second_difference": _fit_second_difference,
    "third_difference": _fit_third_difference,
    "step_ratio": _fit_step_ratio,
    "sum_of_previous_two": _fit_sum_of_previous_two,
    "square_offset": _fit_square_offset,
    "cube_offset": _fit_cube_offset,
    "interleaved": _fit_interleaved,
}


def fits(terms: list[int]) -> list[dict]:
    """Every rule form in `RULE_FORMS` that reproduces all the shown terms."""
    found = []
    for form in RULE_FORMS:
        found += _FITTERS[form](list(terms))
    return found


def predictions(terms: list[int]) -> list[int]:
    """The next terms the fitting rules predict, in order and without repeats."""
    return list(dict.fromkeys(fit["next"] for fit in fits(terms)))


# --- English ---------------------------------------------------------------


def _joined(numbers) -> str:
    return ", ".join(str(number) for number in numbers)


def _plus(value: int) -> str:
    return f"+ {value}" if value >= 0 else f"- {-value}"


def _adds(value: int) -> str:
    if value == 0:
        return "keeps the same value"
    return f"adds {value}" if value > 0 else f"subtracts {-value}"


def _more(value: int) -> str:
    if value == 0:
        return "the same as"
    return f"{value} more than" if value > 0 else f"{-value} less than"


def _sum_chain(terms, operation) -> str:
    return ", ".join(operation(a, b) for a, b in zip(terms, terms[1:]))


def _gap_line(terms) -> str:
    gaps = _diffs(terms)
    shown = _sum_chain(terms, lambda a, b: f"{b} - {a} = {b - a}")
    return f"The gaps between neighbours: {shown}."


def _part_words(fit) -> str:
    if fit["form"] == "arithmetic":
        return _adds(fit["step"])
    return f"multiplies by {fit['ratio']}"


# Each form writes three things: the numeric derivation (the "differences"
# style), the rule in words plus a check of it (the "rule" style), and the one
# line that applies the rule to get the answer.


def _derive(fit, terms) -> list[str]:
    form = fit["form"]
    if form == "arithmetic":
        return [_gap_line(terms), f"Every gap is {fit['step']}."]
    if form == "geometric":
        shown = _sum_chain(terms, lambda a, b: f"{b} / {a} = {b // a}")
        return [f"Divide each term by the one before: {shown}.", f"Every ratio is {fit['ratio']}."]
    if form == "multiply_add":
        shown = _sum_chain(
            terms, lambda a, b: f"{fit['times']} x {a} {_plus(fit['plus'])} = {b}"
        )
        return [
            "The gaps are not equal and the ratios are not equal, so try one "
            "multiplication and one addition per step:",
            f"{shown}.",
        ]
    if form == "alternating_step":
        first, second = fit["steps"]
        return [
            _gap_line(terms),
            f"The gaps take turns: {first}, then {second}, then {first} again.",
            f"The gap after the last term is a {fit['step']}.",
        ]
    if form == "second_difference":
        return [
            _gap_line(terms),
            f"The gaps are {_joined(_diffs(terms))}, each {_more(fit['growth'])} the one "
            f"before, so the next gap is {_diffs(terms)[-1]} {_plus(fit['growth'])} "
            f"= {fit['step']}.",
        ]
    if form == "third_difference":
        gaps = _diffs(terms)
        growth = _diffs(gaps)
        return [
            _gap_line(terms),
            f"The gaps are {_joined(gaps)}, and they grow by {_joined(growth)}: each "
            f"of those is {_more(fit['third'])} the one before, so the next growth is "
            f"{growth[-1]} {_plus(fit['third'])} = {fit['growth']} and the next gap is "
            f"{gaps[-1]} {_plus(fit['growth'])} = {fit['step']}.",
        ]
    if form == "step_ratio":
        gaps = _diffs(terms)
        return [
            _gap_line(terms),
            f"The gaps are {_joined(gaps)}: each is {fit['ratio']} times the one before, "
            f"so the next gap is {gaps[-1]} x {fit['ratio']} = {fit['step']}.",
        ]
    if form == "sum_of_previous_two":
        shown = ", ".join(
            f"{terms[at - 2]} + {terms[at - 1]} {_plus(fit['plus'])} = {terms[at]}"
            for at in range(2, len(terms))
        )
        return [
            "No constant gap and no constant ratio, so look back two terms at a time:",
            f"{shown}.",
        ]
    if form in ("square_offset", "cube_offset"):
        power, mark = (2, "^2") if form == "square_offset" else (3, "^3")
        roots = range(fit["start"], fit["start"] + len(terms))
        shown = ", ".join(f"{root}{mark} = {root**power}" for root in roots)
        return [
            f"Compare the terms with the {'squares' if power == 2 else 'cubes'}: {shown}.",
            f"Each term is the {'square' if power == 2 else 'cube'} "
            f"{_plus(fit['plus'])}, with the roots running {fit['start']}, "
            f"{fit['start'] + 1}, {fit['start'] + 2} and so on.",
        ]
    first, second = fit["parts"]  # interleaved, the only form left
    return [
        "Read alternate terms as two series of their own.",
        f"Terms in the odd places: {_joined(first)}.",
        f"Terms in the even places: {_joined(second)}.",
        f"The first of those {_part_words(fit['part'] if fit['which'] == 0 else fit['other'])}; "
        f"the second {_part_words(fit['other'] if fit['which'] == 0 else fit['part'])}.",
    ]


def _rule(fit, terms) -> str:
    form = fit["form"]
    if form == "arithmetic":
        return f"Rule to try: each term {_adds(fit['step'])} to the term before it."
    if form == "geometric":
        return f"Rule to try: each term is {fit['ratio']} times the term before it."
    if form == "multiply_add":
        return (
            f"Rule to try: each term is {fit['times']} times the term before it, "
            f"{_plus(fit['plus'])}."
        )
    if form == "alternating_step":
        first, second = fit["steps"]
        return f"Rule to try: the gaps take turns, {first} then {second}."
    if form == "second_difference":
        return (
            f"Rule to try: the gaps grow steadily, each gap {_more(fit['growth'])} "
            "the gap before it."
        )
    if form == "third_difference":
        return (
            "Rule to try: the gaps grow, and the amount they grow by itself changes "
            f"by {fit['third']} each time."
        )
    if form == "step_ratio":
        return f"Rule to try: each gap is {fit['ratio']} times the gap before it."
    if form == "sum_of_previous_two":
        tail = "" if fit["plus"] == 0 else f", {_plus(fit['plus'])}"
        return f"Rule to try: each term is the sum of the two terms before it{tail}."
    if form == "square_offset":
        return f"Rule to try: each term is a square {_plus(fit['plus'])}."
    if form == "cube_offset":
        return f"Rule to try: each term is a cube {_plus(fit['plus'])}."
    return (
        "Rule to try: two series are interleaved, one in the odd places and one "
        "in the even places."
    )


def _verify(fit, terms) -> list[str]:
    form = fit["form"]
    if form == "arithmetic":
        shown = _sum_chain(terms, lambda a, b: f"{a} {_plus(fit['step'])} = {b}")
    elif form == "geometric":
        shown = _sum_chain(terms, lambda a, b: f"{a} x {fit['ratio']} = {b}")
    elif form == "multiply_add":
        shown = _sum_chain(
            terms, lambda a, b: f"{fit['times']} x {a} {_plus(fit['plus'])} = {b}"
        )
    elif form in (
        "alternating_step",
        "second_difference",
        "third_difference",
        "step_ratio",
    ):
        return [
            f"The gaps are {_joined(_diffs(terms))}, which follows that rule, so the "
            f"gap after the last term is {fit['step']}."
        ]
    elif form == "sum_of_previous_two":
        shown = ", ".join(
            f"{terms[at - 2]} + {terms[at - 1]} {_plus(fit['plus'])} = {terms[at]}"
            for at in range(2, len(terms))
        )
    elif form in ("square_offset", "cube_offset"):
        power, mark = (2, "^2") if form == "square_offset" else (3, "^3")
        roots = range(fit["start"], fit["start"] + len(terms))
        shown = ", ".join(
            f"{root}{mark} {_plus(fit['plus'])} = {root**power + fit['plus']}"
            for root in roots
        )
    else:
        first, second = fit["parts"]
        return [
            f"The odd places hold {_joined(first)}, which "
            f"{_part_words(fit['part'] if fit['which'] == 0 else fit['other'])}.",
            f"The even places hold {_joined(second)}, which "
            f"{_part_words(fit['other'] if fit['which'] == 0 else fit['part'])}.",
        ]
    return [f"Check: {shown}. Every shown term agrees."]


def _apply(fit, terms) -> str:
    form = fit["form"]
    answer = fit["next"]
    if form == "arithmetic":
        return f"One more step: {terms[-1]} {_plus(fit['step'])} = {answer}."
    if form == "geometric":
        return f"One more step: {terms[-1]} x {fit['ratio']} = {answer}."
    if form == "multiply_add":
        return (
            f"One more step: {fit['times']} x {terms[-1]} {_plus(fit['plus'])} = {answer}."
        )
    if form in (
        "alternating_step",
        "second_difference",
        "third_difference",
        "step_ratio",
    ):
        return f"Adding that gap: {terms[-1]} {_plus(fit['step'])} = {answer}."
    if form == "sum_of_previous_two":
        return (
            f"One more step: {terms[-2]} + {terms[-1]} {_plus(fit['plus'])} = {answer}."
        )
    if form in ("square_offset", "cube_offset"):
        power, mark = (2, "^2") if form == "square_offset" else (3, "^3")
        root = fit["root"]
        return (
            f"The next root is {root}, so the next term is {root}{mark} "
            f"{_plus(fit['plus'])} = {root**power} {_plus(fit['plus'])} = {answer}."
        )
    place = len(terms) + 1
    part = fit["parts"][fit["which"]]
    side = "odd" if fit["which"] == 0 else "even"
    step = (
        f"{part[-1]} {_plus(fit['part']['step'])}"
        if fit["part"]["form"] == "arithmetic"
        else f"{part[-1]} x {fit['part']['ratio']}"
    )
    return (
        f"The next term is the {ordinal(place)}, an {side} place, so it continues "
        f"{_joined(part)}: {step} = {answer}."
    )


# --- drawing ---------------------------------------------------------------
#
# A draw returns the shown terms plus the true next term; `_draw` splits the
# last one off and checks that the rule list agrees with it.


def _d_arithmetic(rng, level):
    count = rng.choice((4, 5)) if level == 1 else rng.choice((5, 6))
    if level == 1:
        step = rng.randint(2, 9)
        start = rng.randint(1, 20)
    else:
        step = rng.choice((-1, 1)) * rng.randint(3, 19)
        start = rng.randint(-20, 90)
    return [start + at * step for at in range(count + 1)]


def _d_geometric(rng, level):
    count = rng.choice((4, 5))
    if level <= 2:
        ratio = rng.choice((2, 3))
        start = rng.randint(2, 7)
    else:
        ratio = rng.choice((2, 3, -2, -3, 4))
        start = rng.choice((-6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8))
    return [start * ratio**at for at in range(count + 1)]


def _d_multiply_add(rng, level):
    times = rng.choice((2, 3)) if level <= 3 else rng.choice((2, 3, 4, -2))
    plus = rng.choice((-1, 1)) * rng.randint(1, 9)
    terms = [rng.randint(1, 9)]
    for _ in range(5):
        terms.append(times * terms[-1] + plus)
    return terms


def _d_alternating_step(rng, level):
    first = rng.choice((-1, 1)) * rng.randint(2, 14)
    second = rng.choice((-1, 1)) * rng.randint(2, 14)
    if first == second:
        return None
    terms = [rng.randint(1, 40)]
    for at in range(6):
        terms.append(terms[-1] + (first if at % 2 == 0 else second))
    return terms


def _d_second_difference(rng, level):
    count = rng.choice((5, 6))
    if level <= 3:
        growth = rng.randint(1, 7)
        step = rng.randint(1, 9)
    else:
        growth = rng.choice((-1, 1)) * rng.randint(2, 9)
        step = rng.choice((-1, 1)) * rng.randint(1, 12)
    terms = [rng.randint(1, 40)]
    for _ in range(count):
        terms.append(terms[-1] + step)
        step += growth
    return terms


def _d_step_ratio(rng, level):
    count = rng.choice((5, 6))
    ratio = rng.choice((2, 3))
    step = rng.choice((-1, 1)) * rng.randint(1, 9)
    terms = [rng.randint(1, 30)]
    for _ in range(count):
        terms.append(terms[-1] + step)
        step *= ratio
    return terms


def _d_sum_of_previous_two(rng, level):
    plus = rng.randint(-3, 3)
    terms = [rng.randint(1, 9), rng.randint(2, 12)]
    for _ in range(5):
        terms.append(terms[-1] + terms[-2] + plus)
    return terms


def _d_square_offset(rng, level):
    count = rng.choice((5, 6))
    start = rng.randint(2, 8)
    plus = rng.choice((-1, 1)) * rng.randint(1, 12)
    return [(start + at) ** 2 + plus for at in range(count + 1)]


def _d_cube_offset(rng, level):
    start = rng.randint(1, 5)
    plus = rng.choice((-1, 1)) * rng.randint(1, 9)
    return [(start + at) ** 3 + plus for at in range(6)]


def _part(rng, kind, length):
    if kind == "geometric":
        ratio = rng.choice((2, 3))
        start = rng.randint(2, 8)
        return [start * ratio**at for at in range(length)]
    step = rng.choice((-1, 1)) * rng.randint(2, 12)
    start = rng.randint(1, 60)
    return [start + at * step for at in range(length)]


def _weave(first, second):
    woven = []
    for at in range(len(first) + len(second)):
        woven.append(first[at // 2] if at % 2 == 0 else second[at // 2])
    return woven


def _interleave(rng, kinds):
    total = rng.choice((7, 8))  # shown terms plus the one that comes next
    first = _part(rng, kinds[0], (total + 1) // 2)
    second = _part(rng, kinds[1], total // 2)
    terms = _weave(first, second)
    found = fits(terms[:-1])
    if found and found[0]["form"] != "interleaved":
        return None  # a plainer rule describes it; that is not this family's level 5
    return terms


def _d_interleaved_plain(rng, level):
    return _interleave(rng, ("arithmetic", "arithmetic"))


def _d_interleaved_geometric(rng, level):
    kinds = ["arithmetic", "geometric"]
    rng.shuffle(kinds)
    return _interleave(rng, tuple(kinds))


LEVEL_DRAWS = {
    1: (_d_arithmetic, _d_arithmetic, _d_geometric),
    2: (_d_arithmetic, _d_geometric, _d_multiply_add),
    3: (_d_alternating_step, _d_second_difference, _d_multiply_add),
    4: (_d_second_difference, _d_square_offset, _d_cube_offset),
    5: (_d_interleaved_plain, _d_interleaved_plain, _d_interleaved_geometric),
    6: (_d_step_ratio, _d_sum_of_previous_two, _d_interleaved_geometric, _d_cube_offset),
}


@register
class Series(Generator):
    name = "series"
    levels = range(1, 7)
    styles = ("differences", "rule")

    def solve(self, facts: dict) -> set[str]:
        return {str(number) for number in predictions(facts["terms"])}

    def _prompt(self, facts: dict) -> str:
        terms = _joined(facts["terms"])
        return "\n".join(
            [
                LEADS[facts["lead"]],
                f"{terms}, {MARKERS[facts['mark']]}",
                CLOSINGS[facts["close"]],
            ]
        )

    def _trace(self, facts: dict, style: str) -> str:
        terms = facts["terms"]
        fit = fits(terms)[0]
        lines = [f"The series is {_joined(terms)}, and the next term is wanted."]
        if style == "differences":
            lines += _derive(fit, terms)
        else:
            lines.append(_rule(fit, terms))
            lines += _verify(fit, terms)
        lines.append(_apply(fit, terms))
        lines.append(f"ANSWER: {fit['next']}")
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        drawn = rng.choice(LEVEL_DRAWS[level])(rng, level)
        say = {
            "lead": rng.randrange(len(LEADS)),
            "mark": rng.randrange(len(MARKERS)),
            "close": rng.randrange(len(CLOSINGS)),
        }
        if drawn is None:
            return None
        terms, expected = drawn[:-1], drawn[-1]
        if any(abs(term) > LIMIT for term in [*terms, expected]):
            return None
        if len(dict.fromkeys(terms)) < 3:
            return None
        guesses = predictions(terms)
        if guesses != [expected]:
            return None  # no rule fits, or two fitting rules disagree
        return {"terms": list(terms), **say}
