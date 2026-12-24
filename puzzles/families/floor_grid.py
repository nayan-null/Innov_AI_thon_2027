"""Floors: who lives on which floor of a block, and one more thing about each.

Every variable here is a floor number. Each person is one variable, and so is
each value of the second attribute, read as "which floor that one is on": both
`Meera` and `the cat's owner` stand for a floor, so "Meera keeps the cat" is
simply the statement that those two floors are the same one. Writing the puzzle
this way keeps each of the two groups a bijection -- n people over n floors, and
the n values of the attribute over those same n floors -- which is what
`puzzles.csp.deduce` needs before it may argue that a floor only one member of a
group can still take belongs to that member.

Floor 1 is always the bottom floor. The prompt says so and so does the trace, so
"above" means a higher floor number everywhere, in the clues and in the answer.
"""

import random

from puzzles.core import NAMES, Generator, and_list, interleaved, ordinal, register
from puzzles.csp import (
    EXACT_GIVEAWAY_MAX,
    Clue,
    all_solutions,
    answered_by_one_clue,
    deduce,
)

PHRASINGS = 3
NAME_ONLY = "Answer with the name only."
FLOOR_ONLY = "Answer with the floor number only."

# `seating` checks exactly, up to `EXACT_GIVEAWAY_MAX` people, that no one clue
# already answers the question. Two bijections over the same floors make that
# (n!)^2 assignments for every clue -- a fifth of a second at six people and
# seconds at seven, paid on every draw -- so the exact check stops one size
# earlier and `_gives_away` carries the rest. Above five floors no clue over
# three variables can pin more than two of them, and `_gives_away` knows every
# clue that pins any.
EXACT_MAX = EXACT_GIVEAWAY_MAX - 1

ATTRIBUTES = (
    {
        "kind": "pet",
        "values": (
            "cat", "dog", "parrot", "rabbit", "tortoise", "goldfish",
            "hamster", "pigeon", "canary", "squirrel",
        ),
        "var": "the {v}'s owner",
        "verb": "lives",
        "no_verb": "does not live",
        "setting": "Each of them keeps a different pet: {listed}.",
        "article": True,
        "has": (
            "{who} keeps the {v}",
            "the {v} is {who}'s pet",
            "the {v} belongs to {who}",
        ),
        "has_not": (
            "{who} does not keep the {v}",
            "the {v} is not {who}'s pet",
            "the {v} does not belong to {who}",
        ),
        "ask_who": "Who keeps the {v}?",
        "ask_value": "Which pet does {who} keep? Answer with the pet only.",
        "statement": "{who} keeps the {v}.",
    },
    {
        "kind": "job",
        "values": (
            "doctor", "teacher", "lawyer", "banker", "chemist", "dentist",
            "tailor", "plumber", "jeweller", "potter",
        ),
        "var": "the {v}",
        "verb": "lives",
        "no_verb": "does not live",
        "setting": "Each of them has a different job: {listed}.",
        "article": True,
        "has": (
            "{who} is the {v}",
            "the {v} is {who}",
            "{who} has the {v}'s job",
        ),
        "has_not": (
            "{who} is not the {v}",
            "the {v} is not {who}",
            "{who} does not have the {v}'s job",
        ),
        "ask_who": "Who is the {v}?",
        "ask_value": "What is {who}'s job? Answer with the job only.",
        "statement": "{who} is the {v}.",
    },
    {
        "kind": "colour",
        "values": (
            "red", "blue", "green", "white", "yellow", "grey",
            "brown", "pink", "cream", "black",
        ),
        "var": "the {v} flat",
        "verb": "is",
        "no_verb": "is not",
        "setting": "Each flat is painted a different colour: {listed}.",
        "article": False,
        "has": (
            "{who}'s flat is {v}",
            "the {v} flat is {who}'s",
            "{who} lives in the {v} flat",
        ),
        "has_not": (
            "{who}'s flat is not {v}",
            "the {v} flat is not {who}'s",
            "{who} does not live in the {v} flat",
        ),
        "ask_who": "Who lives in the {v} flat?",
        "ask_value": "What colour is {who}'s flat? Answer with the colour only.",
        "statement": "{who}'s flat is {v}.",
    },
)


def _attr(facts) -> dict:
    return ATTRIBUTES[facts["attr"]]


def _var(facts, ref: str) -> str:
    """The variable a clue names: a person by name, a value by its noun phrase."""
    if ref in facts["people"]:
        return ref
    return _attr(facts)["var"].format(v=ref)


def _verb(facts, ref: str) -> str:
    if ref in facts["people"]:
        return "lives"
    return _attr(facts)["verb"]


def _no_verb(facts, ref: str) -> str:
    if ref in facts["people"]:
        return "does not live"
    return _attr(facts)["no_verb"]


# --------------------------------------------------------------------------
# English


def _on_floor(clue, facts, size):
    a, floor = clue["a"], clue["f"]
    subject, verb = _var(facts, a), _verb(facts, a)
    return (
        f"{subject} {verb} on floor {floor}",
        f"floor {floor} is where {subject} {verb}",
        f"{subject} {verb} on the {ordinal(floor)} floor from the bottom",
    )


def _not_floor(clue, facts, size):
    a, floor = clue["a"], clue["f"]
    subject, verb, no_verb = _var(facts, a), _verb(facts, a), _no_verb(facts, a)
    return (
        f"{subject} {no_verb} on floor {floor}",
        f"floor {floor} is not where {subject} {verb}",
        f"{subject} {no_verb} on the {ordinal(floor)} floor from the bottom",
    )


def _end(clue, facts, size):
    a = clue["a"]
    subject, verb = _var(facts, a), _verb(facts, a)
    place = "the top floor" if clue["top"] else "the bottom floor"
    highest = "highest" if clue["top"] else "lowest"
    return (
        f"{subject} {verb} on {place}",
        f"{place} of the block is where {subject} {verb}",
        f"{subject} {verb} on the {highest} floor of the block",
    )


def _higher(clue, facts, size):
    a, b = clue["a"], clue["b"]
    return (
        f"{_var(facts, a)} {_verb(facts, a)} somewhere above {_var(facts, b)}",
        f"{_var(facts, b)} {_verb(facts, b)} somewhere below {_var(facts, a)}",
        f"{_var(facts, a)} {_verb(facts, a)} on a higher floor than {_var(facts, b)}",
    )


def _above(clue, facts, size):
    a, b = clue["a"], clue["b"]
    return (
        f"{_var(facts, a)} {_verb(facts, a)} on the floor directly above "
        f"{_var(facts, b)}",
        f"{_var(facts, b)} {_verb(facts, b)} on the floor directly below "
        f"{_var(facts, a)}",
        f"{_var(facts, a)} {_verb(facts, a)} exactly one floor above {_var(facts, b)}",
    )


def _gap(clue, facts, size):
    a, b, k = clue["a"], clue["b"], clue["k"]
    between = "floor lies" if k == 2 else "floors lie"
    return (
        f"{_var(facts, a)} {_verb(facts, a)} exactly {k} floors above "
        f"{_var(facts, b)}",
        f"{_var(facts, b)} {_verb(facts, b)} exactly {k} floors below "
        f"{_var(facts, a)}",
        f"exactly {k - 1} {between} between {_var(facts, b)} and {_var(facts, a)}, "
        f"with {_var(facts, a)} the higher",
    )


def _neighbour(clue, facts, size):
    a, b = _var(facts, clue["a"]), _var(facts, clue["b"])
    return (
        f"{a} and {b} are on floors next to each other",
        f"{a} and {b} are on adjacent floors",
        f"the floors of {a} and {b} are one apart",
    )


def _between(clue, facts, size):
    c, a, b = clue["c"], clue["a"], clue["b"]
    middle, verb = _var(facts, c), _verb(facts, c)
    return (
        f"{middle} {verb} on a floor between {_var(facts, a)} and {_var(facts, b)}",
        f"{middle} {verb} somewhere above one of {_var(facts, a)} and "
        f"{_var(facts, b)} and somewhere below the other",
        f"the floor of {middle} lies between the floors of {_var(facts, a)} and "
        f"{_var(facts, b)}",
    )


def _same(clue, facts, size):
    said = _attr(facts)["has"]
    return tuple(text.format(who=clue["who"], v=clue["v"]) for text in said)


def _not_same(clue, facts, size):
    said = _attr(facts)["has_not"]
    return tuple(text.format(who=clue["who"], v=clue["v"]) for text in said)


WORDINGS = {
    "on_floor": _on_floor,
    "not_floor": _not_floor,
    "end": _end,
    "higher": _higher,
    "above": _above,
    "gap": _gap,
    "neighbour": _neighbour,
    "between": _between,
    "same": _same,
    "not_same": _not_same,
}


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _english(clue, facts) -> str:
    size = len(facts["people"])
    return WORDINGS[clue["type"]](clue, facts, size)[clue["say"]]


# --------------------------------------------------------------------------
# the puzzle as a constraint problem


def _vars(facts, clue) -> tuple[str, ...]:
    kind = clue["type"]
    if kind == "between":
        return tuple(_var(facts, clue[key]) for key in ("c", "a", "b"))
    if kind in ("same", "not_same"):
        return (_var(facts, clue["who"]), _var(facts, clue["v"]))
    if kind in ("on_floor", "not_floor", "end"):
        return (_var(facts, clue["a"]),)
    return (_var(facts, clue["a"]), _var(facts, clue["b"]))


def _check(clue, size: int):
    """The clue as a test on floor numbers."""
    kind = clue["type"]
    if kind == "on_floor":
        return lambda a, f=clue["f"]: a == f
    if kind == "not_floor":
        return lambda a, f=clue["f"]: a != f
    if kind == "end":
        return lambda a, f=(size if clue["top"] else 1): a == f
    if kind == "higher":
        return lambda a, b: a > b
    if kind == "above":
        return lambda a, b: a == b + 1
    if kind == "gap":
        return lambda a, b, k=clue["k"]: a == b + k
    if kind == "neighbour":
        return lambda a, b: abs(a - b) == 1
    if kind == "between":
        return lambda c, a, b: min(a, b) < c < max(a, b)
    if kind == "same":
        return lambda a, b: a == b
    if kind == "not_same":
        return lambda a, b: a != b
    raise ValueError(f"unknown clue type {kind!r}")


def clue_objects(facts) -> list[Clue]:
    """The clues as the solver and the tracer see them, numbered as in the prompt."""
    size = len(facts["people"])
    return [
        Clue(
            text=f"clue {number} ({_english(clue, facts)})",
            vars=_vars(facts, clue),
            check=_check(clue, size),
            short=f"clue {number}",
        )
        for number, clue in enumerate(facts["clues"], start=1)
    ]


def _domains(facts) -> dict:
    size = len(facts["people"])
    floors = list(range(1, size + 1))
    names = [_var(facts, ref) for ref in facts["people"] + facts["values"]]
    return {name: list(floors) for name in names}


def _distinct(facts) -> list[tuple[str, ...]]:
    return [
        tuple(_var(facts, person) for person in facts["people"]),
        tuple(_var(facts, value) for value in facts["values"]),
    ]


def _answer(facts, floors: dict) -> str:
    """Read the answer to this puzzle's question out of one assignment."""
    question = facts["question"]
    kind = question["type"]
    people = facts["people"]
    values = facts["values"]
    if kind == "floor_of":
        return str(floors[_var(facts, question["who"])])
    if kind == "who_on":
        wanted = question["f"]
    elif kind == "who_has":
        wanted = floors[_var(facts, question["v"])]
    else:
        wanted = floors[_var(facts, question["who"])]
        return next(
            (value for value in values if floors[_var(facts, value)] == wanted),
            "nothing",
        )
    return next(
        (person for person in people if floors[_var(facts, person)] == wanted),
        "nobody",
    )


def _pinned(clue, size: int) -> dict:
    """The floors this clue fixes on its own, by reference."""
    kind = clue["type"]
    if kind == "on_floor":
        return {clue["a"]: clue["f"]}
    if kind == "end":
        return {clue["a"]: size if clue["top"] else 1}
    if kind == "gap" and clue["k"] == size - 1:
        return {clue["a"]: size, clue["b"]: 1}
    return {}


def _gives_away(facts) -> bool:
    """Does one clue on its own answer the question? Then it is not a puzzle."""
    question = facts["question"]
    kind = question["type"]
    size = len(facts["people"])
    for clue in facts["clues"]:
        pinned = _pinned(clue, size)
        if kind == "who_on" and any(
            ref in facts["people"] and floor == question["f"]
            for ref, floor in pinned.items()
        ):
            return True
        if kind == "floor_of" and question["who"] in pinned:
            return True
        if clue["type"] != "same":
            continue
        if kind == "who_has" and clue["v"] == question["v"]:
            return True
        if kind == "attr_of" and clue["who"] == question["who"]:
            return True
    return False


# --------------------------------------------------------------------------
# prompt and trace


def _listed(facts) -> str:
    attribute = _attr(facts)
    values = facts["values"]
    if attribute["article"]:
        return and_list(f"a {value}" for value in values)
    return and_list(values)


def _setting(facts) -> str:
    people = facts["people"]
    size = len(people)
    return (
        f"{size} friends ({', '.join(people)}) live in a block of {size} flats, "
        f"one flat on each floor, with the floors numbered 1 to {size} from the "
        f"bottom, so floor 1 is the bottom floor and floor {size} is the top. "
        + _attr(facts)["setting"].format(listed=_listed(facts))
    )


def _question_text(facts) -> str:
    question = facts["question"]
    kind = question["type"]
    attribute = _attr(facts)
    if kind == "who_on":
        return f"Who lives on floor {question['f']}? {NAME_ONLY}"
    if kind == "floor_of":
        return f"On which floor does {question['who']} live? {FLOOR_ONLY}"
    if kind == "who_has":
        return f"{attribute['ask_who'].format(v=question['v'])} {NAME_ONLY}"
    return attribute["ask_value"].format(who=question["who"])


def _closing(facts, answer: str) -> str:
    question = facts["question"]
    kind = question["type"]
    statement = _attr(facts)["statement"]
    if kind == "who_on":
        return f"Floor {question['f']} is {answer}'s."
    if kind == "floor_of":
        return f"{question['who']} lives on floor {answer}."
    if kind == "who_has":
        return statement.format(who=answer, v=question["v"])
    return statement.format(who=question["who"], v=answer)


@register
class FloorGrid(Generator):
    name = "floor_grid"
    levels = range(1, 7)
    styles = ("elimination", "cases")
    attempts = 200

    def solve(self, facts: dict) -> set[str]:
        blocks = all_solutions(_domains(facts), clue_objects(facts), _distinct(facts))
        return {_answer(facts, floors) for floors in blocks}

    def _prompt(self, facts: dict) -> str:
        lines = [_setting(facts)]
        lines += [
            f"{number}. {_capitalised(_english(clue, facts))}."
            for number, clue in enumerate(facts["clues"], start=1)
        ]
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        size = len(facts["people"])
        sentences, floors = deduce(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            style,
            label=lambda floor: f"floor {floor}",
        )
        answer = _answer(facts, floors)
        order = sorted(facts["people"], key=lambda person: floors[_var(facts, person)])
        paired = []
        for person in order:
            value = next(
                value
                for value in facts["values"]
                if floors[_var(facts, value)] == floors[_var(facts, person)]
            )
            paired.append(f"{person} ({value})")
        opening = (
            f"The floors run 1 to {size} with floor 1 at the bottom, so a floor "
            f"above another has the higher number."
        )
        lines = [
            opening,
            *sentences,
            f"From floor 1 up: {', '.join(paired)}.",
            _closing(facts, answer),
            f"ANSWER: {answer}",
        ]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        attr = rng.randrange(len(ATTRIBUTES))
        values = rng.sample(ATTRIBUTES[attr]["values"], size)
        people = rng.sample(NAMES, size)
        floors = list(range(1, size + 1))
        on = dict(zip(people, rng.sample(floors, size)))
        on.update(zip(values, rng.sample(floors, size)))
        facts = {
            "attr": attr,
            "people": people,
            "values": values,
            "clues": [],
            "question": self._draw_question(rng, people, values, size),
        }
        clues = self._clue_set(rng, facts, on, size)
        if clues is None:
            return None
        facts["clues"] = clues
        if _gives_away(facts) or self._trivial(facts):
            return None
        return facts

    def _trivial(self, facts) -> bool:
        """At small sizes, check exactly that no one clue already answers it."""
        if len(facts["people"]) > EXACT_MAX:
            return False
        return answered_by_one_clue(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            lambda floors: _answer(facts, floors),
        )

    def _draw_question(self, rng, people, values, size) -> dict:
        kind = rng.choice(("who_on", "floor_of", "who_has", "attr_of"))
        if kind == "who_on":
            return {"type": kind, "f": rng.randint(1, size)}
        if kind == "who_has":
            return {"type": kind, "v": rng.choice(values)}
        return {"type": kind, "who": rng.choice(people)}

    def _clue_set(self, rng, facts, on, size) -> list | None:
        """True clues, added until the block is forced, then thinned out."""
        refs = facts["people"] + facts["values"]
        pairs = [(a, b) for a in refs for b in refs if on[a] != on[b]]
        crossing = [
            (person, value)
            for person in facts["people"]
            for value in facts["values"]
        ]

        def say():
            return rng.randrange(PHRASINGS)

        anchors = [
            {"type": "on_floor", "a": ref, "f": on[ref], "say": say()} for ref in refs
        ] + [
            {"type": "end", "a": ref, "top": on[ref] == size, "say": say()}
            for ref in refs
            if on[ref] in (1, size)
        ]
        sames = [
            {"type": "same", "who": person, "v": value, "say": say()}
            for person, value in crossing
            if on[person] == on[value]
        ]
        not_sames = [
            {"type": "not_same", "who": person, "v": value, "say": say()}
            for person, value in crossing
            if on[person] != on[value]
        ]
        highers = [
            {"type": "higher", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if on[a] > on[b]
        ]
        aboves = [
            {"type": "above", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if on[a] == on[b] + 1
        ]
        gaps = [
            {"type": "gap", "a": a, "b": b, "k": on[a] - on[b], "say": say()}
            for a, b in pairs
            if on[a] - on[b] >= 2
        ]
        neighbours = [
            {"type": "neighbour", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if a < b and abs(on[a] - on[b]) == 1
        ]
        betweens = [
            {"type": "between", "c": c, "a": a, "b": b, "say": say()}
            for c in refs
            for a, b in pairs
            if a < b and min(on[a], on[b]) < on[c] < max(on[a], on[b])
        ]
        not_floors = [
            {"type": "not_floor", "a": ref, "f": floor, "say": say()}
            for ref in refs
            for floor in range(1, size + 1)
            if floor != on[ref]
        ]
        rng.shuffle(anchors)
        rest = interleaved(
            rng,
            [highers, aboves, gaps, neighbours, betweens, sames, not_sames, not_floors],
        )
        chosen = anchors[: rng.randint(1, 2)]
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
