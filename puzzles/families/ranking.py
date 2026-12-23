"""People ranked by one attribute: taller than, k-th from the top, between."""

import random

from puzzles.core import NAMES, Generator, interleaved, ordinal, register
from puzzles.csp import (
    EXACT_GIVEAWAY_MAX,
    Clue,
    all_solutions,
    answered_by_one_clue,
    deduce,
)

# Each scenario words the same order in a different way.
SCENARIOS = (
    {"attr": "height", "base": "tall", "more": "taller", "less": "shorter",
     "top": "tallest", "bottom": "shortest"},
    {"attr": "age", "base": "old", "more": "older", "less": "younger",
     "top": "oldest", "bottom": "youngest"},
    {"attr": "weight", "base": "heavy", "more": "heavier", "less": "lighter",
     "top": "heaviest", "bottom": "lightest"},
    {"attr": "score", "base": "high-scoring", "more": "higher-scoring",
     "less": "lower-scoring", "top": "highest scorer", "bottom": "lowest scorer"},
)
PHRASINGS = 3
NAME_ONLY = "Answer with the name only."
NUMBER_ONLY = "Answer with the position number only."


def _above(clue, facts, words):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} is {words['more']} than {b}",
        f"{b} is {words['less']} than {a}",
        f"{b} is not as {words['base']} as {a}",
    )


def _counted(k: int) -> str:
    if k == 1:
        return "nobody is"
    if k == 2:
        return "exactly 1 of them is"
    return f"exactly {k - 1} of them are"


def _top(clue, facts, words):
    a, k = clue["a"], clue["k"]
    counted = _counted(k)
    return (
        f"{a} is in position {k}",
        f"{counted} {words['more']} than {a}",
        f"{a} is {ordinal(k)} in the ranking",
    )


def _bottom(clue, facts, words):
    a, k = clue["a"], clue["k"]
    counted = _counted(k)
    return (
        f"{a} is {ordinal(k)} from the bottom of the ranking",
        f"{counted} {words['less']} than {a}",
        f"{a} is {ordinal(k)} when the ranking is read upwards",
    )


def _between(clue, facts, words):
    c, a, b = clue["c"], clue["a"], clue["b"]
    return (
        f"{c} is between {a} and {b} in the ranking",
        f"exactly one of {a} and {b} is {words['more']} than {c}",
        f"{c}'s {words['attr']} is between {a}'s and {b}'s",
    )


def _capitalised(text: str) -> str:
    """Upper-case the first letter only; `str.capitalize` would lower the rest."""
    return text[:1].upper() + text[1:]


def _vars(clue):
    if clue["type"] == "between":
        return (clue["c"], clue["a"], clue["b"])
    if clue["type"] == "above":
        return (clue["a"], clue["b"])
    return (clue["a"],)


def _check(clue, size):
    kind = clue["type"]
    if kind == "above":
        return lambda a, b: a < b
    if kind == "top":
        return lambda a, k=clue["k"]: a == k
    if kind == "bottom":
        return lambda a, k=size + 1 - clue["k"]: a == k
    return lambda c, a, b: min(a, b) < c < max(a, b)


WORDINGS = {"above": _above, "top": _top, "bottom": _bottom, "between": _between}


def _english(clue, facts):
    words = SCENARIOS[facts["scenario"]]
    return WORDINGS[clue["type"]](clue, facts, words)[clue["say"]]


def clue_objects(facts) -> list[Clue]:
    """The clues as the solver and the tracer see them, numbered as in the prompt."""
    size = len(facts["people"])
    return [
        Clue(
            text=f"clue {number} ({_english(clue, facts)})",
            vars=_vars(clue),
            check=_check(clue, size),
            short=f"clue {number}",
        )
        for number, clue in enumerate(facts["clues"], start=1)
    ]


def _domains(facts):
    size = len(facts["people"])
    return {person: list(range(1, size + 1)) for person in facts["people"]}


def _distinct(facts):
    return [tuple(facts["people"])]


def _answer(facts, order: dict) -> str:
    """Read the answer to this puzzle's question out of one ranking."""
    question = facts["question"]
    kind = question["type"]
    if kind == "position_of":
        return str(order[question["who"]])
    if kind == "who_at":
        wanted = question["k"]
    elif kind == "who_from_bottom":
        wanted = len(facts["people"]) + 1 - question["k"]
    else:
        wanted = order[question["who"]] - 1
    # "nobody" where the question has no answer in this order: `solve` is called
    # on facts of its own, where the asked person may come first of all.
    return next((person for person, rank in order.items() if rank == wanted), "nobody")


def _gives_away(facts) -> bool:
    """Does one clue on its own answer the question? Then it is not a puzzle."""
    question, clues = facts["question"], facts["clues"]
    kind = question["type"]
    size = len(facts["people"])
    if kind == "position_of":
        return any(
            clue["type"] in ("top", "bottom") and clue["a"] == question["who"]
            for clue in clues
        )
    if kind in ("who_at", "who_from_bottom"):
        wanted = question["k"] if kind == "who_at" else size + 1 - question["k"]
        return any(
            clue["k"] == (wanted if clue["type"] == "top" else size + 1 - wanted)
            for clue in clues
            if clue["type"] in ("top", "bottom")
        )
    return False


def _question_text(facts) -> str:
    question = facts["question"]
    kind = question["type"]
    if kind == "who_at":
        return f"Who is {ordinal(question['k'])} in the ranking? {NAME_ONLY}"
    if kind == "who_from_bottom":
        return f"Who is {ordinal(question['k'])} from the bottom? {NAME_ONLY}"
    if kind == "position_of":
        return f"What is {question['who']}'s position in the ranking? {NUMBER_ONLY}"
    return f"Who comes immediately above {question['who']} in the ranking? {NAME_ONLY}"


def _closing(facts, answer: str) -> str:
    question = facts["question"]
    kind = question["type"]
    if kind == "who_at":
        return f"Position {question['k']} is {answer}."
    if kind == "who_from_bottom":
        return f"{ordinal(question['k'])} from the bottom is {answer}."
    if kind == "position_of":
        return f"{question['who']} is in position {answer}."
    return f"Immediately above {question['who']} is {answer}."


@register
class Ranking(Generator):
    name = "ranking"
    levels = range(1, 7)
    styles = ("elimination", "cases")

    def solve(self, facts: dict) -> set[str]:
        orders = all_solutions(_domains(facts), clue_objects(facts), _distinct(facts))
        return {_answer(facts, order) for order in orders}

    def _prompt(self, facts: dict) -> str:
        words = SCENARIOS[facts["scenario"]]
        people = facts["people"]
        lines = [
            f"{len(people)} friends ({', '.join(people)}) are ranked by "
            f"{words['attr']} from {words['top']} (position 1) to {words['bottom']} "
            f"(position {len(people)}). No two of them are equal."
        ]
        lines += [
            f"{number}. {_capitalised(_english(clue, facts))}."
            for number, clue in enumerate(facts["clues"], start=1)
        ]
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        words = SCENARIOS[facts["scenario"]]
        people = facts["people"]
        sentences, order = deduce(
            _domains(facts), clue_objects(facts), _distinct(facts), style, label=ordinal
        )
        ranked = sorted(people, key=lambda person: order[person])
        answer = _answer(facts, order)
        lines = [f"Positions run 1 ({words['top']}) to {len(people)} ({words['bottom']})."]
        lines += sentences
        lines.append(f"Order from {words['top']} to {words['bottom']}: {', '.join(ranked)}.")
        lines.append(_closing(facts, answer))
        lines.append(f"ANSWER: {answer}")
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        people = rng.sample(NAMES, size)
        ranks = list(range(1, size + 1))
        rng.shuffle(ranks)
        order = dict(zip(people, ranks))
        facts = {
            "scenario": rng.randrange(len(SCENARIOS)),
            "people": people,
            "clues": [],
            "question": self._draw_question(rng, people, order, size),
        }
        clues = self._clue_set(rng, facts, order, size)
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
            lambda order: _answer(facts, order),
        )

    def _draw_question(self, rng, people, order, size) -> dict:
        kinds = ["who_at", "who_from_bottom", "position_of", "just_above"]
        kind = rng.choice(kinds)
        if kind in ("who_at", "who_from_bottom"):
            return {"type": kind, "k": rng.randint(1, size)}
        if kind == "position_of":
            return {"type": kind, "who": rng.choice(people)}
        below = [person for person in people if order[person] > 1]
        return {"type": kind, "who": rng.choice(below)}

    def _clue_set(self, rng, facts, order, size) -> list | None:
        """True clues, added until the ranking is forced, then thinned out."""
        anchors = [
            {"type": kind, "a": person, "k": k, "say": rng.randrange(PHRASINGS)}
            for person in facts["people"]
            for kind, k in (("top", order[person]), ("bottom", size + 1 - order[person]))
        ]
        aboves = [
            {"type": "above", "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for a in facts["people"]
            for b in facts["people"]
            if order[a] < order[b]
        ]
        betweens = [
            {"type": "between", "c": c, "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for c in facts["people"]
            for a in facts["people"]
            for b in facts["people"]
            if order[a] < order[c] < order[b]
        ]
        rng.shuffle(anchors)
        rest = interleaved(rng, [aboves, betweens])
        # One or two anchors first: without a fixed point the deduction has
        # nothing to start from and ends up as a search.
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
