"""Syllogism: two or three categorical premises, and which conclusion follows.

HELD OUT. This family is never trained on; it exists to measure whether the
fine-tuned model generalises to a mechanism it has never met, so a wrong item
moves the headline number rather than one row of training data.

A conclusion follows only if it is true in *every* situation the premises
allow, so `solve` enumerates those situations. A situation is fixed by which
kinds of individual exist: with `c` categories there are `2 ** c` kinds (one
per subset of the categories an individual belongs to), and a situation is any
set of kinds, so a model is a bitmask over kinds. How many individuals of a
kind there are never matters to "all", "no", "some" and "some ... not", so this
enumeration is exactly the enumeration over small universes, with the
duplicates removed.

Universal premises only forbid kinds, so every model is a subset of the kinds
left allowed by them; the search enumerates the submasks of that set and keeps
those meeting the existential premises and leaving no category empty.

The reading is stated in the prompt and is the standard one: "some A are B"
means at least one and does not imply "some A are not B", and every category
named has at least one member.
"""

import random
from functools import lru_cache

from puzzles.core import Generator, and_list, interleaved, register

PHRASINGS = 3
LETTERS = "ABCDE"
FORMS = ("all", "no", "some", "some_not")
SYMMETRIC = ("no", "some")

# (plural, singular)
CATEGORIES = (
    ("dancers", "dancer"), ("singers", "singer"), ("poets", "poet"),
    ("painters", "painter"), ("teachers", "teacher"), ("doctors", "doctor"),
    ("farmers", "farmer"), ("cyclists", "cyclist"), ("sailors", "sailor"),
    ("students", "student"), ("engineers", "engineer"), ("bakers", "baker"),
    ("soldiers", "soldier"), ("writers", "writer"), ("chemists", "chemist"),
    ("gardeners", "gardener"), ("pilots", "pilot"), ("nurses", "nurse"),
    ("tailors", "tailor"), ("potters", "potter"), ("weavers", "weaver"),
    ("drivers", "driver"), ("climbers", "climber"), ("jugglers", "juggler"),
)

# Per level: how many premises, which chain shapes, how many lettered options.
# A chain runs through the categories in order: premise i links category i to
# category i + 1. "all" steps carry a relation along, a leading "some" weakens
# it, and a closing "no" turns it round, which is the whole of what follows.
PLANS = {
    1: (2, (("all", "all"),), 3),
    2: (2, (("all", "all"), ("all", "no"), ("some", "all")), 3),
    3: (2, (("all", "all"), ("all", "no"), ("some", "all"), ("some", "no")), 4),
    4: (3, (("all", "all", "all"), ("some", "all", "all")), 4),
    5: (
        3,
        (
            ("all", "all", "all"), ("all", "all", "no"),
            ("some", "all", "all"), ("some", "all", "no"),
        ),
        4,
    ),
    6: (
        3,
        (
            ("all", "all", "all"), ("all", "all", "no"),
            ("some", "all", "all"), ("some", "all", "no"),
        ),
        5,
    ),
}

READING = (
    'Read the statements this way: "all A are B" means every A is a B; "no A are '
    'B" means no A is a B; "some A are B" means at least one A is a B, and does '
    'not imply that some A are not B; "some A are not B" means at least one A is '
    "not a B, and does not imply that some A are B. Every group named has at "
    "least one member. A conclusion follows only if it must be true in every "
    "situation in which all the premises are true."
)


# --- the models ------------------------------------------------------------


@lru_cache(maxsize=None)
def _masks(count: int):
    """For `count` categories: the kinds of individual in each category, in both.

    A kind is a subset of the categories, written as the bits of its index; a
    model is a set of kinds, written as the bits of a mask over kind indices.
    """
    kinds = 1 << count
    has = tuple(
        sum(1 << kind for kind in range(kinds) if kind >> which & 1)
        for which in range(count)
    )
    both = tuple(
        tuple(
            sum(
                1 << kind
                for kind in range(kinds)
                if (kind >> first & 1) and (kind >> second & 1)
            )
            for second in range(count)
        )
        for first in range(count)
    )
    only = tuple(
        tuple(
            sum(
                1 << kind
                for kind in range(kinds)
                if (kind >> first & 1) and not (kind >> second & 1)
            )
            for second in range(count)
        )
        for first in range(count)
    )
    return has, both, only


def _holds(statement: dict, model: int, count: int) -> bool:
    """Is the statement true in this model?"""
    _, both, only = _masks(count)
    form, first, second = statement["form"], statement["a"], statement["b"]
    if form == "all":
        return not model & only[first][second]
    if form == "no":
        return not model & both[first][second]
    if form == "some":
        return bool(model & both[first][second])
    if form == "some_not":
        return bool(model & only[first][second])
    raise ValueError(f"unknown statement form {form!r}")


def _models(facts: dict) -> list[int]:
    """Every model of the premises, smallest mask last (submasks descend)."""
    count = len(facts["categories"])
    has, both, only = _masks(count)
    forbidden = 0
    existential = []
    for premise in facts["premises"]:
        if premise["form"] == "all":
            forbidden |= only[premise["a"]][premise["b"]]
        elif premise["form"] == "no":
            forbidden |= both[premise["a"]][premise["b"]]
        else:
            existential.append(premise)
    allowed = ((1 << (1 << count)) - 1) & ~forbidden
    found = []
    model = allowed
    while True:
        if all(model & mask for mask in has) and all(
            _holds(premise, model, count) for premise in existential
        ):
            found.append(model)
        if model == 0:
            return found
        model = (model - 1) & allowed


def _smallest(models: list[int]) -> int:
    """The model with the fewest kinds of individual, for the shortest picture."""
    return min(models, key=lambda model: (bin(model).count("1"), model))


# --- wording ---------------------------------------------------------------


def _a(word: str) -> str:
    return f"an {word}" if word[0] in "aeiou" else f"a {word}"


def _words(statement: dict, categories: list) -> tuple[str, ...]:
    """Three ways of saying one categorical statement."""
    plural, singular = categories[statement["a"]]
    other_plural, other = categories[statement["b"]]
    form = statement["form"]
    if form == "all":
        return (
            f"all {plural} are {other_plural}",
            f"every {singular} is {_a(other)}",
            f"any {singular} you pick is {_a(other)}",
        )
    if form == "no":
        return (
            f"no {plural} are {other_plural}",
            f"not a single {singular} is {_a(other)}",
            f"none of the {plural} is {_a(other)}",
        )
    if form == "some":
        return (
            f"some {plural} are {other_plural}",
            f"at least one {singular} is {_a(other)}",
            f"there is {_a(singular)} who is also {_a(other)}",
        )
    if form == "some_not":
        return (
            f"some {plural} are not {other_plural}",
            f"at least one {singular} is not {_a(other)}",
            f"there is {_a(singular)} who is not {_a(other)}",
        )
    raise ValueError(f"unknown statement form {form!r}")


def _english(statement: dict, categories: list) -> str:
    return _words(statement, categories)[statement["say"]]


def _plain(form: str, first: int, second: int, categories: list) -> str:
    """The same statement in the plainest wording, for the write-up."""
    return _words({"form": form, "a": first, "b": second}, categories)[0]


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _person(kind: int, categories: list) -> str:
    """One individual of this kind, named by the groups it belongs to."""
    members = [which for which in range(len(categories)) if kind >> which & 1]
    if not members:
        return "one person in none of the groups"
    if len(members) == 1:
        return f"one {categories[members[0]][1]}"
    rest = and_list(_a(categories[which][1]) for which in members[1:])
    return f"one {categories[members[0]][1]} who is also {rest}"


def _picture(model: int, categories: list) -> str:
    """The individuals of a model, listed.

    Semicolons, not "and": a person is already described with "and", so
    "one soldier who is also a writer and a singer and one sailor" would not
    say how many people are in the room.
    """
    kinds = [kind for kind in range(1 << len(categories)) if model >> kind & 1]
    return "; ".join(_person(kind, categories) for kind in kinds)


def _why_false(statement: dict, categories: list) -> str:
    """Why the statement fails in a model that was chosen to make it fail."""
    plural, singular = categories[statement["a"]]
    _, other = categories[statement["b"]]
    form = statement["form"]
    if form == "all":
        return f"one of the {plural} there is not {_a(other)}"
    if form == "no":
        return f"someone there is both {_a(singular)} and {_a(other)}"
    if form == "some":
        return f"no one there is both {_a(singular)} and {_a(other)}"
    return f"every {singular} there is {_a(other)}"


# --- the derivation --------------------------------------------------------


# (what has been carried along, the next premise's form) -> what now holds.
CHAIN = {
    ("all", "all"): "all",
    ("all", "no"): "no",
    ("some", "all"): "some",
    ("some", "no"): "some_not",
}


def _steps(facts: dict) -> list[int]:
    """Which premise links each consecutive pair of categories, in chain order."""
    premises = facts["premises"]
    order = []
    for first in range(len(facts["categories"]) - 1):
        pair = {first, first + 1}
        order.append(
            next(
                number
                for number, premise in enumerate(premises)
                if {premise["a"], premise["b"]} == pair
            )
        )
    return order


def _derive(facts: dict, style: str) -> tuple[list[str], tuple[str, int, int]]:
    """Walk the chain, writing down what each premise adds."""
    categories = facts["categories"]
    premises = facts["premises"]
    order = _steps(facts)
    last = len(categories) - 1
    first = premises[order[0]]
    form = first["form"]
    if form not in ("all", "some"):
        raise ValueError(f"a chain cannot open with {form!r}")
    said = _english(first, categories)
    if first["a"] == 0:
        lines = [f"Premise {order[0] + 1} says {said}."]
    else:
        # "Some singers are dancers" is the same claim as "some dancers are
        # singers"; the chain needs it the second way round.
        turned = _plain(form, 0, 1, categories)
        lines = [f"Premise {order[0] + 1} says {said}, which is to say {turned}."]
    carried = (form, 0, 1)
    for step in order[1:]:
        premise = premises[step]
        now = CHAIN.get((carried[0], premise["form"]))
        if now is None:
            raise ValueError(f"{carried[0]} cannot be carried through {premise['form']}")
        carried = (now, 0, premise["a"] if premise["b"] == carried[2] else premise["b"])
        joined = _plain(now, carried[1], carried[2], categories)
        if style == "chain":
            lines.append(
                f"Premise {step + 1} says {_english(premise, categories)}, so {joined}."
            )
        else:
            lines.append(
                f"Adding premise {step + 1}, {_english(premise, categories)}, gives "
                f"{joined}."
            )
    if carried[2] != last:
        raise ValueError("the chain did not reach the last category")
    return lines, carried


def _matches(option: dict, derived: tuple[str, int, int]) -> bool:
    form, first, second = derived
    if option["form"] != form:
        return False
    if (option["a"], option["b"]) == (first, second):
        return True
    return form in SYMMETRIC and (option["b"], option["a"]) == (first, second)


# --- the puzzle ------------------------------------------------------------


def _follows(facts: dict, statement: dict, models: list[int]) -> bool:
    count = len(facts["categories"])
    return all(_holds(statement, model, count) for model in models)


ASK = (
    "Which one of the conclusions below follows from the premises? Exactly one of "
    "them does."
)
CLOSING = "Answer with that conclusion's letter only."


def _counterexample(facts: dict, letter: str, option: dict, style: str) -> str:
    categories = facts["categories"]
    count = len(categories)
    against = [
        model for model in _models(facts) if not _holds(option, model, count)
    ]
    picture = _picture(_smallest(against), categories)
    reason = _why_false(option, categories)
    if style == "chain":
        return (
            f"{letter} does not follow. Take exactly these people: {picture}. Every "
            f"premise holds there, yet {reason}."
        )
    return (
        f"{letter} is out. Take exactly these people: {picture}. That fits all the "
        f"premises, but {reason}."
    )


@register
class Syllogism(Generator):
    name = "syllogism"
    levels = range(1, 7)
    styles = ("chain", "options")
    attempts = 60

    def solve(self, facts: dict) -> set[str]:
        models = _models(facts)
        return {
            LETTERS[number]
            for number, option in enumerate(facts["options"])
            if _follows(facts, option, models)
        }

    def _prompt(self, facts: dict) -> str:
        categories = facts["categories"]
        lines = ["Take these premises to be true:"]
        lines += [
            f"{number}. {_capitalised(_english(premise, categories))}."
            for number, premise in enumerate(facts["premises"], start=1)
        ]
        lines.append(READING)
        lines.append(ASK)
        lines += [
            f"{LETTERS[number]}. {_capitalised(_english(option, categories))}."
            for number, option in enumerate(facts["options"])
        ]
        lines.append(CLOSING)
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        derivation, derived = _derive(facts, style)
        letter = next(
            LETTERS[number]
            for number, option in enumerate(facts["options"])
            if _matches(option, derived)
        )
        others = [
            (LETTERS[number], option)
            for number, option in enumerate(facts["options"])
            if LETTERS[number] != letter
        ]
        rejected = [
            _counterexample(facts, each, option, style) for each, option in others
        ]
        if style == "chain":
            lines = [
                "Follow the premises from one group to the next; in the groups listed "
                "later, everyone belongs only to the groups named for them.",
                *derivation,
                f"That is conclusion {letter}.",
                *rejected,
                f"So {letter} is the conclusion that follows.",
            ]
        else:
            lines = [
                "A conclusion is out as soon as one group of people fits the premises "
                "and not it; everyone listed belongs only to the groups named for them.",
                *rejected,
                *derivation,
                f"That is conclusion {letter}, so {letter} is the one that follows.",
            ]
        return "\n".join(lines + [f"ANSWER: {letter}"])

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        count, shapes, options = PLANS[level]
        categories = [list(pair) for pair in rng.sample(CATEGORIES, count + 1)]
        shape = rng.choice(shapes)
        premises = []
        for step, form in enumerate(shape):
            first, second = step, step + 1
            if form in SYMMETRIC and rng.random() < 0.5:
                first, second = second, first
            premises.append(
                {
                    "form": form,
                    "a": first,
                    "b": second,
                    "say": rng.randrange(PHRASINGS),
                }
            )
        shown = rng.sample(premises, len(premises))
        facts = {"categories": categories, "premises": shown, "options": []}
        models = _models(facts)
        if not models:
            return None  # premises that contradict each other prove anything
        carried = shape[0]
        for form in shape[1:]:
            carried = CHAIN[(carried, form)]
        right = {"form": carried, "a": 0, "b": count}
        if carried in SYMMETRIC and rng.random() < 0.5:
            right = {"form": carried, "a": count, "b": 0}
        if not _follows(facts, right, models):
            return None
        wrong = self._distractors(rng, facts, models, right, options - 1, count + 1)
        if wrong is None:
            return None
        drawn = wrong + [right]
        chosen = rng.sample(drawn, len(drawn))
        facts["options"] = [
            dict(option, say=rng.randrange(PHRASINGS)) for option in chosen
        ]
        return facts

    def _distractors(self, rng, facts, models, right, wanted, size):
        """Conclusions that do not follow, favouring the two end categories."""
        ends = []
        rest = []
        for form in FORMS:
            for first in range(size):
                for second in range(size):
                    if first == second:
                        continue
                    option = {"form": form, "a": first, "b": second}
                    if _key(option) == _key(right):
                        continue
                    if _follows(facts, option, models):
                        continue
                    pair = {first, second}
                    (ends if pair == {0, size - 1} else rest).append(option)
        pool = interleaved(rng, [ends, rest])
        picked: list[dict] = []
        seen = {_key(right)}
        for option in pool:
            if len(picked) == wanted:
                break
            if _key(option) in seen:
                continue
            seen.add(_key(option))
            picked.append(option)
        return picked if len(picked) == wanted else None


def _key(option: dict) -> tuple:
    """What makes two options the same claim; "no A are B" is "no B are A"."""
    if option["form"] in SYMMETRIC:
        return (option["form"], *sorted((option["a"], option["b"])))
    return (option["form"], option["a"], option["b"])
