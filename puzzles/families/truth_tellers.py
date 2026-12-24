"""Truth-tellers: knights who always tell the truth, knaves who always lie.

HELD OUT. This family is never trained on; it exists to measure whether the
fine-tuned model generalises to a mechanism it has never met, so a wrong item
moves the headline number rather than one row of training data.

One boolean per person, true when that person is a knight. A statement by `s`
whose content is `C` is exactly the biconditional `t[s] <-> C`: a knight's
statement is true and a knave's is false, so the biconditional holds whichever
the speaker turns out to be. `solve` enumerates all 2^n assignments and keeps
the ones satisfying every biconditional, which is the whole of the puzzle.

`puzzles.csp` is deliberately not used. Two of the statement forms ("at least
one of us is a knave", "all of us are knaves") range over everybody, and `Clue`
refuses a clue naming more than `MAX_CLUE_VARS` = 3 variables; what a trace has
to show here is unit propagation over biconditionals rather than the domain
filtering `deduce` narrates. `_assignments` is the same exhaustive search
`all_solutions` would have run, with boolean domains and no distinct groups.
"""

import itertools
import random

from puzzles.core import NAMES, Generator, NeedsSplit, and_list, register

PHRASINGS = 3
# How deep the write-up may nest "suppose X is a knight" before the puzzle is
# thrown away and another drawn. Deeper nesting reads as a search, not a proof.
MAX_DEPTH = 3
# Statement sets tried for one drawn set of roles before giving up on it.
DRAWS = 30

FRAMES = ("{who} says", "{who} tells you", "{who} declares")
SIZES = {1: 3, 2: 4, 3: 4, 4: 5, 5: 6, 6: 7}
# "X is a knave" alone is an exclusive-or over the people, and a set of those
# never has one solution: flipping everyone in a component gives another. Every
# level therefore has a form that breaks the symmetry.
FORMS_BY_LEVEL = {
    1: ("knave", "both_knights"),
    2: ("knave", "both_knights", "knight_or"),
    3: ("knave", "both_knights", "knight_or", "some_knave"),
    4: ("knave", "both_knights", "knight_or", "some_knave", "all_knaves"),
    5: ("knave", "both_knights", "knight_or", "some_knave", "all_knaves"),
    6: ("knave", "both_knights", "knight_or", "some_knave", "all_knaves"),
}
# "who" asks for a comma-separated list of names, which `evalkit.answers`
# compares as a string: a model that reasons correctly and lists the names in
# another order would score zero. This family exists to measure generalisation
# to a mechanism never trained on, so it asks only questions whose answer has
# one written form.
# Mostly "count", because "type_of" is a choice between two words and a model
# that guesses one of them every time would score about half, which would
# flatter the unseen figure this family exists to measure.
QUESTIONS = ("count", "count", "type_of")


# --- the statements --------------------------------------------------------


def _content(statement: dict, people: list, truthful: dict) -> bool:
    """Is what the statement says true, under this assignment of types?"""
    kind = statement["type"]
    if kind == "knave":
        return not truthful[statement["x"]]
    if kind == "both_knights":
        return truthful[statement["x"]] and truthful[statement["y"]]
    if kind == "knight_or":
        return truthful[statement["x"]] or truthful[statement["y"]]
    if kind == "some_knave":
        return not all(truthful[who] for who in people)
    if kind == "all_knaves":
        return not any(truthful[who] for who in people)
    raise ValueError(f"unknown statement type {kind!r}")


def _assignments(facts: dict) -> list[dict]:
    """Every assignment of types under which each person's statement fits them."""
    people = facts["people"]
    statements = facts["statements"]
    found = []
    for bits in itertools.product((False, True), repeat=len(people)):
        truthful = dict(zip(people, bits))
        if all(
            truthful[statement["by"]] == _content(statement, people, truthful)
            for statement in statements
        ):
            found.append(truthful)
    return found


def _words(statement: dict, people: list) -> tuple[str, ...]:
    """Three ways of saying the same thing, so wording is never the signal."""
    size = len(people)
    kind = statement["type"]
    if kind == "knave":
        x = statement["x"]
        return (f"{x} is a knave", f"{x} always lies", f"{x} is not a knight")
    if kind == "both_knights":
        x, y = statement["x"], statement["y"]
        return (
            f"{x} and {y} are both knights",
            f"both {x} and {y} always tell the truth",
            f"{x} is a knight, and so is {y}",
        )
    if kind == "knight_or":
        x, y = statement["x"], statement["y"]
        return (
            f"{x} is a knight or {y} is a knight",
            f"at least one of {x} and {y} is a knight",
            f"{x} is a knight, or {y} is, or both",
        )
    if kind == "some_knave":
        return (
            "at least one of us is a knave",
            f"not all {size} of us are knights",
            f"among the {size} of us there is at least one knave",
        )
    if kind == "all_knaves":
        return (
            f"all {size} of us are knaves",
            "every one of us is a knave",
            f"not one of the {size} of us is a knight",
        )
    raise ValueError(f"unknown statement type {kind!r}")


def _english(statement: dict, people: list) -> str:
    return _words(statement, people)[statement["say"]]


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


# --- propagation, shared by the tracer -------------------------------------


def _state(statement: dict, people: list, known: dict) -> bool | None:
    """True or False if what the statement says is already settled, else None.

    Unit propagation, written out per form rather than by trying completions:
    the exhaustive version is correct too, but costs 2^unknown content checks
    at every step of every branch.
    """
    kind = statement["type"]
    if kind == "knave":
        said = known[statement["x"]]
        return None if said is None else not said
    if kind in ("both_knights", "knight_or"):
        pair = [known[statement["x"]], known[statement["y"]]]
        if kind == "both_knights":
            if False in pair:
                return False
            return True if pair == [True, True] else None
        if True in pair:
            return True
        return False if pair == [False, False] else None
    types = [known[who] for who in people]
    if kind == "some_knave":
        if False in types:
            return True
        return False if all(value is True for value in types) else None
    if kind == "all_knaves":
        if True in types:
            return False
        return True if all(value is False for value in types) else None
    raise ValueError(f"unknown statement type {kind!r}")


def _forced(statement: dict, people: list, known: dict, want: bool) -> list[tuple[str, bool]]:
    """Types forced by the statement's content having to be `want`."""
    kind = statement["type"]
    if kind == "knave":
        return [(statement["x"], not want)]
    if kind in ("both_knights", "knight_or"):
        x, y = statement["x"], statement["y"]
        # "both knights" being true, or "one or the other" being false, settles
        # the pair outright; the other way round one is settled by the other.
        fixes_both = want if kind == "both_knights" else not want
        if fixes_both:
            return [(x, want), (y, want)]
        # The other way round the pair is settled one at a time: "they are not
        # both knights" with one of them a knight makes the other a knave, and
        # "at least one is a knight" with one of them a knave makes the other a
        # knight. Either way the one still open takes `want`.
        for one, other in ((x, y), (y, x)):
            if known[one] is (not want) and known[other] is None:
                return [(other, want)]
        return []
    if kind == "some_knave":
        if not want:
            return [(who, True) for who in people]
        return _last_one(people, known, True, False)
    if kind == "all_knaves":
        if want:
            return [(who, False) for who in people]
        return _last_one(people, known, False, True)
    raise ValueError(f"unknown statement type {kind!r}")


def _last_one(people: list, known: dict, settled: bool, value: bool) -> list[tuple[str, bool]]:
    """When everyone but one is `settled`, that one takes `value`."""
    open_ones = [who for who in people if known[who] is None]
    if len(open_ones) != 1:
        return []
    if all(known[who] is settled for who in people if known[who] is not None):
        return [(open_ones[0], value)]
    return []


# --- writing the deduction down --------------------------------------------


def _role(value: bool) -> str:
    return "a knight" if value else "a knave"


def _truth(value: bool) -> str:
    return "true" if value else "false"


def _reference(facts: dict, number: int, cited: set) -> str:
    """"statement 3 ("Meera is a knave")" the first time, "statement 3" after."""
    if number in cited:
        return f"statement {number}"
    cited.add(number)
    said = _english(facts["statements"][number - 1], facts["people"])
    return f'statement {number} ("{_capitalised(said)}")'


def _from_content(who: str, reference: str, value: bool, style: str) -> str:
    if style == "elimination":
        return f"{reference} is {_truth(value)}, so {who} is {_role(value)}."
    return f"Since {reference} comes out {_truth(value)}, {who} must be {_role(value)}."


def _from_speaker(who: str, reference: str, kind: bool, parts: list, style: str) -> str:
    settled = and_list(parts)
    if style == "elimination":
        return f"{who} is {_role(kind)}, so {reference} is {_truth(kind)}: {settled}."
    return f"With {who} {_role(kind)}, {reference} is {_truth(kind)}, so {settled}."


def _clash(who: str, reference: str, kind: bool, value: bool, style: str) -> str:
    if style == "elimination":
        return (
            f"But {who} is {_role(kind)} while {reference} is {_truth(value)}, "
            "which cannot be."
        )
    return (
        f"That leaves {reference} {_truth(value)} with {who} {_role(kind)} "
        "— a contradiction."
    )


def _self_defeating(who: str, reference: str, value: bool, style: str) -> str:
    """Why a statement about everybody settles its own speaker on its own.

    "All of us are knaves" cannot be true, because its speaker would then be a
    knave saying something true; so it is false, and its speaker is a knave.
    "At least one of us is a knave" cannot be false, because everyone would
    then be a knight, the speaker included, saying something false.
    """
    if value:
        if style == "elimination":
            return (
                f"Were {reference} false, all of them would be knights, {who} among "
                f"them, so it is true and {who} is a knight."
            )
        return (
            f"{reference} false would make everyone a knight, {who} included, which "
            f"it cannot; so {who} is a knight."
        )
    if style == "elimination":
        return (
            f"Were {reference} true, {who} would be a knave saying something true, "
            f"so it is false and {who} is a knave."
        )
    return (
        f"{reference} true would make {who} a knave telling the truth, which it "
        f"cannot; so {who} is a knave."
    )


def _suppose(who: str, value: bool, style: str) -> str:
    if style == "elimination":
        return f"Suppose {who} is {_role(value)}."
    return f"Try {who} as {_role(value)}."


def _settled(who: str, value: bool, style: str) -> str:
    if style == "elimination":
        return f"So {who} is {_role(value)}."
    return f"That case fails, so {who} is {_role(value)}."


def _propagate(facts: dict, known: dict, lines: list, style: str, cited: set) -> str | None:
    """Follow every forced consequence; return the clash sentence if one shows."""
    people = facts["people"]
    statements = facts["statements"]
    changed = True
    while changed:
        changed = False
        for number, statement in enumerate(statements, start=1):
            who = statement["by"]
            kind = known[who]
            if kind is None and statement["type"] in ("some_knave", "all_knaves"):
                settles = statement["type"] == "some_knave"
                known[who] = settles
                lines.append(
                    _self_defeating(
                        who, _reference(facts, number, cited), settles, style
                    )
                )
                changed = True
                continue
            value = _state(statement, people, known)
            if kind is not None and value is not None:
                if kind != value:
                    return _clash(who, _reference(facts, number, cited), kind, value, style)
                continue
            if kind is None and value is not None:
                known[who] = value
                lines.append(
                    _from_content(who, _reference(facts, number, cited), value, style)
                )
                changed = True
                continue
            if kind is None:
                continue
            parts = []
            for person, forced in _forced(statement, people, known, kind):
                if known[person] is None:
                    known[person] = forced
                    parts.append(f"{person} is {_role(forced)}")
                elif known[person] != forced:
                    return _clash(
                        who, _reference(facts, number, cited), kind, not kind, style
                    )
            if parts:
                lines.append(
                    _from_speaker(who, _reference(facts, number, cited), kind, parts, style)
                )
                changed = True
    return None


def _narrate(facts: dict, known: dict, style: str, cited: set, depth: int):
    """The deduction as sentences, plus whether this branch survives."""
    lines: list[str] = []
    while True:
        clash = _propagate(facts, known, lines, style, cited)
        if clash is not None:
            lines.append(clash)
            return lines, False, cited
        open_ones = [who for who in facts["people"] if known[who] is None]
        if not open_ones:
            return lines, True, cited
        if depth >= MAX_DEPTH:
            raise NeedsSplit("the write-up would need a deeper case split")
        who = open_ones[0]
        outcomes = []
        for value in (True, False):
            branch = dict(known)
            branch[who] = value
            outcomes.append((value, *_narrate(facts, branch, style, set(cited), depth + 1)))
        survivors = [value for value, _, ok, _ in outcomes if ok]
        if len(survivors) != 1:
            raise NeedsSplit(f"{len(survivors)} cases survive for {who}")
        for value, sub, ok, used in outcomes:
            if ok:
                continue
            lines.append(_suppose(who, value, style))
            lines.extend(sub)
            cited |= used
        known[who] = survivors[0]
        lines.append(_settled(who, survivors[0], style))


# --- the puzzle ------------------------------------------------------------


def _answer(facts: dict, truthful: dict) -> str:
    question = facts["question"]
    people = facts["people"]
    if question["type"] == "count":
        return str(sum(1 for who in people if truthful[who]))
    if question["type"] == "type_of":
        return "knight" if truthful[question["who"]] else "knave"
    knights = [who for who in people if truthful[who]]
    return ", ".join(knights) if knights else "nobody"


def _question_text(facts: dict) -> str:
    question = facts["question"]
    size = len(facts["people"])
    if question["type"] == "type_of":
        return f"Is {question['who']} a knight or a knave? Answer with knight or knave only."
    if question["type"] == "count":
        return f"How many of the {size} are knights? Answer with the number only."
    return (
        "Which of them are knights? Answer with their names separated by commas, in "
        "the order they are numbered above, or with nobody if none of them is a knight."
    )


def _closing(facts: dict, answer: str) -> str:
    question = facts["question"]
    if question["type"] == "type_of":
        return f"So {question['who']} is a {answer}."
    if question["type"] == "count":
        if answer == "0":
            return "So none of them is a knight."
        if answer == "1":
            return "So just 1 of them is a knight."
        return f"So {answer} of them are knights."
    if answer == "nobody":
        return "So not one of them is a knight."
    if "," not in answer:
        return f"So the only knight is {answer}."
    return f"So the knights are {answer}."


def _setting(facts: dict) -> str:
    people = facts["people"]
    size = len(people)
    return (
        f"{size} people ({', '.join(people)}) live on an island where everyone is "
        "either a knight, who always tells the truth, or a knave, who always lies. "
        f'Each of them makes one statement. In a statement "us" means all {size} of '
        'them, and "A is a knight or B is a knight" is true when at least one of the '
        "two is a knight, possibly both."
    )


def _candidates(form: str, who: str, people: list, roles: dict) -> list[dict]:
    """Statements of this form that `who` could make, given everyone's type."""
    others = [person for person in people if person != who]
    want = roles[who]
    found = []
    if form == "knave":
        found = [
            {"by": who, "type": form, "x": x} for x in others if (not roles[x]) == want
        ]
    elif form in ("both_knights", "knight_or"):
        for first in range(len(others)):
            for second in range(first + 1, len(others)):
                x, y = others[first], others[second]
                if form == "both_knights":
                    holds = roles[x] and roles[y]
                else:
                    holds = roles[x] or roles[y]
                if holds == want:
                    found += [
                        {"by": who, "type": form, "x": x, "y": y},
                        {"by": who, "type": form, "x": y, "y": x},
                    ]
    elif form == "some_knave":
        if (not all(roles[person] for person in people)) == want:
            found = [{"by": who, "type": form}]
    elif form == "all_knaves":
        if (not any(roles[person] for person in people)) == want:
            found = [{"by": who, "type": form}]
    else:
        raise ValueError(f"unknown statement type {form!r}")
    return found


def _statements(rng: random.Random, people: list, roles: dict, forms) -> list | None:
    """One statement each, true from a knight and false from a knave."""
    used: dict[str, int] = {}
    drawn = []
    for who in people:
        choices = [
            (form, _candidates(form, who, people, roles))
            for form in forms
            if _candidates(form, who, people, roles)
        ]
        if not choices:
            return None
        rng.shuffle(choices)
        # Fewest uses first, so one form does not fill the whole prompt.
        choices.sort(key=lambda choice: used.get(choice[0], 0))
        form, candidates = choices[0]
        used[form] = used.get(form, 0) + 1
        statement = dict(candidates[rng.randrange(len(candidates))])
        statement["say"] = rng.randrange(PHRASINGS)
        drawn.append(statement)
    return drawn


@register
class TruthTellers(Generator):
    name = "truth_tellers"
    levels = range(1, 7)
    styles = ("elimination", "cases")
    attempts = 60

    def solve(self, facts: dict) -> set[str]:
        return {_answer(facts, truthful) for truthful in _assignments(facts)}

    def _prompt(self, facts: dict) -> str:
        people = facts["people"]
        frame = FRAMES[facts["frame"]]
        lines = [_setting(facts)]
        for number, statement in enumerate(facts["statements"], start=1):
            said = _capitalised(_english(statement, people))
            lines.append(f'{number}. {frame.format(who=statement["by"])}, "{said}."')
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        people = facts["people"]
        known = {who: None for who in people}
        lines, ok, _ = _narrate(facts, known, style, set(), 0)
        if not ok:
            raise NeedsSplit("no reading of the statements survives")
        truthful = {who: bool(known[who]) for who in people}
        if style == "elimination":
            opening = (
                "A knight's statement is true and a knave's is false, so each person "
                "is a knight exactly when their own statement is true."
            )
        else:
            opening = (
                "Each person is a knight exactly when what they say is true, since "
                "knights never lie and knaves never tell the truth."
            )
        knights = [who for who in people if truthful[who]]
        knaves = [who for who in people if not truthful[who]]
        listing = (
            f"Knights: {and_list(knights) if knights else 'none'}. "
            f"Knaves: {and_list(knaves) if knaves else 'none'}."
        )
        answer = _answer(facts, truthful)
        written = [opening, *lines, listing, _closing(facts, answer)]
        return "\n".join([_capitalised(line) for line in written] + [f"ANSWER: {answer}"])

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = SIZES[level]
        forms = FORMS_BY_LEVEL[level]
        people = rng.sample(NAMES, size)
        question = _question(rng, people)
        facts = {
            "people": people,
            "statements": [],
            "question": question,
            "frame": rng.randrange(len(FRAMES)),
        }
        for _ in range(DRAWS):
            roles = {who: rng.random() < 0.5 for who in people}
            statements = _statements(rng, people, roles, forms)
            if statements is None:
                continue
            candidate = dict(facts, statements=statements)
            if len(_assignments(candidate)) == 1:
                return candidate
        return None


def _question(rng: random.Random, people: list) -> dict:
    kind = rng.choice(QUESTIONS)
    if kind == "type_of":
        return {"type": kind, "who": rng.choice(people)}
    return {"type": kind}
