"""Invented rules: a made-up word, defined in the prompt, then applied.

Nothing here can be recalled. Every puzzle coins its own words -- a *zorp*, a
*mib* -- and draws a fresh meaning for each of them, so the same word means
"two places nearer the front" in one puzzle and "one seat to the right" in the
next. What carries over from one puzzle to the next is only the habit of
reading a definition and using it, which is what an unseen puzzle type asks
for.

The rule is always positional: "X is the zorp of Y" fixes X's place number as
Y's, a stated number of places one way. No new arithmetic operator, no liars
and no logic gates -- those mechanisms belong to the held-out families, and
teaching them here would spoil the measurement they provide.

The definition is given in two ways at once, in words and in place numbers
("X's place number is 2 less than Y's"), so that nothing about it is left to
be guessed; the puzzle is published only when exactly one arrangement fits.
"""

import random

from puzzles.core import NAMES, Generator, interleaved, register
from puzzles.csp import (
    EXACT_GIVEAWAY_MAX,
    Clue,
    all_solutions,
    answered_by_one_clue,
    deduce,
)

PHRASINGS = 3
NAME_ONLY = "Answer with the name only."

# Nonsense words, on purpose: none of them is a word of English whose ordinary
# sense could stand in for the definition the prompt gives.
INVENTED = (
    "zorp", "mib", "glark", "thrim", "vonk", "quib", "narl", "plize",
    "drax", "snurl", "frup", "blon", "kesh", "tarv", "yomp", "zidd",
    "cral", "mept", "jolf", "prask",
)
# A meaning is a side and a distance: "lower" moves towards place 1.
SIDES = ("lower", "higher")
DISTANCES = (1, 2, 3)

SCENARIOS = (
    {
        "intro": "stand in a single-file queue",
        "unit": "place",
        "verb": "stands",
        "base": "stand",
        "scale": "numbered 1 to {size} from the front, so place 1 is at the very front",
        "lower": "nearer the front than",
        "higher": "further back than",
        "plain_lower": "somewhere ahead of",
        "plain_higher": "somewhere behind",
    },
    {
        "intro": "sit in a row",
        "unit": "seat",
        "verb": "sits",
        "base": "sit",
        "scale": "numbered 1 to {size} from the left, so seat 1 is the left-hand end",
        "lower": "to the left of",
        "higher": "to the right of",
        "plain_lower": "somewhere to the left of",
        "plain_higher": "somewhere to the right of",
    },
)


def _words(facts) -> dict:
    return SCENARIOS[facts["scenario"]]


def _unit(facts, count: int) -> str:
    unit = _words(facts)["unit"]
    return unit if count == 1 else f"{unit}s"


def _rule_of(facts, word: str) -> dict:
    return next(rule for rule in facts["rules"] if rule["word"] == word)


def _delta(rule) -> int:
    """What the rule does to a place number: lower means towards place 1."""
    return -rule["k"] if rule["side"] == "lower" else rule["k"]


def _more_or_less(rule) -> str:
    return "less" if rule["side"] == "lower" else "more"


def _signed(rule) -> str:
    return f"- {rule['k']}" if rule["side"] == "lower" else f"+ {rule['k']}"


def _definition(facts, rule) -> str:
    """The whole meaning of one invented word, in words and in place numbers."""
    w = _words(facts)
    word, k = rule["word"], rule["k"]
    return (
        f"{word}: X is the {word} of Y when X {w['verb']} exactly {k} "
        f"{_unit(facts, k)} {w[rule['side']]} Y; that is, X's {w['unit']} number "
        f"is {k} {_more_or_less(rule)} than Y's."
    )


# --- clue wordings ---------------------------------------------------------


def _rule_said(clue, facts):
    a, b, word = clue["a"], clue["b"], clue["word"]
    return (
        f"{a} is the {word} of {b}",
        f"the {word} of {b} is {a}",
        f"{b}'s {word} is {a}",
    )


def _place_said(clue, facts):
    a, k = clue["a"], clue["k"]
    w = _words(facts)
    return (
        f"{a} {w['verb']} in {w['unit']} {k}",
        f"{w['unit']} {k} is {a}'s",
        f"{a} has {w['unit']} number {k}",
    )


def _plain_said(clue, facts):
    a, b = clue["a"], clue["b"]
    w = _words(facts)
    return (
        f"{a} {w['verb']} {w['plain_lower']} {b}",
        f"{b} {w['verb']} {w['plain_higher']} {a}",
        f"{a}'s {w['unit']} number is lower than {b}'s",
    )


WORDINGS = {"rule": _rule_said, "place": _place_said, "plain": _plain_said}


def _english(clue, facts) -> str:
    return WORDINGS[clue["type"]](clue, facts)[clue["say"]]


def _vars(clue) -> tuple[str, ...]:
    if clue["type"] == "place":
        return (clue["a"],)
    return (clue["a"], clue["b"])


def _check(clue, facts):
    kind = clue["type"]
    if kind == "rule":
        delta = _delta(_rule_of(facts, clue["word"]))
        return lambda a, b: a == b + delta
    if kind == "place":
        return lambda a, k=clue["k"]: a == k
    return lambda a, b: a < b


def clue_objects(facts) -> list[Clue]:
    """The clues as the solver and the tracer see them, numbered as in the prompt."""
    return [
        Clue(
            text=f"clue {number} ({_english(clue, facts)})",
            vars=_vars(clue),
            check=_check(clue, facts),
            short=f"clue {number}",
        )
        for number, clue in enumerate(facts["clues"], start=1)
    ]


def _domains(facts) -> dict:
    places = list(range(1, len(facts["people"]) + 1))
    return {person: list(places) for person in facts["people"]}


def _distinct(facts) -> list:
    return [tuple(facts["people"])]


def _answer(facts, places: dict) -> str:
    question = facts["question"]
    kind = question["type"]
    if kind == "place_of":
        return str(places[question["who"]])
    if kind == "who_at":
        wanted = question["k"]
    else:
        wanted = places[question["who"]] + _delta(_rule_of(facts, question["word"]))
    return next((who for who, place in places.items() if place == wanted), "nobody")


def _question_text(facts) -> str:
    question = facts["question"]
    w = _words(facts)
    kind = question["type"]
    if kind == "who_at":
        return f"Who {w['verb']} in {w['unit']} {question['k']}? {NAME_ONLY}"
    if kind == "place_of":
        return (
            f"Which {w['unit']} does {question['who']} {w['base']} in? "
            f"Answer with the {w['unit']} number only."
        )
    return f"Who is the {question['word']} of {question['who']}? {NAME_ONLY}"


def _closing(facts, answer: str, places: dict) -> str:
    question = facts["question"]
    w = _words(facts)
    kind = question["type"]
    if kind == "who_at":
        return f"{w['unit'].capitalize()} {question['k']} is {answer}'s."
    if kind == "place_of":
        return f"{question['who']} {w['verb']} in {w['unit']} {answer}."
    who, word = question["who"], question["word"]
    rule = _rule_of(facts, word)
    here = places[who]
    return (
        f"{who} has {w['unit']} {here}, so the {word} of {who} has {w['unit']} "
        f"{here} {_signed(rule)} = {here + _delta(rule)}, which is {answer}'s."
    )


def _setting(facts) -> str:
    people = facts["people"]
    size = len(people)
    w = _words(facts)
    return (
        f"{size} friends ({', '.join(people)}) {w['intro']} of {size} "
        f"{w['unit']}s, {w['scale'].format(size=size)}."
    )


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _in_numbers(facts) -> str:
    """Each invented-word clue rewritten as arithmetic on place numbers."""
    parts = []
    for number, clue in enumerate(facts["clues"], start=1):
        if clue["type"] != "rule":
            continue
        rule = _rule_of(facts, clue["word"])
        parts.append(f"clue {number} says {clue['a']} = {clue['b']} {_signed(rule)}")
    return f"In {_words(facts)['unit']} numbers, {'; '.join(parts)}."


def _opening(facts) -> str:
    w = _words(facts)
    parts = [
        f"a {rule['word']}'s {w['unit']} number is {rule['k']} "
        f"{_more_or_less(rule)} than the other person's"
        for rule in facts["rules"]
    ]
    word = "word" if len(parts) == 1 else "words"
    return f"Put the made-up {word} into numbers first: {'; '.join(parts)}."


def _gives_away(facts) -> bool:
    """Does one clue on its own answer the question? Then it is not a puzzle."""
    question, clues = facts["question"], facts["clues"]
    kind = question["type"]
    if kind == "who_at":
        return any(c["type"] == "place" and c["k"] == question["k"] for c in clues)
    if kind == "place_of":
        return any(c["type"] == "place" and c["a"] == question["who"] for c in clues)
    return any(
        c["type"] == "rule" and c["word"] == question["word"] and c["b"] == question["who"]
        for c in clues
    )


@register
class InventedRules(Generator):
    name = "invented_rules"
    levels = range(1, 7)
    styles = ("elimination", "cases")

    def solve(self, facts: dict) -> set[str]:
        found = all_solutions(_domains(facts), clue_objects(facts), _distinct(facts))
        return {_answer(facts, places) for places in found}

    def _prompt(self, facts: dict) -> str:
        lines = [_setting(facts)]
        if len(facts["rules"]) == 1:
            lines.append(
                "The word below is made up. It means nothing outside this puzzle, "
                "so use only the meaning given here."
            )
        else:
            lines.append(
                "The words below are made up. They mean nothing outside this puzzle, "
                "so use only the meanings given here."
            )
        lines += [_definition(facts, rule) for rule in facts["rules"]]
        lines += [
            f"{number}. {_capitalised(_english(clue, facts))}."
            for number, clue in enumerate(facts["clues"], start=1)
        ]
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        w = _words(facts)
        size = len(facts["people"])
        sentences, places = deduce(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            style,
            label=lambda place: f"{w['unit']} {place}",
        )
        answer = _answer(facts, places)
        order = sorted(facts["people"], key=lambda who: places[who])
        lines = [
            _opening(facts),
            _in_numbers(facts),
            *sentences,
            f"{w['unit'].capitalize()}s 1 to {size}: {', '.join(order)}.",
            _closing(facts, answer, places),
            f"ANSWER: {answer}",
        ]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        scenario = rng.randrange(len(SCENARIOS))
        people = rng.sample(NAMES, size)
        places = list(range(1, size + 1))
        rng.shuffle(places)
        order = dict(zip(people, places))
        meanings = [
            (side, k) for side in SIDES for k in DISTANCES if k <= size - 1
        ]
        how_many = 2 if level <= 3 else rng.choice((2, 3))
        if len(meanings) < how_many:
            return None
        rules = [
            {"word": word, "side": side, "k": k}
            for word, (side, k) in zip(
                rng.sample(INVENTED, how_many), rng.sample(meanings, how_many)
            )
        ]
        facts = {
            "scenario": scenario,
            "people": people,
            "rules": rules,
            "clues": [],
            "question": self._draw_question(rng, people, order, size, rules),
        }
        clues = self._clue_set(rng, facts, order)
        if clues is None:
            return None
        facts["clues"] = clues
        # A word nothing refers to would be defined in the prompt for nothing.
        used = {clue["word"] for clue in clues if clue["type"] == "rule"}
        used.add(facts["question"].get("word"))
        facts["rules"] = [rule for rule in rules if rule["word"] in used]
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
            lambda places: _answer(facts, places),
        )

    def _draw_question(self, rng, people, order, size, rules) -> dict:
        kind = rng.choice(("who_at", "place_of", "who_word", "who_word"))
        if kind == "who_at":
            return {"type": kind, "k": rng.randint(1, size)}
        if kind == "place_of":
            return {"type": kind, "who": rng.choice(people)}
        rule = rng.choice(rules)
        delta = _delta(rule)
        # Everyone fills a place, so any place in range is somebody's.
        asked = [who for who in people if 1 <= order[who] + delta <= size]
        if not asked:
            return {"type": "place_of", "who": rng.choice(people)}
        return {"type": kind, "word": rule["word"], "who": rng.choice(asked)}

    def _clue_set(self, rng, facts, order) -> list | None:
        """True clues, added until the arrangement is forced, then thinned out."""
        people = facts["people"]
        pairs = [(a, b) for a in people for b in people if a != b]
        anchors = [
            {"type": "place", "a": who, "k": order[who], "say": rng.randrange(PHRASINGS)}
            for who in people
        ]
        groups = []
        for rule in facts["rules"]:
            delta = _delta(rule)
            groups.append(
                [
                    {"type": "rule", "word": rule["word"], "a": a, "b": b,
                     "say": rng.randrange(PHRASINGS)}
                    for a, b in pairs
                    if order[a] == order[b] + delta
                ]
            )
        plains = [
            {"type": "plain", "a": a, "b": b, "say": rng.randrange(PHRASINGS)}
            for a, b in pairs
            if order[a] < order[b]
        ]
        if not any(groups):
            return None
        rng.shuffle(anchors)
        rest = interleaved(rng, [*groups, plains])
        chosen = anchors[: rng.randint(1, 2)]
        # One invented-word clue up front: a puzzle settled by plain clues alone
        # would never make the reader use the definition.
        chosen += [group[0] for group in groups if group]
        for clue in rest + anchors[2:]:
            if self._forced(facts, chosen):
                break
            if clue not in chosen:
                chosen.append(clue)
        if not self._forced(facts, chosen):
            return None
        for clue in rng.sample(chosen, len(chosen)):
            thinner = [kept for kept in chosen if kept is not clue]
            if not any(kept["type"] == "rule" for kept in thinner):
                continue
            if self._forced(facts, thinner):
                chosen = thinner
        return chosen

    def _forced(self, facts, clues) -> bool:
        trial = dict(facts, clues=clues)
        found = all_solutions(
            _domains(trial), clue_objects(trial), _distinct(trial), limit=2
        )
        return len(found) == 1
