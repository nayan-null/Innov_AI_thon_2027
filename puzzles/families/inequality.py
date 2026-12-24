"""Inequality chains: a few comparisons, then the one conclusion that must hold.

A chain such as P > Q = R >= S settles some pairs and leaves others open, and
that gap is the puzzle: "P > S" follows from that chain, while "Q > S" does not,
because Q = R >= S allows Q and S to be equal.

The independent solver never reasons. It gives every quantity a small integer,
keeps the assignments that satisfy every statement, and calls a conclusion true
only when it holds in all of them. Values 1 to n are enough: n quantities
ordered by >, >= and = alone never need more than n levels, and a conclusion
compares two of them, so only the ordering matters.

Exactly one lettered option may follow. `generate` throws away any draw where
two of them do, or none, which is also what keeps the options honest: the wrong
ones are wrong because some assignment fitting every statement breaks them, and
the trace shows that assignment.
"""

import random

from puzzles.core import Generator, and_list, register

PHRASINGS = 3
QUANTITIES = ("P", "Q", "R", "S", "T", "U", "V", "W")
OPTION_LETTERS = ("A", "B", "C", "D", "E")
OPS = (">", ">", ">", ">=", "=")
FLIP = 0.35

# Level n uses this many quantities, this many options, and asks for a
# conclusion whose shortest derivation chains at least this many statements.
LEVEL_ITEMS = {1: 3, 2: 3, 3: 4, 4: 5, 5: 5, 6: 6}
LEVEL_OPTIONS = {1: 4, 2: 4, 3: 4, 4: 4, 5: 5, 6: 5}
MIN_LINKS = {1: 2, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4}


# --- English ---------------------------------------------------------------


def _greater(a, b):
    return (
        f"{a} is greater than {b}",
        f"{a} is more than {b}",
        f"{b} is less than {a}",
    )


def _at_least(a, b):
    return (
        f"{a} is greater than or equal to {b}",
        f"{a} is not less than {b}",
        f"{b} is not greater than {a}",
    )


def _same(a, b):
    return (
        f"{a} is equal to {b}",
        f"{a} is the same as {b}",
        f"{b} equals {a}",
    )


WORDINGS = {">": _greater, ">=": _at_least, "=": _same}


def _english(relation) -> str:
    return WORDINGS[relation["op"]](relation["a"], relation["b"])[relation["say"]]


def _negation(relation) -> str:
    """What fails when the relation does not hold.

    Worded round the same way as the relation itself: the third phrasing of each
    sign names the smaller quantity first, so its denial has to as well, or the
    reader has to flip the comparison in their head to see that it answers the
    option.
    """
    a, b = relation["a"], relation["b"]
    if relation["say"] == 2:
        if relation["op"] == ">":
            return f"{b} is not less than {a}"
        if relation["op"] == ">=":
            return f"{b} is greater than {a}"
        return f"{b} does not equal {a}"
    if relation["op"] == ">":
        return f"{a} is not greater than {b}"
    if relation["op"] == ">=":
        return f"{a} is less than {b}"
    return f"{a} is not equal to {b}"


def _symbols(a, op, b) -> str:
    return f"{a} {op} {b}"


def _written(relation) -> str:
    return _symbols(relation["a"], relation["op"], relation["b"])


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _assignment(order, items) -> str:
    return ", ".join(f"{item} = {order[item]}" for item in items)


# --- solving ---------------------------------------------------------------


def _holds(op, left, right) -> bool:
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    return left == right


def _orderings(facts) -> list[dict]:
    """Every assignment of the values 1 to n that satisfies all the statements."""
    items = facts["items"]
    size = len(items)
    at = {item: position for position, item in enumerate(items)}
    due: list[list[dict]] = [[] for _ in items]
    for statement in facts["statements"]:
        due[max(at[statement["a"]], at[statement["b"]])].append(statement)
    found: list[dict] = []
    values: dict[str, int] = {}

    def walk(position: int) -> None:
        if position == size:
            found.append(dict(values))
            return
        item = items[position]
        for value in range(1, size + 1):
            values[item] = value
            if all(
                _holds(statement["op"], values[statement["a"]], values[statement["b"]])
                for statement in due[position]
            ):
                walk(position + 1)
        del values[item]

    walk(0)
    return found


def _follows(conclusion, orderings: list[dict]) -> bool:
    """True when no assignment fitting the statements breaks the conclusion."""
    return not any(
        not _holds(conclusion["op"], order[conclusion["a"]], order[conclusion["b"]])
        for order in orderings
    )


def _counterexample(conclusion, orderings: list[dict]) -> dict | None:
    for order in orderings:
        if not _holds(conclusion["op"], order[conclusion["a"]], order[conclusion["b"]]):
            return order
    return None


def _conclusions(facts) -> list[dict]:
    """Candidate conclusions: both directions and all three signs, pair by pair.

    Only pairs no statement compares directly, so that no option is a statement
    read back. The five per pair are logically distinct, so a draw never offers
    the same claim twice under two letters.
    """
    items = facts["items"]
    stated = {frozenset((s["a"], s["b"])) for s in facts["statements"]}
    out = []
    for position, a in enumerate(items):
        for b in items[position + 1 :]:
            if frozenset((a, b)) in stated:
                continue
            out += [
                {"a": a, "op": ">", "b": b},
                {"a": b, "op": ">", "b": a},
                {"a": a, "op": ">=", "b": b},
                {"a": b, "op": ">=", "b": a},
                {"a": a, "op": "=", "b": b},
            ]
    return out


# --- derivation ------------------------------------------------------------
#
# The solver decides what is true; this finds the chain of statements that shows
# it, which is what the trace is made of.


def _edges(statements) -> list[tuple]:
    """Each statement as a step a -> b meaning "a is at least b", with its number."""
    out = []
    for number, statement in enumerate(statements, start=1):
        out.append((statement["a"], statement["b"], statement["op"], number))
        if statement["op"] == "=":
            out.append((statement["b"], statement["a"], "=", number))
    return out


def _compose(ops: list[str]) -> str:
    """The relation a chain of steps gives: one strict step makes the whole strict."""
    if ">" in ops:
        return ">"
    if ">=" in ops:
        return ">="
    return "="


_IMPLIED = {">": (">", ">="), "=": ("=", ">="), ">=": (">=",)}


def _implies(derived: str, wanted: str) -> bool:
    return wanted in _IMPLIED[derived]


def _paths(edges, start, goal) -> list[list[tuple]]:
    """Every simple path of steps from `start` to `goal`, shortest first."""
    found = []
    queue = [[edge] for edge in edges if edge[0] == start]
    while queue:
        path = queue.pop(0)
        if path[-1][1] == goal:
            found.append(path)
            continue
        visited = {start} | {edge[1] for edge in path}
        queue += [
            path + [edge]
            for edge in edges
            if edge[0] == path[-1][1] and edge[1] not in visited
        ]
    return found


def _derivation(facts, conclusion) -> list[tuple] | None:
    """The shortest chain of statements that proves the conclusion, if any."""
    edges = _edges(facts["statements"])
    for path in _paths(edges, conclusion["a"], conclusion["b"]):
        if _implies(_compose([edge[2] for edge in path]), conclusion["op"]):
            return path
    return None


def _derived_lines(facts, path) -> list[str]:
    """The chain written out, one sentence per statement folded in."""
    start = path[0][0]
    ops = [path[0][2]]
    if len(path) == 1:
        return [f"Statement {path[0][3]} says {_symbols(start, ops[0], path[0][1])}."]
    lines = []
    for edge in path[1:]:
        ops.append(edge[2])
        reached = _symbols(start, _compose(ops), edge[1])
        if not lines:
            lines.append(
                f"Statement {path[0][3]} and statement {edge[3]} together give {reached}."
            )
        else:
            lines.append(f"With statement {edge[3]}, that becomes {reached}.")
    return lines


def _derived_relation(path) -> str:
    return _compose([edge[2] for edge in path])


def _weaker(option, derived) -> str:
    """The step from what the chain gives to what the option claims.

    A chain that gives P > S also settles "P >= S", and an option may be worded
    the weaker way; without this sentence the trace would look as though it had
    answered a different question.
    """
    if derived == option["op"]:
        return ""
    return (
        f"{_symbols(option['a'], derived, option['b'])} makes "
        f"{_written(option)} true as well."
    )


# --- the family ------------------------------------------------------------


def _statement_list(facts) -> str:
    return ", ".join(_written(statement) for statement in facts["statements"])


def _opening(facts) -> str:
    return (
        'Write the statements in symbols, with > for "greater than", >= for '
        '"greater than or equal to" and = for "equal to": '
        f"{_statement_list(facts)}."
    )


def _lettered(facts) -> list[tuple[str, dict]]:
    return list(zip(OPTION_LETTERS, facts["options"]))


def _question_text(facts) -> str:
    return (
        "Exactly one of the conclusions below must be true for every set of "
        "values that fits the statements. Which one?"
    )


@register
class Inequality(Generator):
    name = "inequality"
    levels = range(1, 7)
    styles = ("chain", "options")

    def solve(self, facts: dict) -> set[str]:
        orderings = _orderings(facts)
        return {
            letter
            for letter, option in _lettered(facts)
            if _follows(option, orderings)
        }

    def _prompt(self, facts: dict) -> str:
        items = facts["items"]
        lines = [
            f"{and_list(items)} are {len(items)} quantities, and every statement "
            "below is true."
        ]
        lines += [
            f"{number}. {_capitalised(_english(statement))}."
            for number, statement in enumerate(facts["statements"], start=1)
        ]
        lines.append(_question_text(facts))
        lines += [
            f"{letter}. {_capitalised(_english(option))}."
            for letter, option in _lettered(facts)
        ]
        lines.append("Answer with the letter of that conclusion only.")
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        orderings = _orderings(facts)
        right = [
            (letter, option)
            for letter, option in _lettered(facts)
            if _follows(option, orderings)
        ]
        (letter, option), = right
        path = _derivation(facts, option)
        lines = [_opening(facts)]
        if style == "chain":
            lines += _derived_lines(facts, path)
            if bridge := _weaker(option, _derived_relation(path)):
                lines.append(
                    f"{bridge} That is conclusion {letter} ({_english(option)}), so it "
                    "must be true."
                )
            else:
                lines.append(
                    f"That is conclusion {letter} ({_english(option)}), so it must be true."
                )
        else:
            for each, candidate in _lettered(facts):
                if each == letter:
                    shown = _derived_lines(facts, path)
                    if bridge := _weaker(candidate, _derived_relation(path)):
                        shown.append(bridge)
                    lines.append(
                        f"{each} ({_english(candidate)}): {' '.join(shown)} "
                        f"So {each} must be true."
                    )
                    continue
                order = _counterexample(candidate, orderings)
                lines.append(
                    f"{each} ({_english(candidate)}): "
                    f"{_assignment(order, facts['items'])} fits every statement, and "
                    f"there {_negation(candidate)}, so {each} need not be true."
                )
            lines.append(f"Only {letter} must be true.")
        lines.append(f"ANSWER: {letter}")
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        items = rng.sample(QUANTITIES, LEVEL_ITEMS[level])
        facts = {
            "items": items,
            "statements": _chain(rng, items, flips=level >= 3),
            "options": [],
        }
        orderings = _orderings(facts)
        if not orderings:
            return None  # the statements contradict each other
        verdict = [
            (conclusion, _follows(conclusion, orderings))
            for conclusion in _conclusions(facts)
        ]
        wrong = [conclusion for conclusion, holds in verdict if not holds]
        provable = []
        for conclusion, holds in verdict:
            if not holds:
                continue
            path = _derivation(facts, conclusion)
            if path is not None and len(path) >= MIN_LINKS[level]:
                provable.append(conclusion)
        wanted = LEVEL_OPTIONS[level]
        if not provable or len(wrong) < wanted - 1:
            return None
        options = [rng.choice(provable), *rng.sample(wrong, wanted - 1)]
        rng.shuffle(options)
        facts["options"] = [
            dict(option, say=rng.randrange(PHRASINGS)) for option in options
        ]
        return facts


def _chain(rng: random.Random, items: list[str], flips: bool) -> list[dict]:
    """One comparison per neighbouring pair, some of them turned round.

    Turning a link round is what leaves pairs open: P > Q < R says nothing about
    P against R, which is the whole trick of the harder levels.
    """
    statements = []
    for left, right in zip(items, items[1:]):
        op = rng.choice(OPS)
        if flips and rng.random() < FLIP:
            left, right = right, left
        statements.append(
            {"a": left, "op": op, "b": right, "say": rng.randrange(PHRASINGS)}
        )
    return statements
