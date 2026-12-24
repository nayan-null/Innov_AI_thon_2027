"""A machine that rearranges a row of words or numbers, one step at a time.

The rule is written out in full in the prompt: this family is about carrying a
stated procedure through several steps without losing the row, not about
guessing what the machine is doing. So the question is always about a later
state -- which item stands in a given position after step k, or where a given
item has got to -- and the independent solver is a simulation of the stated
rule from `facts` alone.

Each rule is a function of the row and the step number, so "step k" means
something for every k: the selecting rules settle one more position each step,
`reverse_prefix` turns round one more item each step, and the rules that do not
look at the step number keep moving items until the question is asked.
"""

import random

from puzzles.core import Generator, register

PHRASINGS = 3
VOWELS = "aeiou"
WORDS = (
    "anchor", "apple", "basket", "bridge", "candle", "circle", "donkey", "dragon",
    "eagle", "engine", "flower", "forest", "garden", "harbour", "island", "jacket",
    "kettle", "ladder", "lantern", "marble", "mirror", "needle", "orange", "otter",
    "pocket", "quartz", "ribbon", "river", "silver", "temple", "umbrella", "velvet",
    "window", "yoghurt",
)

SIZES = {1: 4, 2: 5, 3: 5, 4: 6, 5: 7, 6: 8}
STEPS = {1: (1, 2), 2: (1, 2), 3: (2, 3), 4: (2, 3), 5: (3, 4), 6: (3, 5)}
LEVEL_KINDS = {
    1: ("rotate", "swap_inward"),
    2: ("rotate", "condition_end", "swap_inward"),
    3: ("select", "condition_end", "swap_inward"),
    4: ("select", "condition_end", "reverse_prefix"),
    5: ("select", "condition_end", "reverse_prefix", "rotate"),
    6: ("select", "condition_end", "reverse_prefix", "swap_inward"),
}


# --- what the machine looks for --------------------------------------------


def _multiple_of_three(item) -> bool:
    return item % 3 == 0


TESTS = {
    "even": {"check": lambda item: item % 2 == 0, "noun": "even number"},
    "third": {"check": _multiple_of_three, "noun": "multiple of 3"},
    "big": {"check": lambda item: item > 50, "noun": "number greater than 50"},
    "vowel_start": {
        "check": lambda item: item[0] in VOWELS,
        "noun": "word beginning with a vowel",
    },
    "long": {"check": lambda item: len(item) > 5, "noun": "word of more than five letters"},
    "vowel_end": {
        "check": lambda item: item[-1] in VOWELS,
        "noun": "word ending in a vowel",
    },
}
NUMBER_TESTS = ("even", "third", "big")
WORD_TESTS = ("vowel_start", "long", "vowel_end")


def _noun(facts) -> str:
    return "number" if facts["material"] == "numbers" else "word"


def _extreme(facts) -> str:
    """What "largest" and "smallest" mean for the row's contents."""
    which = facts["rule"]["which"]
    if facts["material"] == "numbers":
        return f"{which} number"
    place = "last" if which == "largest" else "first"
    return f"word that comes {place} in alphabetical order"


# --- the rules, as the prompt states them and the machine applies them ------


def _rotate_rule(facts):
    return (
        "at every step each item moves one place to the left, and the item that "
        "was at the left end goes to the right end",
        "at every step the machine takes the item at the left end and puts it at "
        "the right end, and all the others move up one place",
        "at every step the leading item is sent to the back of the row, the rest "
        "keeping their order",
    )


def _select_rule(facts):
    extreme = _extreme(facts)
    return (
        f"at step k the machine looks at the items from position k to the right "
        f"end, finds the {extreme} among them, and moves it to position k; the "
        f"items it passes over each move one place to the right",
        f"at step k the {extreme} in positions k and after is pulled out and put "
        f"into position k, and the items between its old and new places each shift "
        f"one place to the right",
        f"step k settles position k: among the items that are not yet in the "
        f"positions before k, the machine finds the {extreme} and moves it to "
        f"position k, pushing the items it passes one place to the right",
    )


def _condition_end_rule(facts):
    noun = TESTS[facts["rule"]["test"]]["noun"]
    tail = f"if the row holds no {noun}, it does not change"
    return (
        f"at every step the machine takes the leftmost {noun} and moves it to the "
        f"right end, the other items closing up and keeping their order; {tail}",
        f"at every step the leftmost {noun} is sent to the right end of the row "
        f"and everything else keeps its order; {tail}",
        f"at every step the machine scans from the left, picks up the first {noun} "
        f"it meets, and puts it down at the right end; {tail}",
    )


def _reverse_prefix_rule(facts):
    return (
        "at step k the machine turns round the first k + 1 items and leaves the "
        "rest alone, so step 1 reverses the first two items, step 2 the first "
        "three, and so on",
        "step 1 reverses the order of the first two items, step 2 the order of the "
        "first three, step 3 the first four, and so on, each step turning round "
        "one more item than the last and leaving the rest of the row alone",
        "at step k the first k + 1 items are written out backwards in place and "
        "the items after them stay where they are, so each step turns round one "
        "more item than the step before",
    )


def _swap_inward_rule(facts):
    return (
        "at step k the machine swaps the k-th item from the left end with the k-th "
        "item from the right end",
        "at step k the item k places from the left and the item k places from the "
        "right change places, and nothing else moves",
        "step 1 swaps the two items at the ends of the row, step 2 swaps the "
        "second item from each end, step 3 the third from each end, and so on",
    )


RULES = {
    "rotate": _rotate_rule,
    "select": _select_rule,
    "condition_end": _condition_end_rule,
    "reverse_prefix": _reverse_prefix_rule,
    "swap_inward": _swap_inward_rule,
}


def _rule_text(facts) -> str:
    return RULES[facts["rule"]["kind"]](facts)[facts["rule"]["say"]]


def _step(row: list, facts: dict, step: int) -> tuple[list, str]:
    """The row after one step of the machine, and what it did, in words."""
    rule = facts["rule"]
    kind = rule["kind"]
    size = len(row)
    if kind == "rotate":
        return row[1:] + row[:1], f"{row[0]} leaves the left end for the right end"
    if kind == "select":
        front = step - 1
        rest = row[front:]
        pick = max(rest) if rule["which"] == "largest" else min(rest)
        at = row.index(pick)
        said = f"the {_extreme(facts)} from position {step} on is {pick}"
        if at == front:
            return list(row), f"{said}, and it is already in position {step}"
        moved = row[:front] + [pick] + row[front:at] + row[at + 1 :]
        return moved, f"{said}, and it moves to position {step}"
    if kind == "condition_end":
        noun = TESTS[rule["test"]]["noun"]
        check = TESTS[rule["test"]]["check"]
        hits = [index for index, item in enumerate(row) if check(item)]
        if not hits:
            return list(row), f"the row holds no {noun}, so nothing moves"
        at = hits[0]
        moved = row[:at] + row[at + 1 :] + [row[at]]
        return moved, f"the leftmost {noun} is {row[at]}, which goes to the right end"
    if kind == "reverse_prefix":
        cut = step + 1
        return row[:cut][::-1] + row[cut:], f"the first {cut} items are turned round"
    left, right = step - 1, size - step
    moved = list(row)
    moved[left], moved[right] = moved[right], moved[left]
    return (
        moved,
        f"{row[left]} in position {step} and {row[right]} in position {right + 1} "
        "change places",
    )


def _rows(facts) -> list[list]:
    """The row at the start and after every step, so `_rows(facts)[k]` is step k."""
    rows = [list(facts["start"])]
    for step in range(1, facts["steps"] + 1):
        rows.append(_step(rows[-1], facts, step)[0])
    return rows


def _max_steps(kind: str, size: int) -> int:
    """Past this the step number means nothing, or the rule has run out of work."""
    if kind == "swap_inward":
        return size // 2
    if kind in ("select", "reverse_prefix"):
        return size - 1
    return size


# --- the question ----------------------------------------------------------


def _question_text(facts) -> str:
    question = facts["question"]
    step = facts["steps"]
    if question["type"] == "item_at":
        where = question["at"]
        asked = (
            f"Which {_noun(facts)} is in position {where} after step {step}?",
            f"After step {step}, what stands in position {where}?",
            f"Which {_noun(facts)} occupies position {where} once step {step} is done?",
        )[question["say"]]
        close = (
            "Answer with the one number only."
            if facts["material"] == "numbers"
            else "Answer with the one word only."
        )
        return f"{asked} {close}"
    item = question["item"]
    asked = (
        f"At which position is {item} after step {step}?",
        f"After step {step}, what position does {item} hold?",
        f"Which position does {item} stand in once step {step} is done?",
    )[question["say"]]
    return f"{asked} Answer with the position number only."


def _answer(facts) -> str:
    row = _rows(facts)[-1]
    question = facts["question"]
    if question["type"] == "item_at":
        return str(row[question["at"] - 1])
    return str(row.index(question["item"]) + 1)


def _closing(facts, answer: str, style: str) -> str:
    question = facts["question"]
    step = facts["steps"]
    if question["type"] == "item_at":
        if style == "walk":
            return f"Position {question['at']} after step {step} holds {answer}."
        return f"Counting from the left, position {question['at']} holds {answer}."
    if style == "walk":
        return f"{question['item']} stands in position {answer} after step {step}."
    return f"Counting from the left, {question['item']} is in position {answer}."


def _joined(row) -> str:
    return ", ".join(str(item) for item in row)


@register
class IoMachine(Generator):
    name = "io_machine"
    levels = range(1, 7)
    styles = ("walk", "table")

    def solve(self, facts: dict) -> set[str]:
        return {_answer(facts)}

    def _prompt(self, facts: dict) -> str:
        row = facts["start"]
        material = "numbers" if facts["material"] == "numbers" else "words"
        return "\n".join(
            [
                f"A machine rearranges a row of {len(row)} {material}, one step at a "
                f"time, always by the same rule: {_rule_text(facts)}. Positions are "
                "counted from the left, so the item at the left end is in position 1.",
                f"The row starts as: {_joined(row)}.",
                _question_text(facts),
            ]
        )

    def _trace(self, facts: dict, style: str) -> str:
        row = list(facts["start"])
        answer = _answer(facts)
        if style == "walk":
            lines = [f"The row starts as {_joined(row)}."]
            for step in range(1, facts["steps"] + 1):
                row, did = _step(row, facts, step)
                lines.append(f"Step {step}: {did}, leaving {_joined(row)}.")
        else:
            times = {1: "once", 2: "twice"}.get(
                facts["steps"], f"{facts['steps']} times"
            )
            lines = [
                f"Follow the rule {times}, writing the whole row out after each step.",
                f"Start: {_joined(row)}",
            ]
            for step in range(1, facts["steps"] + 1):
                row, _ = _step(row, facts, step)
                lines.append(f"After step {step}: {_joined(row)}")
        lines.append(_closing(facts, answer, style))
        lines.append(f"ANSWER: {answer}")
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = SIZES[level]
        material = rng.choice(("words", "numbers"))
        kind = rng.choice(LEVEL_KINDS[level])
        low, high = STEPS[level]
        steps = rng.randint(low, min(high, _max_steps(kind, size)))
        if steps < 1:
            return None
        facts = {
            "material": material,
            # `sample` already returns them in a random order.
            "start": (
                rng.sample(range(10, 100), size)
                if material == "numbers"
                else rng.sample(WORDS, size)
            ),
            "rule": {
                "kind": kind,
                "which": rng.choice(("largest", "smallest")),
                "test": rng.choice(NUMBER_TESTS if material == "numbers" else WORD_TESTS),
                "say": rng.randrange(PHRASINGS),
            },
            "steps": steps,
            "question": {},
        }
        if kind == "condition_end":
            check = TESTS[facts["rule"]["test"]]["check"]
            if not any(check(item) for item in facts["start"]):
                return None  # the machine would stand still
        rows = _rows(facts)
        if rows[-1] == rows[0]:
            return None  # every step undid the last; there is nothing to follow
        facts["question"] = self._draw_question(rng, facts, rows)
        if facts["question"] is None:
            return None
        return facts

    def _draw_question(self, rng: random.Random, facts: dict, rows: list[list]) -> dict | None:
        """Ask only about something the machine moved.

        A position whose item never left it, or an item that never left its
        position, is answered by reading the prompt, which is not this family.
        """
        start, end = rows[0], rows[-1]
        if rng.random() < 0.5:
            places = [at + 1 for at in range(len(end)) if end[at] != start[at]]
            if not places:
                return None
            return {
                "type": "item_at",
                "at": rng.choice(places),
                "say": rng.randrange(PHRASINGS),
            }
        moved = [item for item in start if start.index(item) != end.index(item)]
        if not moved:
            return None
        return {
            "type": "position_of",
            "item": rng.choice(moved),
            "say": rng.randrange(PHRASINGS),
        }
