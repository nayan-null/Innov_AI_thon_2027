"""Coding: letter substitution, as in "if PAPER is coded QBQFS, how is ... coded?".

A code is only a puzzle if the examples pin it down. This module builds every
code out of two parts -- a transform that rearranges or flips the letters, and
a shift model that says how far each letter then moves -- and keeps an explicit
list of both, so `RULE_FORMS` is every pairing a solver might try. `solve`
fits all of them to the examples and reads off the target's code under each; a
draw survives only when every fitting rule gives the same code word. That is
also why the example words have different lengths from level 2 up: a single
example always leaves at least two of these rules standing (a fixed shift of
*k* and a shift of "the word's length plus *c*" agree on a word of that
length and nowhere else), so no one example gives the answer away.

Letters are plain uppercase A-Z and the alphabet wraps, which the prompt says.
"""

import random

from puzzles.core import Generator, and_list, register

TRANSFORMS = ("plain", "reverse", "pair_swap", "mirror")
MODELS = (
    "fixed",
    "by_length",
    "alternating",
    "alternating_from_end",
    "forward_step",
    "backward_step",
)
RULE_FORMS = tuple(f"{t}+{m}" for t in TRANSFORMS for m in MODELS)

WORDS = {
    4: (
        "LAMP", "DESK", "FISH", "GOLD", "HAND", "KITE", "MILK", "NEST", "PALM",
        "RAIN", "SHIP", "TREE", "WIND", "BIRD", "CAKE", "DUST", "FROG", "GATE",
    ),
    5: (
        "TABLE", "CHAIR", "HOUSE", "PLANT", "RIVER", "STONE", "TIGER", "WATER",
        "BRICK", "CLOUD", "DREAM", "FLAME", "GRAPE", "HONEY", "LIGHT", "MUSIC",
        "NIGHT", "OCEAN", "ZEBRA", "QUILT",
    ),
    6: (
        "BASKET", "CANDLE", "DOCTOR", "FLOWER", "GARDEN", "HAMMER", "ISLAND",
        "JACKET", "MARKET", "NUMBER", "ORANGE", "PENCIL", "ROCKET", "SILVER",
        "TEMPLE", "WINDOW", "BRIDGE", "CAMERA",
    ),
    7: (
        "BALLOON", "CABINET", "DOLPHIN", "FEATHER", "GARLAND", "HARVEST",
        "JOURNEY", "KITCHEN", "LANTERN", "MACHINE", "PACKAGE", "QUARTER",
        "RAINBOW", "SANDALS", "TEACHER", "VILLAGE",
    ),
    8: (
        "AIRPLANE", "BUILDING", "CALENDAR", "DIAMONDS", "ELEPHANT", "FOOTBALL",
        "GRAPHITE", "HOSPITAL", "KEYBOARD", "LAUGHTER", "MOUNTAIN", "NOTEBOOK",
        "PAINTING", "RAINFALL", "SANDWICH", "TRIANGLE", "UMBRELLA",
    ),
}
LENGTHS = (4, 5, 6, 7, 8)

WRAP = "The alphabet wraps round, so the letter after Z is A again."
LEADS = (
    "In a certain code language, {body}.",
    "In a certain code, {body}.",
    "A code language writes it this way: {body}.",
    "Under one coding rule, {body}.",
)
EXAMPLES = (
    "{word} is written as {code}",
    "{word} is coded as {code}",
    "{word} stands for {code}",
)
QUESTIONS = (
    "How is {target} written in that code?",
    "What is the code for {target}?",
    "Which code word stands for {target}?",
    "How would {target} be written in the same code?",
)
CLOSINGS = (
    "Answer with the code word only.",
    "Answer with just the code word.",
    "Answer with the code word alone, in capital letters.",
)


# --- the alphabet ----------------------------------------------------------


def _at(letter: str) -> int:
    return ord(letter) - 65


def _letter(index: int) -> str:
    return chr(65 + index % 26)


def transform(word: str, kind: str) -> str:
    """The word after the first step of the code, before any letter moves."""
    if kind == "plain":
        return word
    if kind == "reverse":
        return word[::-1]
    if kind == "mirror":
        return "".join(_letter(25 - _at(letter)) for letter in word)
    letters = list(word)
    for first in range(0, len(letters) - 1, 2):
        letters[first], letters[first + 1] = letters[first + 1], letters[first]
    return "".join(letters)


def _moves(word: str, code: str) -> list[int]:
    """How far each letter moved forward, 0 to 25."""
    return [(_at(b) - _at(a)) % 26 for a, b in zip(word, code)]


def _move_at(rule: dict, place: int, length: int) -> int:
    model, params = rule["model"], rule["params"]
    if model == "fixed":
        return params["shift"]
    if model == "by_length":
        return length + params["offset"]
    if model == "forward_step":
        return params["base"] + place * params["step"]
    if model == "backward_step":
        return params["base"] + (length - 1 - place) * params["step"]
    if model == "alternating":
        return params["first"] if place % 2 == 0 else params["second"]
    return params["first"] if (length - 1 - place) % 2 == 0 else params["second"]


def encode(word: str, rule: dict) -> str:
    """The code word `rule` gives for `word`."""
    moved = transform(word, rule["transform"])
    return "".join(
        _letter(_at(letter) + _move_at(rule, place, len(moved)))
        for place, letter in enumerate(moved)
    )


# --- fitting ---------------------------------------------------------------


def _agrees(pairs, model, params) -> bool:
    rule = {"model": model, "params": params}
    for word, code in pairs:
        wanted = _moves(word, code)
        for place, move in enumerate(wanted):
            if _move_at(rule, place, len(word)) % 26 != move:
                return False
    return True


def _fit_model(model: str, pairs) -> list[dict]:
    """The parameters of `model`, if any, that map every word to its code."""
    moves = [_moves(word, code) for word, code in pairs]
    if not moves or any(len(row) < 2 for row in moves):
        return []
    first = moves[0]
    if model == "fixed":
        params = {"shift": first[0]}
    elif model == "by_length":
        params = {"offset": (first[0] - len(first)) % 26}
    elif model == "forward_step":
        params = {"base": first[0], "step": (first[1] - first[0]) % 26}
    elif model == "backward_step":
        params = {"base": first[-1], "step": (first[-2] - first[-1]) % 26}
    elif model == "alternating":
        params = {"first": first[0], "second": first[1]}
    else:
        params = {"first": first[-1], "second": first[-2]}
    return [params] if _agrees(pairs, model, params) else []


def fits(examples) -> list[dict]:
    """Every rule in `RULE_FORMS` that turns each example word into its code."""
    found = []
    for kind in TRANSFORMS:
        pairs = [(transform(word, kind), code) for word, code in examples]
        if any(len(word) != len(code) for word, code in pairs):
            continue
        for model in MODELS:
            for params in _fit_model(model, pairs):
                found.append({"transform": kind, "model": model, "params": params})
    return found


def codes_for(examples, target: str) -> list[str]:
    """The code words the fitting rules give for `target`, without repeats."""
    return list(dict.fromkeys(encode(target, rule) for rule in fits(examples)))


# --- English ---------------------------------------------------------------


def _places(count: int) -> str:
    return "1 place" if count % 26 == 1 else f"{count % 26} places"


def _shift_phrase(count: int) -> str:
    """One distance every letter moves, said the short way round."""
    count %= 26
    if count == 0:
        return "stays where it is"
    if count > 13:
        return f"{_places(count)} forward, which is {_places(26 - count)} back"
    return f"{_places(count)} forward"


def _signed(step: int) -> int:
    step %= 26
    return step - 26 if step > 13 else step


def _step_words(step: int) -> str:
    step = _signed(step)
    if step == 0:
        return "by the same amount as"
    return f"{abs(step)} {'more' if step > 0 else 'fewer'} than"


def _move_words(rule: dict) -> str:
    """The second step of the code, in words."""
    model, params = rule["model"], rule["params"]
    if model == "fixed":
        return f"move every letter {_shift_phrase(params['shift'])}"
    if model == "by_length":
        return (
            "move every letter forward by the number of letters in the word "
            f"{'plus' if _signed(params['offset']) >= 0 else 'minus'} "
            f"{abs(_signed(params['offset']))}"
        )
    if model == "forward_step":
        return (
            f"move the first letter {_places(params['base'])} forward, and every "
            f"letter after it {_step_words(params['step'])} the letter before it"
        )
    if model == "backward_step":
        return (
            f"move the last letter {_places(params['base'])} forward, and every "
            f"letter before it {_step_words(params['step'])} the letter after it"
        )
    if model == "alternating":
        return (
            f"move the letters in odd places {_places(params['first'])} forward "
            f"and those in even places {_places(params['second'])} forward"
        )
    return (
        f"counting places from the end of the word, move the last letter and "
        f"every second letter before it {_places(params['first'])} forward, and "
        f"the rest {_places(params['second'])} forward"
    )


STEP_NAMES = {
    "reverse": "write the word backwards",
    "pair_swap": "swap the letters in pairs",
    "mirror": "replace each letter by its opposite (A for Z, B for Y)",
}


def _first_step(word: str, kind: str) -> str:
    """The transform, in words, naming the word it produces."""
    moved = transform(word, kind)
    if kind == "reverse":
        return f"{word} written backwards is {moved}"
    if kind == "pair_swap":
        return f"swapping the letters of {word} in pairs gives {moved}"
    return f"replacing each letter of {word} by its opposite (A for Z, B for Y) gives {moved}"


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _arrows(word: str, code: str) -> str:
    return ", ".join(f"{a}->{b}" for a, b in zip(word, code))


def _pairing(word: str, code: str, kind: str) -> str:
    """One line matching a word to its code under the rule's first step."""
    moved = transform(word, kind)
    tail = f"{_arrows(moved, code)}; the moves are {', '.join(str(m) for m in _moves(moved, code))}"
    if kind == "plain":
        return f"{word} is written as {code}: {tail}."
    return f"{_first_step(word, kind)}, and against {code}: {tail}."


def _why_not_plain(examples) -> str:
    """One example whose letters plainly do not move by one step, if there is one."""
    for word, code in examples:
        moves = _moves(word, code)
        steps = [(later - earlier) % 26 for earlier, later in zip(moves, moves[1:])]
        if len(dict.fromkeys(moves)) > 1 and len(dict.fromkeys(steps)) > 1:
            return (
                f"Letter for letter, {word} against {code} gives moves "
                f"{', '.join(str(move) for move in moves)}, which neither stay the "
                "same nor rise or fall by a fixed step, so the letters are not "
                "simply shifted where they stand."
            )
    return ""


def _why(rule: dict, examples) -> str:
    """Why the example words of different lengths settle this model.

    Every one of these is a claim the draw has already checked: a model that
    reads the word's length, or counts the places from the other end, fits one
    example but never two of different lengths.
    """
    lengths = [len(word) for word, _ in examples]
    if len(dict.fromkeys(lengths)) < 2:
        return ""
    spread = and_list(str(length) for length in lengths)
    model = rule["model"]
    if model in ("fixed", "by_length"):
        return (
            f"The example words are {spread} letters long and every letter moves the "
            "same distance in each, so the distance is fixed and not tied to the "
            "length of the word."
        )
    if model == "forward_step":
        return (
            f"The example words are {spread} letters long and the moves start at the "
            "same number in both, so they are counted from the front of the word, not "
            "from its end."
        )
    if model == "backward_step":
        return (
            f"The example words are {spread} letters long and the moves end at the "
            "same number in both, so they are counted from the end of the word, not "
            "from its front."
        )
    return ""


# --- drawing ---------------------------------------------------------------

PLANS = {
    1: (("plain", "fixed", 1),),
    2: (("plain", "fixed", 2), ("plain", "fixed", 2), ("plain", "fixed", 3)),
    3: (("plain", "forward_step", 2), ("plain", "forward_step", 2)),
    4: (
        ("plain", "forward_step", 2),
        ("plain", "backward_step", 2),
        ("plain", "forward_step", 3),
    ),
    5: (
        ("reverse", "fixed", 2),
        ("pair_swap", "fixed", 2),
        ("mirror", "fixed", 2),
    ),
    6: (
        ("reverse", "forward_step", 2),
        ("pair_swap", "forward_step", 2),
        ("mirror", "forward_step", 2),
        ("reverse", "backward_step", 2),
    ),
}


def _parameters(rng: random.Random, model: str, level: int) -> dict:
    if model == "fixed":
        return {"shift": rng.randint(1, 6) if level <= 2 else rng.randint(1, 25)}
    base = rng.randint(1, 10)
    step = rng.choice((1, 2, 3)) if level <= 3 else rng.choice((1, 2, 3, 4, -1, -2, -3))
    return {"base": base, "step": step % 26}


@register
class Coding(Generator):
    name = "coding"
    levels = range(1, 7)
    styles = ("letters", "rule")

    def solve(self, facts: dict) -> set[str]:
        examples = [(word, code) for word, code in facts["examples"]]
        return set(codes_for(examples, facts["target"]))

    def _prompt(self, facts: dict) -> str:
        form = EXAMPLES[facts["form"]]
        body = and_list(
            form.format(word=word, code=code) for word, code in facts["examples"]
        )
        question = QUESTIONS[facts["ask"]].format(target=facts["target"])
        return "\n".join(
            [
                LEADS[facts["lead"]].format(body=body),
                WRAP,
                f"{question} {CLOSINGS[facts['close']]}",
            ]
        )

    def _trace(self, facts: dict, style: str) -> str:
        examples = [(word, code) for word, code in facts["examples"]]
        rule = fits(examples)[0]
        kind = rule["transform"]
        target = facts["target"]
        answer = encode(target, rule)
        lines = []
        if style == "letters":
            if kind != "plain" and (opening := _why_not_plain(examples)):
                lines.append(opening)
            lines += [_pairing(word, code, kind) for word, code in examples]
            lines.append(f"So the rule is: {_move_words(rule)}.")
        else:
            opening = _move_words(rule)
            if kind != "plain":
                opening = f"first {STEP_NAMES[kind]}, then {opening}"
            lines.append(f"Rule to try: {opening} (the alphabet wrapping round).")
            for word, code in examples:
                shown = "" if kind == "plain" else f"{_first_step(word, kind)}, and "
                lines.append(
                    f"Check {word}: {shown}the rule turns it into {code}, which is "
                    "the code shown."
                )
        if reason := _why(rule, examples):
            lines.append(reason)
        moved = transform(target, kind)
        head = "" if kind == "plain" else f"{_first_step(target, kind)}, and "
        lines.append(f"Now {target}: {head}{_arrows(moved, answer)}.")
        return "\n".join([_capitalised(line) for line in lines] + [f"ANSWER: {answer}"])

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        kind, model, count = rng.choice(PLANS[level])
        rule = {"transform": kind, "model": model, "params": _parameters(rng, model, level)}
        if level == 1:
            length = rng.choice(LENGTHS)
            first, target = rng.sample(WORDS[length], 2)
            words = [first]
        else:
            lengths = rng.sample(LENGTHS, count + 1)
            words = [rng.choice(WORDS[length]) for length in lengths[:count]]
            target = rng.choice(WORDS[lengths[count]])
        examples = [[word, encode(word, rule)] for word in words]
        say = {
            "lead": rng.randrange(len(LEADS)),
            "form": rng.randrange(len(EXAMPLES)),
            "ask": rng.randrange(len(QUESTIONS)),
            "close": rng.randrange(len(CLOSINGS)),
        }
        if any(code == word for word, code in examples):
            return None
        if encode(target, rule) == target:
            return None
        pairs = [(word, code) for word, code in examples]
        if codes_for(pairs, target) != [encode(target, rule)]:
            return None  # nothing fits, or two fitting rules give different codes
        if level > 1:
            for one in pairs:
                if len(codes_for([one], target)) < 2:
                    return None  # that example alone would settle it
        return {"examples": examples, "target": target, **say}

