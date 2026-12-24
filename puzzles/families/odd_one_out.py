"""Odd one out: four or more items share a property, and one does not.

A list of items says nothing by itself about which of them is the stranger, so
this family keeps an explicit list of properties -- the ones a human solver
would try -- and tests every single one of them against the drawn items. An
item is a *breaker* when the property holds for all of the others and fails for
it alone, and, for the properties whose negative is as natural a thing to say
("none of them is a square"), when it is the only item the property holds for.
The draw is published only when exactly one item breaks something: if two
different items each break a property of their own, the puzzle has two
defensible answers and `generate` throws it away.

The odd one out may break more than one property at once -- the number that is
not even is often the number that is not a multiple of four either -- and that
is no ambiguity, because every one of those readings names the same item. The
trace cites the first such property in the list below.

Numbers and words never mix in one list, and the prompt says which kind of
property is shared, so that a word list is never read for its meanings.
"""

import random
from math import isqrt

from puzzles.core import Generator, and_list, register

VOWELS = "aeiou"
FIRST_HALF = "abcdefghijklm"
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
# How many lists to try inside one draw before giving the attempt up.
TRIES = 60


# --- the properties --------------------------------------------------------
#
# Each entry is (key, phrase, test). The phrase completes "12 ..." and "every
# number but 12 ...", so it is always a third-person verb phrase; `_not` turns
# it into its negative.


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % factor for factor in range(2, isqrt(n) + 1))


def _is_square(n: int) -> bool:
    return n >= 0 and isqrt(n) ** 2 == n


def _is_cube(n: int) -> bool:
    root = round(abs(n) ** (1 / 3))
    return any(candidate**3 == n for candidate in (root - 1, root, root + 1))


def _is_power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _is_triangular(n: int) -> bool:
    return n > 0 and _is_square(8 * n + 1)


def _number_properties() -> list[tuple]:
    """Narrowest first: the trace cites the first property the odd one breaks.

    Of the numbers that are all multiples of 12, every one is also even, and
    both readings name the same odd item; "they are all multiples of 12" is the
    one a reader would give, so the narrower property comes first.
    """
    found = [
        ("power_of_two", "is a power of 2", _is_power_of_two),
        ("cube", "is a perfect cube", _is_cube),
        ("digits_same", "has all its digits the same", lambda n: len(set(str(abs(n)))) == 1),
        ("triangular", "is a triangular number (1, 3, 6, 10, 15 and so on)", _is_triangular),
        ("square", "is a perfect square", _is_square),
    ]
    found += [
        (f"multiple_{k}", f"is a multiple of {k}", lambda n, k=k: n % k == 0)
        for k in range(12, 2, -1)
    ]
    found += [
        ("prime", "is a prime number", _is_prime),
        ("composite", "is a composite number", lambda n: n > 1 and not _is_prime(n)),
    ]
    found += [
        (f"digits_{k}", f"has {k} digits", lambda n, k=k: len(str(abs(n))) == k)
        for k in (1, 2, 3)
    ]
    found += [
        ("even", "is even", lambda n: n % 2 == 0),
        ("odd", "is odd", lambda n: n % 2 == 1),
    ]
    return found


def _number_of_letters(k: int):
    return lambda word: len(word) == k


def _word_properties() -> list[tuple]:
    """Narrowest first, for the same reason as the numbers."""
    found = [
        ("palindrome", "reads the same backwards", lambda word: word == word[::-1]),
        (
            "same_ends",
            "starts and ends with the same letter",
            lambda word: word[0] == word[-1],
        ),
        (
            "alphabetical",
            "has its letters in alphabetical order",
            lambda word: list(word) == sorted(word),
        ),
        (
            "first_half",
            "is spelled with letters from the first half of the alphabet only (A to M)",
            lambda word: all(letter in FIRST_HALF for letter in word),
        ),
        (
            "no_repeat",
            "uses no letter twice",
            lambda word: len(set(word)) == len(word),
        ),
        (
            "one_vowel",
            "contains exactly one vowel",
            lambda word: sum(letter in VOWELS for letter in word) == 1,
        ),
        (
            "double",
            "contains a double letter",
            lambda word: any(a == b for a, b in zip(word, word[1:])),
        ),
        ("starts_vowel", "starts with a vowel", lambda word: word[0] in VOWELS),
        ("ends_vowel", "ends with a vowel", lambda word: word[-1] in VOWELS),
    ]
    found += [
        (f"letters_{k}", f"has exactly {k} letters", _number_of_letters(k))
        for k in range(3, 11)
    ]
    found += [
        (f"has_{letter}", f"contains the letter {letter.upper()}",
         lambda word, letter=letter: letter in word)
        for letter in ALPHABET
    ]
    return found


PROPERTIES = {"numbers": _number_properties(), "words": _word_properties()}
PHRASES = {kind: dict((key, phrase) for key, phrase, _ in rows) for kind, rows in PROPERTIES.items()}

# Properties whose negative a solver would state just as readily: "they are all
# non-squares except 36", "none of them has a double letter except willow".
# An item that is the only one to *have* such a property is as arguably the odd
# one out as an item that is the only one to lack it, so both directions are
# tested. The rest are not mirrored, because nobody calls "none of them
# contains a P" or "none of them is a multiple of 7" a shared property, and
# with eight items some letter or other is always in exactly one of them.
MIRRORED = {
    "numbers": frozenset(
        {"even", "odd", "prime", "composite", "square", "cube", "power_of_two",
         "triangular", "digits_same", "multiple_10", "digits_1", "digits_2", "digits_3"}
    ),
    "words": frozenset(
        {"palindrome", "same_ends", "alphabetical", "first_half", "no_repeat",
         "one_vowel", "double", "starts_vowel", "ends_vowel"}
    ),
}

_NEGATIVES = {
    "is": "is not",
    "has": "does not have",
    "contains": "does not contain",
    "starts": "does not start",
    "ends": "does not end",
    "uses": "does not use",
    "reads": "does not read",
}


# Phrases whose negative no rule of thumb words well.
_NEGATIVE_PHRASES = {
    "starts and ends with the same letter": "does not start and end with the same letter",
    "uses no letter twice": "uses one of its letters twice",
}


def _not(phrase: str) -> str:
    """"is even" -> "is not even"; "contains the letter E" -> "does not contain ..."."""
    if phrase in _NEGATIVE_PHRASES:
        return _NEGATIVE_PHRASES[phrase]
    verb, _, rest = phrase.partition(" ")
    return f"{_NEGATIVES[verb]} {rest}"


def breakers(kind: str, items: list) -> list[tuple[str, bool, object]]:
    """Every (property, negated, item) the rest of the items share and one breaks.

    `negated` marks the mirrored reading: the property holds for the odd item
    alone, so what the others share is its negative. Plain readings come first,
    so that a trace quotes "all but one are multiples of 4" rather than "all but
    one are not powers of 2" when both are true of the same item.
    """
    plain, mirrored = [], []
    for key, _, test in PROPERTIES[kind]:
        failed = [item for item in items if not test(item)]
        if len(failed) == 1:
            plain.append((key, False, failed[0]))
        if key in MIRRORED[kind] and len(items) - len(failed) == 1:
            mirrored.append((key, True, next(i for i in items if test(i))))
    return plain + mirrored


# --- the pools -------------------------------------------------------------

WORDS = (
    "album", "amber", "anchor", "angle", "ankle", "apple", "apron", "arrow",
    "bagel", "balloon", "barrel", "basket", "beagle", "beetle", "bottle",
    "branch", "bridge", "bubble", "button", "cabbage", "camel", "candle",
    "carpet", "castle", "chemical", "cherry", "circle", "coffee", "cotton",
    "cradle", "dagger", "decimal", "dinner", "doctor", "dollar", "donkey",
    "dragon", "drawer", "eagle", "edible", "elbow", "elite", "engine",
    "errand", "error", "escape", "estate", "event", "fabric", "feather",
    "fiddle", "finger", "flower", "forest", "garden", "giggle", "glass",
    "grass", "gutter", "hammer", "harbour", "hollow", "honey", "hunter",
    "icicle", "igloo", "insect", "inside", "island", "ivory", "jacket",
    "jigsaw", "jiggle", "jumper", "jungle", "kayak", "kettle", "kitten",
    "label", "ladder", "lantern", "lemon", "letter", "level", "lobby",
    "magnet", "mammal", "marble", "meadow", "medal", "medical", "middle",
    "mirror", "mitten", "monkey", "muffin", "napkin", "needle", "nickel",
    "noodle", "number", "ocean", "office", "onion", "orange", "otter",
    "oyster", "paddle", "palace", "pebble", "pencil", "pepper", "pillow",
    "pocket", "pudding", "puddle", "puppet", "rabbit", "radar", "ribbon",
    "river", "rocket", "rotor", "rubber", "saddle", "shadow", "silver",
    "sister", "socket", "spider", "sports", "stairs", "summer", "sunset",
    "table", "target", "teapot", "tennis", "ticket", "toast", "tomato",
    "treat", "trust", "tunnel", "turtle", "umbrella", "uncle", "valley",
    "velvet", "vessel", "village", "violet", "waffle", "wallet", "willow",
    "window", "winter", "wooden", "yellow", "yogurt", "zebra", "zipper",
)

# Which property the shared one is drawn from, and how wide a pool the numbers
# come from. The later levels reach for properties a reader has to look for.
NUMBER_RANGES = {1: (10, 99), 2: (10, 99), 3: (10, 199), 4: (10, 199), 5: (10, 399), 6: (10, 399)}
NUMBER_TARGETS = {
    1: ("even", "odd", "multiple_5", "multiple_10", "multiple_3"),
    2: ("even", "odd", "multiple_3", "multiple_4", "multiple_5", "square"),
    3: ("square", "prime", "multiple_4", "multiple_6", "multiple_7", "multiple_9"),
    4: ("prime", "square", "multiple_7", "multiple_8", "multiple_11", "composite"),
    # No cubes or powers of two: fewer than eight of either fit in any of these
    # ranges, so a list of them could not be drawn. They earn their place in the
    # property list as the trap they are, not as a property to share.
    5: ("square", "prime", "multiple_7", "multiple_11", "multiple_12", "digits_same"),
    6: ("square", "prime", "multiple_7", "triangular", "digits_same", "multiple_12"),
}
WORD_TARGETS = {
    1: ("starts_vowel", "ends_vowel", "double", "letters_5", "letters_6"),
    2: ("starts_vowel", "ends_vowel", "double", "letters_6", "has_e"),
    3: ("double", "no_repeat", "one_vowel", "letters_6", "has_r"),
    4: ("no_repeat", "one_vowel", "same_ends", "letters_7", "has_l"),
    5: ("same_ends", "first_half", "one_vowel", "no_repeat", "has_t"),
    6: ("same_ends", "first_half", "one_vowel", "no_repeat", "has_s"),
}

LEADS = {
    "numbers": (
        "All but one of the {size} numbers below share a numerical property.",
        "{size} numbers are listed below. {share} of them share a numerical "
        "property that the remaining one does not.",
        "Below are {size} numbers. Every one of them but a single odd one out "
        "shares a numerical property.",
    ),
    "words": (
        "All but one of the {size} words below share a property of their spelling.",
        "{size} words are listed below. {share} of them are spelled in a way that "
        "shares a property, and one is not.",
        "Below are {size} words. Every one of them but a single odd one out shares "
        "a property of its spelling.",
    ),
}
SPELLING = "Go by the spelling of the words, not by what they mean."
CLOSINGS = {
    "numbers": (
        "Answer with the odd number only.",
        "Answer with that number alone.",
        "Answer with the number only.",
    ),
    "words": (
        "Answer with the odd word only.",
        "Answer with that word alone.",
        "Answer with the word only.",
    ),
}


def _noun(kind: str) -> str:
    return "number" if kind == "numbers" else "word"


def _shown(items) -> str:
    return ", ".join(str(item) for item in items)


def _candidates(level: int, key: str) -> list:
    """Every item in the level's pool that has the property, and every one that does not."""
    test = next(check for name, _, check in PROPERTIES[_kind_of(key)] if name == key)
    pool = _pool(level, key)
    return [item for item in pool if test(item)], [item for item in pool if not test(item)]


def _kind_of(key: str) -> str:
    return "numbers" if key in PHRASES["numbers"] else "words"


def _pool(level: int, key: str) -> list:
    if _kind_of(key) == "words":
        return list(WORDS)
    low, high = NUMBER_RANGES[level]
    return list(range(low, high + 1))


@register
class OddOneOut(Generator):
    name = "odd_one_out"
    levels = range(1, 7)
    styles = ("shared", "scan")

    def solve(self, facts: dict) -> set[str]:
        return {str(item) for _, _, item in breakers(facts["kind"], facts["items"])}

    def _prompt(self, facts: dict) -> str:
        kind, items = facts["kind"], facts["items"]
        size = len(items)
        lines = [
            LEADS[kind][facts["lead"]].format(size=size, share=size - 1),
        ]
        if kind == "words":
            lines.append(SPELLING)
        lines.append(_shown(items))
        lines.append(
            f"Which {_noun(kind)} is the odd one out? {CLOSINGS[kind][facts['close']]}"
        )
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        kind, items = facts["kind"], facts["items"]
        noun = _noun(kind)
        key, negated, odd = breakers(kind, items)[0]
        phrase = PHRASES[kind][key]
        shared, breaks = (_not(phrase), phrase) if negated else (phrase, _not(phrase))
        rest = [item for item in items if item != odd]
        lines = [f"The {noun}s are {_shown(items)}."]
        if style == "shared":
            lines += [
                f"Every one of {and_list(rest)} {shared}.",
                f"{odd}, though, {breaks}.",
            ]
        else:
            one_at_a_time = "; ".join(
                f"{item} {shared if item != odd else breaks}" for item in items
            )
            lines += [
                f"Take them one at a time: {one_at_a_time}.",
                f"Every {noun} but {odd} {shared}.",
            ]
        lines += [
            f"No other {noun} is the only one to fail a property that the rest all "
            f"share, so {odd} is the one that does not belong.",
            f"ANSWER: {odd}",
        ]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        """A shared property, items that have it, and one item that does not.

        Most lists drawn this way have a second item that some other property
        in the list singles out, and those are no use; the loop keeps drawing
        until one survives, because a kind and a level that needed a fresh
        `_draw` each time would run out of attempts.
        """
        size = level + 3
        kind = rng.choice(("numbers", "numbers", "words"))
        targets = NUMBER_TARGETS[level] if kind == "numbers" else WORD_TARGETS[level]
        for _ in range(TRIES):
            key = rng.choice(targets)
            sharing, breaking = _candidates(level, key)
            if len(sharing) < size - 1 or not breaking:
                continue
            items = rng.sample(sharing, size - 1) + [rng.choice(breaking)]
            rng.shuffle(items)
            if kind == "numbers" and rng.random() < 0.5:
                items = sorted(items)
            # One breaking item and no other: a second one would be as good an
            # answer, whichever property the reader happened to look for.
            if len({item for _, _, item in breakers(kind, items)}) != 1:
                continue
            return {
                "kind": kind,
                "items": items,
                "lead": rng.randrange(len(LEADS[kind])),
                "close": rng.randrange(len(CLOSINGS[kind])),
            }
        return None
