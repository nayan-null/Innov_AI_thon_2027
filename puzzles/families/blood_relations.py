"""Blood relations: a family given one link at a time, and one relation to name.

English kinship is looser than a solver can be, so this family fixes a
convention for every place where two readings are possible. The prompt states
the two that a reader could not guess.

* Every marriage is between one man and one woman. This is what lets a link
  that names no gender ("X is the spouse of Y") still pin a gender down once
  some other clue calls X a husband, which is how the higher levels hide the
  genders.
* A parent's husband or wife counts as a parent too, and two people who share
  a parent are full brother and sister. No step- or half- relation is ever the
  answer, and siblings share both parents.
* "cousin" means a first cousin of either sex: no degree, no "once removed".
  A puzzle whose answer would need a degree is thrown away instead.
* "uncle" and "aunt" cover a parent's sibling and that sibling's husband or
  wife. "nephew" and "niece" cover only a sibling's child, never a spouse's
  sibling's child, because usage is divided on that one; such a puzzle is
  thrown away.
* If two different relation words both fit the clues, the puzzle is thrown
  away rather than shipped with one of them picked.
"""

import itertools
import random

from puzzles.core import NAMES, Generator, NeedsSplit, and_list, register

# Whom each shared name is taken to be. A puzzle states every gender it needs,
# so the table is not what makes a puzzle solvable; it is here so that no
# puzzle calls Kabir somebody's wife, which would set a reader's own reading of
# the names against the clues.
GENDER_OF = {
    "Aarav": "m", "Aditi": "f", "Advait": "m", "Akash": "m", "Amara": "f",
    "Ananya": "f", "Aniket": "m", "Anjali": "f", "Arjun": "m", "Aryan": "m",
    "Asha": "f", "Bhavna": "f", "Chaitra": "f", "Chetan": "m", "Darsh": "m",
    "Deepa": "f", "Devika": "f", "Dhruv": "m", "Divya": "f", "Esha": "f",
    "Farhan": "m", "Gaurav": "m", "Gayatri": "f", "Harsh": "m", "Hemant": "m",
    "Indira": "f", "Ishaan": "m", "Ishita": "f", "Jatin": "m", "Kabir": "m",
    "Kalpana": "f", "Kavya": "f", "Keshav": "m", "Kiran": "m", "Lakshmi": "f",
    "Lalit": "m", "Madhu": "f", "Mahesh": "m", "Manav": "m", "Meera": "f",
    "Mohit": "m", "Naina": "f", "Nikhil": "m", "Nisha": "f", "Omkar": "m",
    "Pallavi": "f", "Parth": "m", "Pooja": "f", "Pranav": "m", "Priya": "f",
    "Rahul": "m", "Rajeev": "m", "Rekha": "f", "Rhea": "f", "Ritika": "f",
    "Rohan": "m", "Sahil": "m", "Sanjay": "m", "Sarika": "f", "Shreya": "f",
    "Siddharth": "m", "Simran": "f", "Sneha": "f", "Suresh": "m", "Tanvi": "f",
    "Tarun": "m", "Uday": "m", "Usha": "f", "Varun": "m", "Vedant": "m",
    "Vikram": "m", "Yash": "m",
}
WORDS = {
    "parent": {"m": "father", "f": "mother", None: "parent"},
    "child": {"m": "son", "f": "daughter", None: "child"},
    "sibling": {"m": "brother", "f": "sister", None: "sibling"},
    "spouse": {"m": "husband", "f": "wife", None: "spouse"},
}
KIND = {word: kind for kind, words in WORDS.items() for word in words.values()}
WORD_GENDER = {
    word: gender for words in WORDS.values() for gender, word in words.items()
}
MAX_CHILDREN = 3
QUESTIONS = 2
WORD_ONLY = "Answer with the relation word only."
CONVENTIONS = (
    "In this family each marriage is between a man and a woman, a parent's "
    "husband or wife counts as a parent too, and any two people with a parent "
    "in common are brother and sister."
)


def _phrasings(rel: str) -> tuple[str, ...]:
    """Ways to word "a is the <rel> of b", all saying exactly that."""
    forms = [
        "{a} is the {rel} of {b}",
        "{b}'s {rel} is {a}",
        "{a} is {b}'s {rel}",
        "{b} has a {rel} named {a}",
    ]
    if rel == "spouse":
        # Only for the word that gives no gender away: "married to" would drop
        # the "husband" that the solver reads a gender out of.
        forms.append("{a} is married to {b}")
    return tuple(forms)


def _english(link: dict) -> str:
    return _phrasings(link["rel"])[link["say"]].format(
        a=link["a"], b=link["b"], rel=link["rel"]
    )


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _parent_pair(link: dict) -> tuple[str, str] | None:
    """(parent, child) for a link that states a parent-child tie, else None."""
    kind = KIND[link["rel"]]
    if kind == "parent":
        return link["a"], link["b"]
    if kind == "child":
        return link["b"], link["a"]
    return None


def _kin(people: list[str], links: list[dict]):
    """Parents, spouses and siblings implied by the links, or None if impossible.

    The links name some ties directly; the rest follow from the two conventions
    in the module docstring, applied until nothing more follows.
    """
    par = {person: set() for person in people}
    spouse = {person: set() for person in people}
    sib = {person: set() for person in people}
    for link in links:
        pair = _parent_pair(link)
        if pair is not None:
            par[pair[1]].add(pair[0])
        elif KIND[link["rel"]] == "sibling":
            sib[link["a"]].add(link["b"])
            sib[link["b"]].add(link["a"])
        else:
            spouse[link["a"]].add(link["b"])
            spouse[link["b"]].add(link["a"])
    changed = True
    while changed:
        changed = False
        for person in people:
            group = {person} | sib[person]
            shared = set()
            for member in group:
                shared |= par[member]
            shared |= {mate for member in shared for mate in spouse[member]}
            for member in group:
                if not shared <= par[member]:
                    par[member] |= shared
                    changed = True
        for one, other in itertools.combinations(people, 2):
            if par[one] & par[other] and other not in sib[one]:
                sib[one].add(other)
                sib[other].add(one)
                changed = True
        for person in people:
            extra = {far for near in sib[person] for far in sib[near]} - {person}
            if not extra <= sib[person]:
                sib[person] |= extra
                for far in extra:
                    sib[far].add(person)
                changed = True
    if any(person in par[person] for person in people):
        return None
    return par, spouse, sib


def _above(par: dict, start: str) -> dict:
    """How many generations above `start` each of its ancestors stands."""
    levels = {start: 0}
    frontier = [start]
    while frontier:
        later = []
        for person in frontier:
            for older in sorted(par[person]):
                if older not in levels:
                    levels[older] = levels[person] + 1
                    later.append(older)
        frontier = later
    return levels


def _relation_words(kin, genders: dict, x: str, y: str) -> set[str]:
    """Every word in the family's vocabulary that fits "x is the ___ of y"."""
    par, spouse, sib = kin
    if x == y:
        return set()
    kids = {person: {kid for kid in par if person in par[kid]} for person in par}

    def word(male: str, female: str) -> str:
        return male if genders[x] == "m" else female

    out = set()
    if x in spouse[y]:
        out.add(word("husband", "wife"))
    if x in par[y]:
        out.add(word("father", "mother"))
    if y in par[x]:
        out.add(word("son", "daughter"))
    if x in sib[y]:
        out.add(word("brother", "sister"))
    up, down = _above(par, y), _above(par, x)
    if up.get(x) == 2:
        out.add(word("grandfather", "grandmother"))
    if up.get(x) == 3:
        out.add(word("great-grandfather", "great-grandmother"))
    if down.get(y) == 2:
        out.add(word("grandson", "granddaughter"))
    if down.get(y) == 3:
        out.add(word("great-grandson", "great-granddaughter"))
    elders = {older for parent in par[y] for older in sib[parent]}
    elders |= {mate for elder in elders for mate in spouse[elder]}
    if x in elders:
        out.add(word("uncle", "aunt"))
    if any(parent in sib[y] for parent in par[x]):
        out.add(word("nephew", "niece"))
    if x not in sib[y] and any(
        one in sib[other] for one in par[x] for other in par[y]
    ):
        out.add("cousin")
    if any(x in par[mate] for mate in spouse[y]):
        out.add(word("father-in-law", "mother-in-law"))
    if any(x in spouse[kid] for kid in kids[y]):
        out.add(word("son-in-law", "daughter-in-law"))
    if any(x in sib[mate] for mate in spouse[y]) or any(
        x in spouse[brother] for brother in sib[y]
    ):
        out.add(word("brother-in-law", "sister-in-law"))
    return out


def _stated(facts: dict) -> dict:
    """The genders the clues name outright, each from the word used of them."""
    known = {}
    for link in facts["links"]:
        gender = WORD_GENDER[link["rel"]]
        if gender is not None:
            known[link["a"]] = gender
    return known


def _spouse_pairs(facts: dict) -> list[tuple[str, str]]:
    return [
        (link["a"], link["b"])
        for link in facts["links"]
        if KIND[link["rel"]] == "spouse"
    ]


def _determined(facts: dict) -> dict:
    """Every gender the clues fix, outright or through a marriage."""
    known = _stated(facts)
    pairs = _spouse_pairs(facts)
    changed = True
    while changed:
        changed = False
        for one, other in pairs:
            for named, mate in ((one, other), (other, one)):
                if named in known and mate not in known:
                    known[mate] = "f" if known[named] == "m" else "m"
                    changed = True
    return known


def _path(facts: dict, start: str, goal: str) -> list[tuple[str, str, int]] | None:
    """The clues leading from `start` to `goal`, as (from, to, clue index)."""
    near: dict[str, list[tuple[str, int]]] = {}
    for number, link in enumerate(facts["links"]):
        near.setdefault(link["a"], []).append((link["b"], number))
        near.setdefault(link["b"], []).append((link["a"], number))
    came: dict[str, tuple[str, int] | None] = {start: None}
    queue = [start]
    while queue:
        here = queue.pop(0)
        if here == goal:
            break
        for there, number in near.get(here, []):
            if there not in came:
                came[there] = (here, number)
                queue.append(there)
    if goal not in came:
        return None
    steps = []
    here = goal
    while came[here] is not None:
        back, number = came[here]
        steps.append((back, here, number))
        here = back
    steps.reverse()
    return steps


def _role(link: dict, to: str) -> str:
    """What `to` is to the other person in `link`."""
    pair = _parent_pair(link)
    if pair is None:
        return KIND[link["rel"]]
    return "parent" if to == pair[0] else "child"


def _distances(people: list[str], edges: list[tuple[str, str, str]]) -> dict:
    """How many links apart every two people are."""
    near = {person: [] for person in people}
    for _, one, other in edges:
        near[one].append(other)
        near[other].append(one)
    out = {}
    for start in people:
        seen = {start: 0}
        queue = [start]
        while queue:
            here = queue.pop(0)
            for there in near[here]:
                if there not in seen:
                    seen[there] = seen[here] + 1
                    queue.append(there)
        out[start] = seen
    return out


def _question_text(facts: dict) -> str:
    question = facts["question"]
    x, y = question["x"], question["y"]
    asked = (f"How is {x} related to {y}?", f"What is {x} to {y}?")[question["say"]]
    return f"{asked} {WORD_ONLY}"


def _gender_line(facts: dict, determined: dict) -> str | None:
    """Where the asked person's gender comes from, if the clues give one."""
    x = facts["question"]["x"]
    if x not in determined:
        return None
    sex = "male" if determined[x] == "m" else "female"
    for number, link in enumerate(facts["links"], start=1):
        if link["a"] == x and WORD_GENDER[link["rel"]] is not None:
            return (
                f"Clue {number} calls {x} the {link['rel']} of {link['b']}, "
                f"so {x} is {sex}."
            )
    for number, link in enumerate(facts["links"], start=1):
        if (
            KIND[link["rel"]] == "spouse"
            and link["b"] == x
            and WORD_GENDER[link["rel"]] is not None
        ):
            return (
                f"Clue {number} makes {link['a']} the {link['rel']} of {x}, and a "
                f"marriage here is between a man and a woman, so {x} is {sex}."
            )
    return f"The clues leave {x} {sex}."


@register
class BloodRelations(Generator):
    name = "blood_relations"
    levels = range(1, 7)
    styles = ("chain", "levels")

    def solve(self, facts: dict) -> set[str]:
        people = list(facts["people"])
        kin = _kin(people, facts["links"])
        if kin is None:
            return set()
        x, y = facts["question"]["x"], facts["question"]["y"]
        if x not in people or y not in people:
            return set()
        stated = _stated(facts)
        pairs = _spouse_pairs(facts)
        unknown = [person for person in people if person not in stated]
        out: set[str] = set()
        for combination in itertools.product("mf", repeat=len(unknown)):
            genders = dict(stated)
            genders.update(zip(unknown, combination))
            if any(genders[one] == genders[other] for one, other in pairs):
                continue
            out |= _relation_words(kin, genders, x, y)
        return out

    def _prompt(self, facts: dict) -> str:
        lines = [f"{and_list(facts['people'])} belong to one family."]
        lines += [
            f"{number}. {_capitalised(_english(link))}."
            for number, link in enumerate(facts["links"], start=1)
        ]
        lines.append(CONVENTIONS)
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        x, y = facts["question"]["x"], facts["question"]["y"]
        kin = _kin(facts["people"], facts["links"])
        determined = _determined(facts)
        if kin is None:
            raise NeedsSplit("the clues do not describe a family")
        words = _relation_words(kin, {**determined, x: determined.get(x, "m")}, x, y)
        other = _relation_words(kin, {**determined, x: determined.get(x, "f")}, x, y)
        if len(words | other) != 1:
            raise NeedsSplit("the clues leave more than one relation word")
        (answer,) = words
        steps = _path(facts, y, x)
        if steps is None:
            raise NeedsSplit("the clues do not connect the two people")
        lines = self._steps(facts, determined, steps, y, style)
        gender = _gender_line(facts, determined)
        if gender is not None:
            lines.append(gender)
        lines.append(f"So {x} is {y}'s {answer}.")
        lines.append(f"ANSWER: {answer}")
        return "\n".join(lines)

    def _steps(self, facts, determined, steps, y, style) -> list[str]:
        told = []
        chain = []
        level = 0
        if style == "chain":
            told.append(f"Follow the clues from {y}.")
        else:
            told.append(f"Count generations from {y}, who is at level 0.")
        for frm, to, number in steps:
            role = _role(facts["links"][number], to)
            word = WORDS[role][determined.get(to)]
            chain.append(word)
            if style == "chain":
                told.append(f"Clue {number + 1} makes {to} the {word} of {frm}.")
                continue
            level += {"parent": 1, "child": -1}.get(role, 0)
            where = {
                "parent": "one generation up",
                "child": "one generation down",
            }.get(role, "in the same generation")
            at = f"level {level:+d}" if level else "level 0"
            told.append(
                f"Clue {number + 1}: {to} is the {word} of {frm}, {where}, at {at}."
            )
        if style == "chain":
            told.append(f"{steps[-1][1]} is therefore {y}'s " + "'s ".join(chain) + ".")
        return told

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        people, edges, genders, spouse = self._tree(rng, size)
        plain = [
            {"a": a, "b": b, "rel": WORDS[kind][None], "say": 0}
            for kind, a, b in edges
        ]
        kin = _kin(people, plain)
        if kin is None:
            return None
        asked = self._draw_question(rng, people, edges, kin, genders, spouse, level)
        if asked is None:
            return None
        x, y = asked
        links = self._links(rng, edges, genders, spouse, x, level)
        rng.shuffle(links)
        listed = list(people)
        rng.shuffle(listed)
        return {
            "people": listed,
            "links": links,
            "question": {"x": x, "y": y, "say": rng.randrange(QUESTIONS)},
        }

    def _tree(self, rng, size):
        """A family of `size` people joined by one link fewer, with genders.

        Each new person is given a name of the gender their place in the family
        needs, so that a wife is never called Kabir.
        """
        pools = {
            gender: [name for name in NAMES if GENDER_OF[name] == gender]
            for gender in ("m", "f")
        }
        for pool in pools.values():
            rng.shuffle(pool)
        genders: dict[str, str] = {}
        spouse: dict[str, str] = {}
        parented: dict[str, bool] = {}
        children: dict[str, int] = {}
        edges: list[tuple[str, str, str]] = []
        placed: list[str] = []

        def add(gender: str) -> str:
            name = pools[gender].pop()
            genders[name] = gender
            parented[name] = False
            children[name] = 0
            placed.append(name)
            return name

        add(rng.choice(("m", "f")))
        for _ in range(size - 1):
            options = []
            for old in placed:
                if old not in spouse:
                    options.append(("spouse", old))
                if not parented[old]:
                    options.append(("parent", old))
                if children[old] < MAX_CHILDREN:
                    options.append(("child", old))
                options.append(("sibling", old))
            role, old = options[rng.randrange(len(options))]
            if role == "spouse":
                new = add("f" if genders[old] == "m" else "m")
                spouse[new], spouse[old] = old, new
                edges.append(("spouse", new, old))
            elif role == "parent":
                new = add(rng.choice(("m", "f")))
                parented[old] = True
                children[new] += 1
                edges.append(("parent", new, old))
            elif role == "child":
                new = add(rng.choice(("m", "f")))
                parented[new] = True
                children[old] += 1
                edges.append(("parent", old, new))
            else:
                new = add(rng.choice(("m", "f")))
                edges.append(("sibling", new, old))
        return placed, edges, genders, spouse

    def _draw_question(self, rng, people, edges, kin, genders, spouse, level):
        """Two people at least two links apart whose relation has one word."""
        apart = _distances(people, edges)
        pairs = [
            (x, y)
            for x in people
            for y in people
            if x != y
            and apart[x].get(y, 0) >= 2
            and len(_relation_words(kin, genders, x, y)) == 1
        ]
        if level >= 4:
            # The asked person's gender is told by the marriage convention
            # rather than by a word used of them, so they need a spouse.
            pairs = [pair for pair in pairs if pair[0] in spouse] or pairs
        if not pairs:
            return None
        # Prefer the longest chain of clues the family offers: a question two
        # links away is the same puzzle at every level.
        furthest = max(apart[x][y] for x, y in pairs)
        far = [pair for pair in pairs if apart[pair[0]][pair[1]] == furthest]
        pool = far if rng.random() < 0.7 else pairs
        return pool[rng.randrange(len(pool))]

    def _links(self, rng, edges, genders, spouse, x, level):
        """One statement per link, wording some of the genders away."""
        quiet = 0.0 if level <= 3 else 0.5
        links = []
        for kind, a, b in edges:
            if kind == "parent":
                subject, other, role = (a, b, "parent") if rng.random() < 0.5 else (b, a, "child")
            else:
                subject, other = (a, b) if rng.random() < 0.5 else (b, a)
                role = kind
            hide = rng.random() < quiet
            if subject == x:
                # The asked person's own gender is stated at the easy levels and
                # left to the marriage convention at the hard ones.
                hide = level >= 4 and x in spouse
            if kind == "spouse" and x in (a, b) and level >= 4:
                # Word this one from the partner, so it gives x's gender away
                # only through the convention.
                subject, other = (b, a) if a == x else (a, b)
                hide = False
            rel = WORDS[role][None if hide else genders[subject]]
            links.append(
                {
                    "a": subject,
                    "b": other,
                    "rel": rel,
                    "say": rng.randrange(len(_phrasings(rel))),
                }
            )
        return links
