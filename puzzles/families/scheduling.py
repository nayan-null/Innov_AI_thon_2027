"""Scheduling: who is on which day, and from level 5 in which session of it.

One person holds one slot and no slot holds two of them, but there may be more
slots than people, so a day can stay empty. That is the difference from
`seating`: the all-different group here is not a bijection, a day that only one
person can still take is not thereby that person's day, and the deduction
stalls more often. A draw that cannot be talked through is thrown away rather
than argued with.

The days are consecutive, so "exactly 2 days before" is a difference of 2 in
the day number. From level 5 each day has a morning and an afternoon session,
the morning first: "before" then compares the day first and the session second,
while "on an earlier day" compares the day alone. Both wordings appear, and
each check matches its own wording and not the other's.
"""

import random

from puzzles.core import (
    NAMES,
    Generator,
    and_list,
    interleaved,
    register,
)
from puzzles.csp import (
    EXACT_GIVEAWAY_MAX,
    Clue,
    all_solutions,
    answered_by_one_clue,
    deduce,
)

PHRASINGS = 3
NAME_ONLY = "Answer with the name only."
DAY_ONLY = "Answer with the day only."
WEEK = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)
MAX_DAYS = len(WEEK)
SESSIONS = ("morning", "afternoon")
CALENDARS = ("week", "numbered")
SCENARIOS = (
    {"noun": "talk", "act": "speaks", "acts": "speak", "no": "does not speak",
     "intro": "give talks at a conference"},
    {"noun": "interview", "act": "is interviewed", "acts": "are interviewed",
     "no": "is not interviewed", "intro": "are interviewed for one job"},
    {"noun": "visit", "act": "visits", "acts": "visit", "no": "does not visit",
     "intro": "visit a clinic"},
)


def _words(facts) -> dict:
    return SCENARIOS[facts["scenario"]]


def _day(facts, index: int) -> str:
    if facts["calendar"] == "week":
        return WEEK[index]
    return f"day {index + 1}"


def _days(facts) -> list[str]:
    return [_day(facts, index) for index in range(facts["days"])]


def _slots(facts) -> list[int]:
    """Every day-and-session a person could hold, numbered in time order.

    One number, not a (day, session) pair, so that the tracer can shorten a run
    of them to "Monday morning to Tuesday afternoon"; a pair would have to be
    listed out, and at level 6 that alone pushed traces past the token limit.
    """
    return list(range(facts["days"] * facts["sessions"]))


def _slot(facts, day: int, session: int = 0) -> int:
    return day * facts["sessions"] + session


def _day_of(facts, slot: int) -> int:
    return slot // facts["sessions"]


def _label(facts, slot: int) -> str:
    day, session = divmod(slot, facts["sessions"])
    if facts["sessions"] == 1:
        return _day(facts, day)
    return f"{_day(facts, day)} {SESSIONS[session]}"


def _var(facts, person: str) -> str:
    return f"{person}'s day" if facts["sessions"] == 1 else f"{person}'s slot"


def _an(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _on_day(clue, facts, w):
    a, day = clue["a"], _day(facts, clue["d"])
    return (
        f"{a} {w['act']} on {day}",
        f"{a}'s {w['noun']} is on {day}",
        f"{day} is the day of {a}'s {w['noun']}",
    )


def _not_day(clue, facts, w):
    a, day = clue["a"], _day(facts, clue["d"])
    return (
        f"{a} {w['no']} on {day}",
        f"{a}'s {w['noun']} is not on {day}",
        f"{day} is not the day of {a}'s {w['noun']}",
    )


def _session(clue, facts, w):
    a, part = clue["a"], SESSIONS[clue["s"]]
    return (
        f"{a} {w['act']} in the {part}",
        f"{a}'s {w['noun']} is in the {part}",
        f"{a} has {_an(part)} {part} {w['noun']}",
    )


def _before(clue, facts, w):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} {w['act']} before {b}",
        f"{b} {w['act']} after {a}",
        f"{a}'s {w['noun']} comes before {b}'s",
    )


def _earlier_day(clue, facts, w):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} {w['act']} on an earlier day than {b}",
        f"{b} {w['act']} on a later day than {a}",
        f"the day of {a}'s {w['noun']} comes before the day of {b}'s",
    )


def _gap(clue, facts, w):
    a, b, k = clue["a"], clue["b"], clue["k"]
    if k == 1:
        return (
            f"{a}'s {w['noun']} is on the day before {b}'s",
            f"{b}'s {w['noun']} is on the day after {a}'s",
            f"{a} {w['act']} exactly 1 day before {b}",
        )
    return (
        f"{a} {w['act']} exactly {k} days before {b}",
        f"{b} {w['act']} exactly {k} days after {a}",
        f"the day of {b}'s {w['noun']} is {k} days after the day of {a}'s",
    )


def _same_day(clue, facts, w):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} and {b} {w['acts']} on the same day",
        f"{a}'s {w['noun']} and {b}'s are on the same day",
        f"one day holds both {a}'s {w['noun']} and {b}'s",
    )


def _consecutive(clue, facts, w):
    a, b = clue["a"], clue["b"]
    return (
        f"{a} and {b} {w['acts']} on consecutive days",
        f"the day of {a}'s {w['noun']} and the day of {b}'s are next to each other",
        f"one of {a} and {b} {w['act']} on the day right after the other",
    )


def _between(clue, facts, w):
    c, a, b = clue["c"], clue["a"], clue["b"]
    return (
        f"{c} {w['act']} on a day between the day of {a}'s {w['noun']} and the "
        f"day of {b}'s",
        f"the day of {c}'s {w['noun']} falls between the days of {a}'s and {b}'s",
        f"the day of {c}'s {w['noun']} is later than one of {a}'s and {b}'s and "
        f"earlier than the other",
    )


WORDINGS = {
    "on_day": _on_day,
    "not_day": _not_day,
    "session": _session,
    "before": _before,
    "earlier_day": _earlier_day,
    "gap": _gap,
    "same_day": _same_day,
    "consecutive": _consecutive,
    "between": _between,
}


def _vars(facts, clue) -> tuple[str, ...]:
    if clue["type"] == "between":
        return tuple(_var(facts, clue[key]) for key in ("c", "a", "b"))
    if clue["type"] in ("on_day", "not_day", "session"):
        return (_var(facts, clue["a"]),)
    return (_var(facts, clue["a"]), _var(facts, clue["b"]))


def _check(clue, parts: int):
    """The clue as a test on slot numbers; `parts` is the sessions in a day."""
    kind = clue["type"]
    if kind == "on_day":
        return lambda a, d=clue["d"]: a // parts == d
    if kind == "not_day":
        return lambda a, d=clue["d"]: a // parts != d
    if kind == "session":
        return lambda a, s=clue["s"]: a % parts == s
    if kind == "before":
        return lambda a, b: a < b
    if kind == "earlier_day":
        return lambda a, b: a // parts < b // parts
    if kind == "gap":
        return lambda a, b, k=clue["k"]: b // parts - a // parts == k
    if kind == "same_day":
        return lambda a, b: a // parts == b // parts
    if kind == "consecutive":
        return lambda a, b: abs(a // parts - b // parts) == 1
    return lambda c, a, b: (
        min(a // parts, b // parts) < c // parts < max(a // parts, b // parts)
    )


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _english(clue, facts) -> str:
    return WORDINGS[clue["type"]](clue, facts, _words(facts))[clue["say"]]


def clue_objects(facts) -> list[Clue]:
    """The clues as the solver and the tracer see them, numbered as in the prompt."""
    return [
        Clue(
            text=f"clue {number} ({_english(clue, facts)})",
            vars=_vars(facts, clue),
            check=_check(clue, facts["sessions"]),
            short=f"clue {number}",
        )
        for number, clue in enumerate(facts["clues"], start=1)
    ]


def _domains(facts) -> dict:
    slots = _slots(facts)
    return {_var(facts, person): list(slots) for person in facts["people"]}


def _distinct(facts) -> list[tuple[str, ...]]:
    return [tuple(_var(facts, person) for person in facts["people"])]


def _answer(facts, when: dict) -> str:
    """Read the answer to this puzzle's question out of one timetable."""
    question = facts["question"]
    people = facts["people"]
    held = {person: when[_var(facts, person)] for person in people}
    kind = question["type"]
    if kind == "who_at":
        wanted = _slot(facts, question["d"], question["s"])
        return next((who for who in people if held[who] == wanted), "nobody")
    if question["who"] not in held:
        return "nobody"
    if kind == "day_of":
        return _day(facts, _day_of(facts, held[question["who"]]))
    day = _day_of(facts, held[question["who"]])
    return next(
        (
            who
            for who in people
            if who != question["who"] and _day_of(facts, held[who]) == day
        ),
        "nobody",
    )


def _gives_away(facts) -> bool:
    """Does one clue on its own answer the question? Then it is not a puzzle."""
    question, clues = facts["question"], facts["clues"]
    kind = question["type"]
    if kind == "day_of":
        return any(
            clue["type"] == "on_day" and clue["a"] == question["who"]
            for clue in clues
        )
    if kind == "who_at":
        # With one session a day, naming someone's day names the slot's holder.
        return facts["sessions"] == 1 and any(
            clue["type"] == "on_day" and clue["d"] == question["d"] for clue in clues
        )
    return any(
        clue["type"] == "same_day" and question["who"] in (clue["a"], clue["b"])
        for clue in clues
    )


def _question_text(facts) -> str:
    question, w = facts["question"], _words(facts)
    kind = question["type"]
    if kind == "who_at":
        slot = _label(facts, _slot(facts, question["d"], question["s"]))
        return f"Who {w['act']} on {slot}? {NAME_ONLY}"
    if kind == "day_of":
        return f"On which day is {question['who']}'s {w['noun']}? {DAY_ONLY}"
    return f"Who {w['act']} on the same day as {question['who']}? {NAME_ONLY}"


def _closing(facts, answer: str) -> str:
    question, w = facts["question"], _words(facts)
    kind = question["type"]
    if kind == "who_at":
        slot = _label(facts, _slot(facts, question["d"], question["s"]))
        return f"The {w['noun']} on {slot} is {answer}'s."
    if kind == "day_of":
        return f"{question['who']}'s {w['noun']} is on {answer}."
    return f"{answer} {w['act']} on the same day as {question['who']}."


def _setting(facts) -> str:
    w = _words(facts)
    people = facts["people"]
    listed = and_list(_days(facts))
    opening = (
        f"{len(people)} friends ({', '.join(people)}) {w['intro']} over "
        f"{facts['days']} days: {listed}, in that order."
    )
    if facts["sessions"] == 1:
        return (
            f"{opening} Each of them {w['act']} on a different one of these "
            f"{facts['days']} days."
        )
    return (
        f"{opening} Each day has a morning session and an afternoon session, the "
        f"morning first, and each of them {w['act']} in a different one of these "
        f"{facts['days'] * 2} sessions."
    )


@register
class Scheduling(Generator):
    name = "scheduling"
    levels = range(1, 7)
    styles = ("elimination", "cases")

    def solve(self, facts: dict) -> set[str]:
        timetables = all_solutions(
            _domains(facts), clue_objects(facts), _distinct(facts)
        )
        return {_answer(facts, when) for when in timetables}

    def _prompt(self, facts: dict) -> str:
        lines = [_setting(facts)]
        lines += [
            f"{number}. {_capitalised(_english(clue, facts))}."
            for number, clue in enumerate(facts["clues"], start=1)
        ]
        lines.append(_question_text(facts))
        return "\n".join(lines)

    def _trace(self, facts: dict, style: str) -> str:
        sentences, when = deduce(
            _domains(facts),
            clue_objects(facts),
            _distinct(facts),
            style,
            label=lambda slot: _label(facts, slot),
        )
        answer = _answer(facts, when)
        people = facts["people"]
        order = sorted(people, key=lambda person: when[_var(facts, person)])
        if facts["sessions"] == 1:
            opening = (
                f"The days run {_day(facts, 0)} to "
                f"{_day(facts, facts['days'] - 1)} in that order, one "
                f"{_words(facts)['noun']} a day at most."
            )
        else:
            opening = (
                f"The days run {_day(facts, 0)} to "
                f"{_day(facts, facts['days'] - 1)} in that order, and within a "
                f"day the morning comes before the afternoon."
            )
        listing = ", ".join(
            f"{person} on {_label(facts, when[_var(facts, person)])}"
            for person in order
        )
        lines = [
            opening,
            *sentences,
            f"In order: {listing}.",
            _closing(facts, answer),
            f"ANSWER: {answer}",
        ]
        return "\n".join(lines)

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        size = level + 2
        sessions = 2 if level >= 5 else 1
        if sessions == 1:
            days = min(size + rng.choice((0, 0, 1, 2)), MAX_DAYS)
        else:
            days = min(-(-size // 2) + rng.choice((0, 0, 1)), MAX_DAYS)
        if days * sessions < size:
            return None
        people = rng.sample(NAMES, size)
        facts = {
            "scenario": rng.randrange(len(SCENARIOS)),
            "calendar": rng.choice(CALENDARS),
            "days": days,
            "sessions": sessions,
            "people": people,
            "clues": [],
            "question": {},
        }
        held = dict(zip(people, rng.sample(_slots(facts), size)))
        question = self._draw_question(rng, facts, held)
        if question is None:
            return None
        facts["question"] = question
        clues = self._clue_set(rng, facts, held)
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
            lambda when: _answer(facts, when),
        )

    def _draw_question(self, rng, facts, held) -> dict | None:
        people = facts["people"]
        kinds = ["who_at", "day_of", "day_of"]
        if facts["sessions"] == 2:
            kinds.append("who_with")
        kind = rng.choice(kinds)
        if kind == "who_at":
            day, session = divmod(held[rng.choice(people)], facts["sessions"])
            return {"type": kind, "d": day, "s": session}
        if kind == "day_of":
            return {"type": kind, "who": rng.choice(people)}
        shared = [
            who
            for who in people
            if any(
                other != who
                and _day_of(facts, held[other]) == _day_of(facts, held[who])
                for other in people
            )
        ]
        if not shared:
            return None
        return {"type": kind, "who": rng.choice(shared)}

    def _clue_set(self, rng, facts, held) -> list | None:
        """True clues, added until the timetable is forced, then thinned out."""
        people = facts["people"]
        sessions = facts["sessions"]
        pairs = [(a, b) for a in people for b in people if a != b]

        def say():
            return rng.randrange(PHRASINGS)

        day_of = {who: _day_of(facts, held[who]) for who in people}
        anchors = [
            {"type": "on_day", "a": who, "d": day_of[who], "say": say()}
            for who in people
        ]
        if sessions == 2:
            anchors += [
                {"type": "session", "a": who, "s": held[who] % sessions, "say": say()}
                for who in people
            ]
        not_days = [
            {"type": "not_day", "a": who, "d": day, "say": say()}
            for who in people
            for day in range(facts["days"])
            if day != day_of[who]
        ]
        befores = [
            {"type": "before", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if held[a] < held[b]
        ]
        earlier = [
            {"type": "earlier_day", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if sessions == 2 and day_of[a] < day_of[b]
        ]
        gaps = [
            {"type": "gap", "a": a, "b": b, "k": day_of[b] - day_of[a], "say": say()}
            for a, b in pairs
            if day_of[b] - day_of[a] >= 1
        ]
        same = [
            {"type": "same_day", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if a < b and sessions == 2 and day_of[a] == day_of[b]
        ]
        runs = [
            {"type": "consecutive", "a": a, "b": b, "say": say()}
            for a, b in pairs
            if a < b and abs(day_of[a] - day_of[b]) == 1
        ]
        betweens = [
            {"type": "between", "c": c, "a": a, "b": b, "say": say()}
            for c in people
            for a, b in pairs
            if a < b
            and min(day_of[a], day_of[b]) < day_of[c] < max(day_of[a], day_of[b])
        ]
        rng.shuffle(anchors)
        rest = interleaved(
            rng, [befores, gaps, runs, betweens, not_days, earlier, same]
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
