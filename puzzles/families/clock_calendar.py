"""Clocks and calendars: hand angles, clocks that drift, and days of the week.

Three things are asked here, and each has its own exact arithmetic:

* the angle between the hands of a correct clock, worked in `Fraction` because
  the hour hand moves half a degree a minute;
* the reading of a clock that gains or loses a fixed number of minutes in a
  day or an hour, worked in whole minutes, with the length of the span stored
  as a count of periods so that nothing has to divide;
* the day of the week of a date, checked with `datetime`.

The write-up never uses `datetime`. A person finds a day of the week by
counting *odd days* — the days left over once whole weeks are taken out of
each stretch of the calendar — so that is what the trace teaches, and
`datetime` is only the independent check that the counting came out right.
"""

import random
from datetime import date, datetime, timedelta
from fractions import Fraction

from puzzles.core import NAMES, Generator, ordinal, register

PHRASINGS = 3
# 0 odd days means Sunday, which is where the counting method starts.
DAYS = (
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
)
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
CENTURY_ODD = (0, 5, 3, 1)  # odd days left by 0, 1, 2 or 3 complete centuries

ANGLE_RULE = (
    "Give the smaller of the two angles the hands make, in degrees; a half "
    "degree is possible. Answer with the number only."
)
CLOCK_RULE = "Answer with the time in 24-hour HH:MM form."
DAY_RULE = "Answer with the name of the day only."

ANGLE_STEPS = {1: 30, 2: 15, 3: 5, 4: 1, 5: 1, 6: 1}
DAY_SHAPES = {
    1: ("days",),
    2: ("days",),
    3: ("absolute", "days"),
    4: ("absolute", "years"),
    5: ("absolute", "years"),
    6: ("absolute", "years"),
}
DAY_YEARS = {
    1: (2000, 2025), 2: (2000, 2025), 3: (1900, 2050),
    4: (1850, 2100), 5: (1700, 2200), 6: (1600, 2400),
}
DAY_SHIFT = {1: (2, 30), 2: (2, 60), 3: (10, 200), 4: (1, 12), 5: (1, 30), 6: (1, 60)}
CLOCK_RATES = {2: (2, 8), 3: (2, 12), 4: (2, 15), 5: (2, 20), 6: (2, 24)}


def _leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _days_in(year: int, month: int) -> int:
    if month == 2 and _leap(year):
        return 29
    return MONTH_DAYS[month - 1]


# --- odd-day counting, the method the trace teaches -----------------------


def _odd_parts(year: int, month: int, day: int) -> dict:
    """Every number the hand method needs for one date."""
    before = year - 1
    cycles, rest = divmod(before, 400)
    centuries, extra = divmod(rest, 100)
    leaps = extra // 4  # a multiple of 100 is a multiple of 4, so this is exact
    month_days = sum(_days_in(year, each) for each in range(1, month))
    century_odd = CENTURY_ODD[centuries]
    return {
        "cycles": cycles,
        "cycle_years": cycles * 400,
        "centuries": centuries,
        "century_odd": century_odd,
        "century_start": cycles * 400 + 1,
        "century_end": cycles * 400 + centuries * 100,
        "extra": extra,
        "leaps": leaps,
        "plain_days": extra + leaps,
        "month_days": month_days,
        "day": day,
        "total": (century_odd + extra + leaps + month_days + day) % 7,
    }


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _weeks(count: int) -> str:
    """"57 = 8 x 7 + 1", the step that drops whole weeks."""
    whole, left = divmod(count, 7)
    return f"{count} = {whole} x 7 + {left}"


# --- answers, found without the tracer ------------------------------------


def _target_date(facts: dict) -> date:
    shift = facts["shift"]
    start = date(*facts["ref"])
    if shift["unit"] == "days":
        return start + timedelta(days=shift["n"])
    return date(start.year + shift["n"], start.month, start.day)


def _span_days(facts: dict) -> int:
    return (_target_date(facts) - date(*facts["ref"])).days


def _lead(hour: int, minute: int) -> Fraction:
    """Degrees by which the minute hand is ahead of the hour hand."""
    return Fraction(11, 2) * minute - 30 * (hour % 12)


def _smaller_angle(hour: int, minute: int) -> Fraction:
    apart = abs(_lead(hour, minute)) % 360
    return min(apart, 360 - apart)


def _degrees(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.1f}"


def _period(facts: dict) -> int:
    return 1440 if facts["per"] == "day" else 60


def _true_minutes(facts: dict) -> int:
    return facts["periods"] * _period(facts)


def _shown_minutes(facts: dict) -> int:
    return facts["periods"] * (_period(facts) + facts["sign"] * facts["rate"])


def _set_at(facts: dict) -> datetime:
    return datetime(*facts["set"])


def _true_moment(facts: dict) -> datetime:
    return _set_at(facts) + timedelta(minutes=_true_minutes(facts))


def _shown_moment(facts: dict) -> datetime:
    return _set_at(facts) + timedelta(minutes=_shown_minutes(facts))


def _hhmm(moment: datetime) -> str:
    return f"{moment.hour:02d}:{moment.minute:02d}"


def _answer(facts: dict) -> str:
    kind = facts["kind"]
    if kind == "angle":
        return _degrees(_smaller_angle(facts["hour"], facts["minute"]))
    if kind == "clock":
        wanted = _true_moment(facts) if facts["ask"] == "true" else _shown_moment(facts)
        return _hhmm(wanted)
    if "ref" in facts:
        start = DAYS.index(facts["ref_day"])
        return DAYS[(start + _span_days(facts)) % 7]
    return DAYS[(date(*facts["date"]).weekday() + 1) % 7]


# --- wording --------------------------------------------------------------


def _date_text(parts) -> str:
    year, month, day = parts[0], parts[1], parts[2]
    return f"{day} {MONTHS[month - 1]} {year}"


def _dial(hour: int, minute: int) -> str:
    return f"{hour}:{minute:02d}"


def _rate_text(facts: dict) -> str:
    verb = "gains" if facts["sign"] > 0 else "loses"
    span = "a day" if facts["per"] == "day" else "an hour"
    return f"{verb} {facts['rate']} minutes {span}"


def _span_text(facts: dict) -> str:
    count = facts["periods"]
    unit = "day" if facts["per"] == "day" else "hour"
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def _angle_question(facts: dict) -> str:
    shown = _dial(facts["hour"], facts["minute"])
    asked = (
        f"A clock keeping correct time shows {shown}. What is the angle "
        f"between its hour hand and its minute hand?",
        f"At {shown}, what angle do the hour hand and the minute hand of a "
        f"correct clock make with each other?",
        f"What is the angle between the two hands of a correct clock at "
        f"{shown}?",
    )
    return f"{asked[facts['say'] % PHRASINGS]} {ANGLE_RULE}"


def _clock_question(facts: dict) -> str:
    who, drift = facts["who"], _rate_text(facts)
    opening = _hhmm(_set_at(facts))
    opening_date = _date_text(facts["set"])
    say = facts["say"] % PHRASINGS
    if facts["ask"] == "true":
        reading = _hhmm(_shown_moment(facts))
        asked = (
            f"{who}'s clock {drift}. It was set to the correct time at "
            f"{opening} on {opening_date}, and later that day it reads "
            f"{reading}. What is the correct time at that moment?",
            f"A clock that {drift} was put right at {opening} on "
            f"{opening_date}. Later the same day the clock reads {reading}. "
            f"What is the true time then?",
            f"{who} sets a clock to the correct time at {opening} on "
            f"{opening_date}. The clock {drift}. When the clock shows "
            f"{reading} that same day, what is the correct time?",
        )
        return f"{asked[say]} {CLOCK_RULE}"
    moment = _true_moment(facts)
    true_text = f"{_hhmm(moment)} on {_date_text((moment.year, moment.month, moment.day))}"
    asked = (
        f"{who}'s clock {drift}. It was set to the correct time at {opening} "
        f"on {opening_date}. What time does the clock show when the correct "
        f"time is {true_text}?",
        f"A clock that {drift} was put right at {opening} on {opening_date}. "
        f"What will it read when the correct time is {true_text}?",
        f"{who} sets a clock to the correct time at {opening} on "
        f"{opening_date}. The clock {drift}. What time will the clock show at "
        f"{true_text} by correct time?",
    )
    return f"{asked[say]} {CLOCK_RULE}"


def _day_question(facts: dict) -> str:
    say = facts["say"] % PHRASINGS
    if "ref" not in facts:
        wanted = _date_text(facts["date"])
        asked = (
            f"On which day of the week does {wanted} fall?",
            f"{wanted} falls on which day of the week?",
            f"Name the day of the week on which {wanted} falls.",
        )
        return f"{asked[say]} {DAY_RULE}"
    given, wanted = _date_text(facts["ref"]), _date_text(_as_parts(_target_date(facts)))
    asked = (
        f"{given} fell on a {facts['ref_day']}. On which day of the week does "
        f"{wanted} fall?",
        f"Given that {given} was a {facts['ref_day']}, what day of the week is "
        f"{wanted}?",
        f"If {given} fell on a {facts['ref_day']}, name the day of the week of "
        f"{wanted}.",
    )
    return f"{asked[say]} {DAY_RULE}"


def _as_parts(when: date) -> tuple:
    return (when.year, when.month, when.day)


def _question_text(facts: dict) -> str:
    if facts["kind"] == "angle":
        return _angle_question(facts)
    if facts["kind"] == "clock":
        return _clock_question(facts)
    return _day_question(facts)


# --- traces ---------------------------------------------------------------


def _angle_lines(facts: dict, style: str) -> list:
    hour, minute = facts["hour"], facts["minute"]
    shown = _dial(hour, minute)
    on_dial = hour % 12
    apart = abs(_lead(hour, minute)) % 360
    smaller = min(apart, 360 - apart)
    if style == "formula":
        minute_at = 6 * minute
        hour_at = Fraction(30 * on_dial) + Fraction(minute, 2)
        return [
            "Measure both hands clockwise from the 12. The minute hand moves "
            "6 degrees a minute and the hour hand 0.5 degrees a minute.",
            f"At {shown} the minute hand is at 6 x {minute} = {minute_at} degrees.",
            f"The hour hand is at 30 x {on_dial} + 0.5 x {minute} = "
            f"{_degrees(hour_at)} degrees.",
            f"The gap is {_degrees(abs(Fraction(minute_at) - hour_at))} degrees, "
            f"and the two angles round the dial are {_degrees(apart)} and "
            f"{_degrees(360 - apart)}.",
            f"The smaller of those is {_degrees(smaller)} degrees.",
        ]
    gap = 30 * on_dial
    gained = Fraction(11, 2) * minute
    lead = gained - gap
    if lead >= 0:
        standing = (
            f"{_degrees(gained)} - {gap} = {_degrees(lead)}, so the minute hand "
            f"is now {_degrees(lead)} degrees ahead of the hour hand."
        )
    else:
        standing = (
            f"{_degrees(gained)} - {gap} = {_degrees(lead)}, so the minute hand "
            f"is still {_degrees(-lead)} degrees behind the hour hand."
        )
    return [
        f"At {on_dial} o'clock exactly, the minute hand is on the 12 and the "
        f"hour hand is {on_dial} x 30 = {gap} degrees ahead of it.",
        f"The minute hand gains 5.5 degrees on the hour hand every minute, so "
        f"in {minute} minutes it gains 5.5 x {minute} = {_degrees(gained)} degrees.",
        standing,
        f"Round the dial that leaves {_degrees(apart)} one way and "
        f"{_degrees(360 - apart)} the other, and the smaller is "
        f"{_degrees(smaller)} degrees.",
    ]


def _clock_lines(facts: dict, style: str) -> list:
    true_total, shown_total = _true_minutes(facts), _shown_minutes(facts)
    period = _period(facts)
    own = period + facts["sign"] * facts["rate"]
    opening = _hhmm(_set_at(facts))
    unit = "day" if facts["per"] == "day" else "hour"
    drift = facts["rate"] * facts["periods"]
    fast = "fast" if facts["sign"] > 0 else "slow"
    if facts["ask"] == "true":
        reading = _hhmm(_shown_moment(facts))
        if style == "formula":
            return [
                f"The clock was right at {opening} and now reads {reading}, so "
                f"it has put {shown_total} minutes of its own on the dial.",
                f"The clock covers {own} of its own minutes in every {period} "
                f"true minutes, that is {own} minutes an {unit}.",
                f"{shown_total} / {own} = {facts['periods']}, so "
                f"{_span_text(facts)} of true time have passed, which is "
                f"{true_total} true minutes.",
                f"{true_total} minutes after {opening} the correct time is "
                f"{_hhmm(_true_moment(facts))}.",
            ]
        return [
            f"The clock was set right at {opening} and reads {reading}, which "
            f"is {shown_total} minutes further on by its own dial.",
            f"Every true {unit} puts only {own} minutes on this clock, not "
            f"{period}.",
            f"So {shown_total} minutes on the dial mean {shown_total} / {own} "
            f"= {facts['periods']} true {unit}s.",
            f"{_span_text(facts).capitalize()} after {opening}, the correct "
            f"time is {_hhmm(_true_moment(facts))}.",
        ]
    moment = _true_moment(facts)
    true_text = f"{_hhmm(moment)} on {_date_text((moment.year, moment.month, moment.day))}"
    if style == "formula":
        return [
            f"From {opening} on {_date_text(facts['set'])} to {true_text} is "
            f"{true_total} true minutes, that is {_span_text(facts)}.",
            f"A clock that {_rate_text(facts)} covers {own} of its own minutes "
            f"in every {period} true minutes.",
            f"{facts['periods']} x {own} = {shown_total} minutes on the dial, "
            f"against {true_total} true minutes, so the clock is {drift} "
            f"minutes {fast}.",
            f"The correct time then is {_hhmm(moment)}, and a clock {drift} "
            f"minutes {fast} of that reads {_hhmm(_shown_moment(facts))}.",
        ]
    return [
        f"True time runs on {_span_text(facts)} from {opening} on "
        f"{_date_text(facts['set'])}, when the clock was right, to {true_text}.",
        f"The clock {_rate_text(facts)}, so over {_span_text(facts)} it is "
        f"{facts['periods']} x {facts['rate']} = {drift} minutes {fast}.",
        f"Put {drift} minutes {fast} against the correct time "
        f"{_hhmm(moment)}: the clock reads {_hhmm(_shown_moment(facts))}.",
    ]


def _absolute_day_lines(facts: dict, style: str) -> list:
    year, month, day = facts["date"]
    parts = _odd_parts(year, month, day)
    months_text = " + ".join(
        str(_days_in(year, each)) for each in range(1, month)
    )
    if style == "formula":
        lines = [
            "Count odd days: the days left over once whole weeks are taken out "
            "of each stretch of the calendar. 0 odd days is a Sunday, 1 is a "
            "Monday, and so on.",
            f"Up to the end of {parts['cycle_years']}: {parts['cycles']} whole "
            f"400-year cycles, and a 400-year cycle leaves 0 odd days.",
        ]
        if parts["centuries"]:
            left = parts["century_odd"]
            lines.append(
                f"{parts['century_start']} to {parts['century_end']}: "
                f"{parts['centuries']} complete centuries at 5 odd days each, "
                f"so {_weeks(5 * parts['centuries'])}, leaving {left} odd "
                f"day{'' if left == 1 else 's'}."
            )
        if parts["extra"]:
            lines.append(
                f"{parts['century_end'] + 1} to {year - 1}: "
                f"{_plural(parts['extra'], 'year')} holding "
                f"{_plural(parts['leaps'], 'leap year')}, so {parts['extra']} + "
                f"{parts['leaps']} = {parts['plain_days']} days, and "
                f"{_weeks(parts['plain_days'])}."
            )
        if month > 1:
            lines.append(
                f"{MONTHS[0]} to {MONTHS[month - 2]} {year}: {months_text} = "
                f"{parts['month_days']} days, and {_weeks(parts['month_days'])}."
            )
        lines.append(f"{day} days into {MONTHS[month - 1]}: {_weeks(day)}.")
        pieces = [parts["century_odd"]]
        if parts["extra"]:
            pieces.append(parts["plain_days"] % 7)
        if month > 1:
            pieces.append(parts["month_days"] % 7)
        pieces.append(day % 7)
        chain = " + ".join(str(piece) for piece in pieces)
        if sum(pieces) == parts["total"]:
            lines.append(f"Odd days in all: {chain} = {parts['total']}.")
        else:
            lines.append(
                f"Odd days in all: {chain} = {sum(pieces)}, and "
                f"{_weeks(sum(pieces))}, so {parts['total']} odd days."
            )
        lines.append(
            f"Counting 0 as Sunday, {parts['total']} is a {DAYS[parts['total']]}."
        )
        return lines
    running = parts["century_odd"]
    lines = [
        "Work in odd days, the remainder after whole weeks, counting 0 as "
        "Sunday.",
        f"The {parts['cycle_years']} years to the end of {parts['cycle_years']} "
        f"are whole 400-year cycles, which leave no odd day.",
    ]
    if parts["centuries"]:
        lines.append(
            f"Each complete century leaves 5 odd days, so the "
            f"{parts['centuries']} centuries from {parts['century_start']} to "
            f"{parts['century_end']} leave {5 * parts['centuries']}, that is "
            f"{parts['century_odd']} after whole weeks; running total {running}."
        )
    if parts["extra"]:
        running = (running + parts["plain_days"]) % 7
        lines.append(
            f"Then {parts['century_end'] + 1} to {year - 1} is "
            f"{_plural(parts['extra'], 'year')} with "
            f"{_plural(parts['leaps'], 'leap day')} among them, so "
            f"{_plural(parts['plain_days'], 'day')}, that is "
            f"{parts['plain_days'] % 7} after whole weeks; running total "
            f"{running}."
        )
    if month > 1:
        running = (running + parts["month_days"]) % 7
        lines.append(
            f"The months {MONTHS[0]} to {MONTHS[month - 2]} of {year} hold "
            f"{parts['month_days']} days, that is {parts['month_days'] % 7} "
            f"after whole weeks; running total {running}."
        )
    running = (running + day) % 7
    lines.append(
        f"The {day} days from the 1st to the {ordinal(day)} of "
        f"{MONTHS[month - 1]} add "
        f"{day % 7} more; running total {running}."
    )
    lines.append(
        f"Counting on from Sunday as 0, {parts['total']} is a "
        f"{DAYS[parts['total']]}."
    )
    return lines


def _shifted_day_lines(facts: dict, style: str) -> list:
    span = _span_days(facts)
    odd = span % 7
    given = _date_text(facts["ref"])
    wanted = _date_text(_as_parts(_target_date(facts)))
    start = DAYS.index(facts["ref_day"])
    stepped = [DAYS[(start + step) % 7] for step in range(1, odd + 1)]
    if facts["shift"]["unit"] == "years":
        leaps = _leap_days(facts)
        years = facts["shift"]["n"]
        reason = (
            f"From {given} to {wanted} is {_plural(years, 'year')}, and the "
            f"span takes in {_plural(leaps, 'leap day')} (29 February), so it "
            f"is 365 x {years} + {leaps} = {span} days."
        )
    else:
        reason = f"From {given} to {wanted} is {facts['shift']['n']} days."
    if style == "formula":
        lines = [
            "Only the odd days of the span matter: whole weeks land on the "
            "same day of the week.",
            reason,
            f"{_weeks(span)}, so the span carries {odd} odd days.",
        ]
        if odd:
            lines.append(
                f"{odd} day{'' if odd == 1 else 's'} on from "
                f"{facts['ref_day']} is {stepped[-1]}."
            )
        else:
            lines.append(
                f"With no odd days the day of the week does not move, so it "
                f"stays {facts['ref_day']}."
            )
        return lines
    lines = [
        "A common year is 365 days, which is 52 weeks and 1 day over, so it "
        "carries 1 odd day; a leap year carries 2.",
        reason,
        f"Taking out {span // 7} whole weeks from {span} days leaves {odd} "
        f"day{'' if odd == 1 else 's'} over.",
    ]
    if odd:
        lines.append(
            f"Stepping on from {facts['ref_day']}: {', '.join(stepped)}."
        )
    else:
        lines.append(f"Nothing is left over, so the day stays {facts['ref_day']}.")
    return lines


def _leap_days(facts: dict) -> int:
    """How many 29 Februaries fall after the reference date, up to the target."""
    start, finish = date(*facts["ref"]), _target_date(facts)
    return sum(
        1
        for year in range(start.year, finish.year + 1)
        if _leap(year) and start < date(year, 2, 29) <= finish
    )


def _closing(facts: dict, answer: str) -> str:
    kind = facts["kind"]
    if kind == "angle":
        return (
            f"At {_dial(facts['hour'], facts['minute'])} the hands are {answer} "
            f"degrees apart."
        )
    if kind == "clock":
        if facts["ask"] == "true":
            return f"The correct time is {answer}."
        return f"The clock shows {answer}."
    wanted = (
        _date_text(facts["date"])
        if "ref" not in facts
        else _date_text(_as_parts(_target_date(facts)))
    )
    return f"{wanted} is a {answer}."


@register
class ClockCalendar(Generator):
    name = "clock_calendar"
    levels = range(1, 7)
    styles = ("formula", "stepwise")

    def solve(self, facts: dict) -> set[str]:
        return {_answer(facts)}

    def _prompt(self, facts: dict) -> str:
        return _question_text(facts)

    def _trace(self, facts: dict, style: str) -> str:
        kind = facts["kind"]
        if kind == "angle":
            lines = _angle_lines(facts, style)
        elif kind == "clock":
            lines = _clock_lines(facts, style)
        elif "ref" in facts:
            lines = _shifted_day_lines(facts, style)
        else:
            lines = _absolute_day_lines(facts, style)
        answer = _answer(facts)
        return "\n".join(lines + [_closing(facts, answer), f"ANSWER: {answer}"])

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        kinds = ("angle", "day") if level == 1 else ("angle", "day", "clock")
        kind = rng.choice(kinds)
        if kind == "angle":
            return self._draw_angle(rng, level)
        if kind == "clock":
            return self._draw_clock(rng, level)
        return self._draw_day(rng, level)

    def _draw_angle(self, rng: random.Random, level: int) -> dict | None:
        step = ANGLE_STEPS[level]
        facts = {
            "kind": "angle",
            "hour": rng.randint(1, 12),
            "minute": rng.randrange(0, 60, step),
            "say": rng.randrange(PHRASINGS),
        }
        if _smaller_angle(facts["hour"], facts["minute"]) == 0:
            return None  # the hands coincide: no angle worth asking about
        return facts

    def _draw_clock(self, rng: random.Random, level: int) -> dict | None:
        per = "day" if level < 4 else rng.choice(("day", "hour"))
        low, high = CLOCK_RATES[level]
        rate = rng.randint(low, high)
        ask = "shown"
        if level >= 5 and per == "hour" and rng.random() < 0.5:
            ask = "true"
        periods = rng.randint(2, 6) if per == "day" else rng.randint(2, 12)
        facts = {
            "kind": "clock",
            "who": rng.choice(NAMES),
            "rate": rate,
            "per": per,
            "sign": rng.choice((1, -1)),
            "set": [
                rng.randint(2000, 2025),
                rng.randint(1, 12),
                rng.randint(1, 28),
                rng.randint(0, 11),
                rng.choice((0, 15, 30, 45)),
            ],
            "periods": periods,
            "ask": ask,
            "say": rng.randrange(PHRASINGS),
        }
        if ask == "true":
            # The reading is given without a date, so it must stay inside the
            # day the clock was set, and the true time must too.
            if _shown_minutes(facts) >= 1440 or _true_minutes(facts) >= 1440:
                return None
            if _shown_moment(facts).date() != _set_at(facts).date():
                return None
            if _true_moment(facts).date() != _set_at(facts).date():
                return None
        if _shown_minutes(facts) == _true_minutes(facts):
            return None
        return facts

    def _draw_day(self, rng: random.Random, level: int) -> dict | None:
        shape = rng.choice(DAY_SHAPES[level])
        if shape == "absolute":
            low, high = DAY_YEARS[level]
            year = rng.randint(low, high)
            month = rng.randint(1, 12)
            return {
                "kind": "day",
                "date": [year, month, rng.randint(1, _days_in(year, month))],
                "say": rng.randrange(PHRASINGS),
            }
        low, high = DAY_SHIFT[level]
        year = rng.randint(1900, 2020)
        month = rng.randint(1, 12)
        ref = [year, month, rng.randint(1, 28)]
        facts = {
            "kind": "day",
            "ref": ref,
            "ref_day": DAYS[(date(*ref).weekday() + 1) % 7],
            "shift": {"unit": shape, "n": rng.randint(low, high)},
            "say": rng.randrange(PHRASINGS),
        }
        if shape == "years" and _leap_days(facts) == 0:
            return None  # the point of a year span is the leap days inside it
        return facts
