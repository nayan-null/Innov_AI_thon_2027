"""Extract and normalise answers (Appendix A of the problem statement)."""

import re
from decimal import ROUND_HALF_UP, Decimal, localcontext

# Mirrors the organisers' scorer: any case, optional markdown around the word,
# an optional "final" in front, and a full-width colon. Written to agree with
# their `extract_answer` exactly -- a model that writes "Answer: 7" should not
# score zero because we were stricter than the people marking it.
_ANSWER_LINE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
_NESTED_ANSWER = re.compile(
    r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE
)
_EDGES = " \"'“”‘’*_`~"
_NUMBER = r"-?(?:\d+(?:\.\d+)?|\.\d+)"
_NOT_UNITS = frozenset(
    "am pm january february march april may june july august september october "
    "november december jan feb mar apr jun jul aug sep sept oct nov dec "
    "north south east west ne nw se sw northeast northwest southeast southwest".split()
)
# Units that may be written against the number; "4B" or "12A" are labels, not units.
_ATTACHED_UNITS = frozenset("km cm mm kg mg ml ft hr hrs min mins sec secs".split())
# A whole comma-grouped number (western or Indian), never part of a longer list.
_GROUPED = r"(?<!\d,)\b\d{1,3}(?:(?:,\d{3})+|(?:,\d\d)+,\d{3})(?!,?\d)"
_DAYS = {
    "mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday",
    "thu": "thursday", "thur": "thursday", "thurs": "thursday", "fri": "friday",
    "sat": "saturday", "sun": "sunday",
}
_DIRECTIONS = {
    "n": "north", "s": "south", "e": "east", "w": "west",
    "ne": "north-east", "nw": "north-west", "se": "south-east", "sw": "south-west",
}


def extract_answer(text: str) -> str | None:
    """The answer on the last `ANSWER:` line, or None if there is none.

    `Final Answer:` on its own line before `ANSWER: x` is unwrapped, because the
    `.+` can cross the newline and capture the second marker with it.
    """
    if not text:
        return None
    found = _ANSWER_LINE.findall(text)
    if not found:
        return None
    # A blank answer line captures only spaces, leaving no line at all.
    lines = found[-1].strip().splitlines() or [""]
    answer = lines[0].strip()
    while nested := _NESTED_ANSWER.match(answer):
        answer = nested[1].strip()
    return answer


def normalise(ans: str) -> str:
    """Map an answer to a canonical form, so equal answers compare equal."""
    s = ans.casefold().replace("−", "-")
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = _strip_edges(" ".join(s.split()))
    s = _strip_edges(re.sub(r"^(?:a|an|the) ", "", s))
    s = re.sub(_GROUPED, lambda m: m[0].replace(",", ""), s)
    s = _strip_units(s)

    if s in _DAYS:
        return _DAYS[s]
    if s in _DIRECTIONS:
        return _DIRECTIONS[s]
    if m := re.fullmatch(r"(north|south)[ -]?(east|west)", s):
        return f"{m[1]}-{m[2]}"
    if m := re.fullmatch(r"(\d{1,2}):(\d\d)", s):
        return f"{int(m[1]):02d}:{m[2]}"
    if re.fullmatch(_NUMBER, s):
        return _round(s)
    return s


def _strip_edges(s: str) -> str:
    """Remove surrounding quotes and markdown, and trailing punctuation."""
    while True:
        stripped = s.strip(_EDGES).rstrip(".,;:!?")
        if stripped == s:
            return s
        s = stripped


def _strip_units(s: str) -> str:
    s = re.sub(r"^(-?)(?:[$£€₹¥]|(?:rs\.?|inr)(?![a-z])) ?(?=-?\.?\d)", r"\1", s)
    s = re.sub(r"(?<=\d) ?(?:%|°|km/h|m/s)$", "", s)
    if m := re.fullmatch(rf"({_NUMBER})( ?)([a-z]+)", s):
        number, space, word = m.groups()
        if word not in _NOT_UNITS and (space or word in _ATTACHED_UNITS):
            return number
    return s


def _round(number: str) -> str:
    """Round half-up to 2 decimal places and drop trailing zeros."""
    with localcontext(prec=len(number) + 3):
        value = Decimal(number).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    text = f"{value:f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text
