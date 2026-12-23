"""Brute-force solving, and a separate tracer that reasons the way a person does.

`all_solutions` searches; it is the independent check that a puzzle has exactly
one answer. `explain` never searches: it filters one clue at a time and writes
down each step, so a trace shows deduction rather than enumeration.
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from puzzles.core import NeedsSplit, and_list, or_list

__all__ = [
    "Clue", "NeedsSplit", "all_solutions", "answered_by_one_clue", "deduce", "explain",
]

STYLES = ("elimination", "cases")
MAX_CLUE_VARS = 3


@dataclass(frozen=True)
class Clue:
    """One statement. `text` is a noun phrase: "clue 3 (Meera is taller than Rahul)".

    `short` is how the same clue is named the second time a trace uses it, such
    as "clue 3": repeating the whole wording four times costs tokens a trace
    cannot spare. It falls back to `text`.
    """

    text: str
    vars: tuple[str, ...]
    check: Callable[..., bool]
    short: str = ""

    def named(self, again: bool) -> str:
        return (self.short or self.text) if again else self.text


@dataclass(frozen=True)
class _Step:
    """One change to the domains, with the sentence that reports it."""

    sentence: str
    var: str
    clue: Clue | None
    emptied: bool


def all_solutions(
    domains: dict[str, list],
    clues: list[Clue],
    distinct: list[tuple[str, ...]],
    *,
    limit: int | None = None,
) -> list[dict]:
    """Every assignment satisfying `clues`, with each `distinct` group all different.

    `limit` stops the search once that many have been found, which is all a
    uniqueness check needs.
    """
    names = list(domains)
    index = {name: position for position, name in enumerate(names)}
    _checked(clues, index)
    groups = [tuple(group) for group in distinct]
    work = {name: list(values) for name, values in domains.items()}
    if not _prefilter(work, clues, _peers(work, index, groups)):
        return []
    # Searching the smallest domains first prunes hardest; answers keep the
    # caller's variable order.
    order = sorted(names, key=lambda name: (len(work[name]), index[name]))
    place = {name: position for position, name in enumerate(order)}
    triggered: list[list[Clue]] = [[] for _ in order]
    for clue in clues:
        triggered[max(place[name] for name in clue.vars)].append(clue)
    earlier = _earlier_peers(order, place, groups)
    found: list[dict] = []
    assigned: list[Any] = [None] * len(order)

    def walk(position: int) -> bool:
        if position == len(order):
            found.append({name: assigned[place[name]] for name in names})
            return len(found) == limit
        for value in work[order[position]]:
            if any(assigned[other] == value for other in earlier[position]):
                continue
            assigned[position] = value
            if all(
                clue.check(*[assigned[place[name]] for name in clue.vars])
                for clue in triggered[position]
            ):
                if walk(position + 1):
                    assigned[position] = None
                    return True
        assigned[position] = None
        return False

    walk(0)
    return found


# Above this many variables an exact check of every single clue costs more than
# the puzzles it saves; the structural checks in the families cover the rest.
EXACT_GIVEAWAY_MAX = 6


def answered_by_one_clue(domains, clues, distinct, answer_of) -> bool:
    """True if any clue, with the all-different rule alone, already fixes the answer.

    `answer_of` reads the answer out of one assignment. Cheap only for small
    domains: a single clue prunes almost nothing, so this is close to a full
    enumeration.
    """
    for clue in clues:
        found = all_solutions(domains, [clue], distinct)
        if len({answer_of(assignment) for assignment in found}) == 1:
            return True
    return False


def explain(
    domains: dict[str, list],
    clues: list[Clue],
    distinct: list[tuple[str, ...]],
    style: str,
    *,
    label: Callable[[Any], str] = str,
) -> list[str]:
    """The deduction, one sentence per step. See `deduce` for the assignment too."""
    return deduce(domains, clues, distinct, style, label=label)[0]


def deduce(
    domains: dict[str, list],
    clues: list[Clue],
    distinct: list[tuple[str, ...]],
    style: str,
    *,
    label: Callable[[Any], str] = str,
) -> tuple[list[str], dict]:
    """Filter to the one solution, returning the sentences and the assignment.

    `label` words a value for prose: `ordinal` turns 3 into "3rd". Raises
    `NeedsSplit` when the puzzle cannot be talked through this way.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {STYLES}")
    work = {name: list(values) for name, values in domains.items()}
    index = {name: position for position, name in enumerate(work)}
    _checked(clues, index)
    groups = [tuple(group) for group in distinct]
    peers = _peers(work, index, groups)
    cited: set[str] = set()
    sentences: list[str] = []
    filtered = False
    while True:
        while (step := _one_step(work, clues, groups, peers, style, label, cited)) is not None:
            sentences.append(step.sentence)
            filtered = True
            if step.emptied:
                raise ValueError(f"the clues leave nothing for {step.var}")
        if all(len(values) == 1 for values in work.values()):
            return sentences, {name: values[0] for name, values in work.items()}
        if not filtered:
            raise NeedsSplit("the deduction would have to open with a split")
        sentences.extend(_split(work, clues, groups, peers, index, style, label, cited))


def _checked(clues: list[Clue], index: dict[str, int]) -> None:
    for clue in clues:
        if not clue.vars:
            raise ValueError(f"{clue.text} names no variable")
        if len(clue.vars) > MAX_CLUE_VARS:
            raise ValueError(f"{clue.text} names more than {MAX_CLUE_VARS} variables")
        if len(set(clue.vars)) != len(clue.vars):
            raise ValueError(f"{clue.text} names a variable twice")
        for name in clue.vars:
            if name not in index:
                raise KeyError(name)


def _earlier_peers(order, index, distinct) -> list[list[int]]:
    """For each position, the earlier positions that must hold a different value."""
    out: list[list[int]] = [[] for _ in order]
    for group in distinct:
        members = sorted(index[name] for name in group)
        if len(set(members)) != len(members):
            raise ValueError("a distinct group names a variable twice")
        for position, member in enumerate(members):
            out[member].extend(members[:position])
    return [sorted(set(positions)) for positions in out]


def _peers(work, index, groups) -> dict[str, list[str]]:
    """For each variable, the variables that must differ from it, in a fixed order."""
    out: dict[str, list[str]] = {name: [] for name in work}
    for group in groups:
        for name in group:
            if name not in index:
                raise KeyError(name)
            out[name].extend(other for other in group if other != name)
    return {name: sorted(set(others), key=index.get) for name, others in out.items()}


def _supported(clue: Clue, position: int, value, work, peers) -> bool:
    """Can `value` still satisfy `clue`, given what the other variables may be?"""
    others = [name for spot, name in enumerate(clue.vars) if spot != position]
    for combination in itertools.product(*(work[name] for name in others)):
        values = list(combination)
        values.insert(position, value)
        if _differ(clue.vars, values, peers) and clue.check(*values):
            return True
    return False


def _differ(names, values, peers) -> bool:
    for position, name in enumerate(names):
        for earlier in range(position):
            if values[position] == values[earlier] and names[earlier] in peers[name]:
                return False
    return True


def _prefilter(work, clues, peers) -> bool:
    """Shrink the domains by arc consistency; False if one of them empties.

    Sound: a value with no support cannot appear in any solution. This is the
    silent half of what `explain` narrates, and it is what keeps a uniqueness
    check over eight people cheap.
    """
    changed = True
    while changed:
        changed = False
        for clue in clues:
            for position, name in enumerate(clue.vars):
                values = work[name]
                keep = [v for v in values if _supported(clue, position, v, work, peers)]
                if len(keep) != len(values):
                    work[name] = keep
                    if not keep:
                        return False
                    changed = True
        for name, values in list(work.items()):
            if len(values) != 1:
                continue
            for other in peers[name]:
                if values[0] in work[other]:
                    work[other] = [v for v in work[other] if v != values[0]]
                    if not work[other]:
                        return False
                    changed = True
    return True


def _clue_cut(clue, work, peers):
    """What applying `clue` to every one of its variables would remove."""
    cut = []
    for position, name in enumerate(clue.vars):
        values = work[name]
        keep = [v for v in values if _supported(clue, position, v, work, peers)]
        if len(keep) != len(values):
            cut.append((name, keep, [v for v in values if v not in keep]))
    return cut


def _one_step(work, clues, groups, peers, style, label, cited) -> _Step | None:
    """Make the most telling single move, or return None when nothing moves.

    A move is one whole clue, applied to all of its variables at once: that is
    how a person reads a clue, and it keeps the write-up short. Moves that
    settle someone, or that show the puzzle breaking, come first.
    """
    best = None
    for position, clue in enumerate(clues):
        cut = _clue_cut(clue, work, peers)
        if not cut:
            continue
        empties = any(not keep for _, keep, _ in cut)
        settles = any(len(keep) == 1 for _, keep, _ in cut)
        removed = sum(len(gone) for _, _, gone in cut)
        rank = (empties, settles, removed, -position)
        if best is None or rank > best[0]:
            best = (rank, clue, cut)
    if best is not None and (best[0][0] or best[0][1]):
        return _apply_clue(work, best[1], best[2], style, label, cited)
    taken = _taken_step(work, peers, style, label)
    if taken is not None:
        return taken
    only = _only_step(work, groups, style, label)
    if only is not None:
        return only
    if best is not None:
        return _apply_clue(work, best[1], best[2], style, label, cited)
    return None


def _apply_clue(work, clue, cut, style, label, cited) -> _Step:
    for name, keep, _ in cut:
        work[name] = keep
    emptied = next((name for name, keep, _ in cut if not keep), None)
    again = clue.text in cited
    cited.add(clue.text)
    return _Step(
        sentence=_clue_sentence(clue, cut, style, label, again),
        var=emptied or cut[0][0],
        clue=clue,
        emptied=emptied is not None,
    )


def _taken_step(work, peers, style, label) -> _Step | None:
    """Everyone already placed takes their value away from the rest, in one move.

    One move, not one per placed person: eight separate sentences saying that
    nobody else can be 6th tell the reader nothing the first one did not.
    """
    placed: list[tuple[str, Any]] = []
    losing: dict[str, list] = {}
    for name, values in work.items():
        if len(values) != 1:
            continue
        value = values[0]
        hit = [other for other in peers[name] if value in work[other]]
        if not hit:
            continue
        placed.append((name, value))
        for other in hit:
            losing.setdefault(other, []).append(value)
    if not placed:
        return None
    affected = []
    for other, gone in losing.items():
        was = work[other]
        work[other] = [v for v in was if v not in gone]
        affected.append((other, work[other], [v for v in was if v in gone]))
    # Prefer to blame a variable the case did not fix: "Rohan cannot be seat 2,
    # then Rohan has no place left" reads as though it contradicts itself.
    fixed = {name for name, _ in placed}
    gone = [other for other, keep, _ in affected if not keep]
    emptied = next((other for other in gone if other not in fixed), None) or next(iter(gone), None)
    return _Step(
        sentence=_taken_sentence(placed, affected, style, label),
        var=emptied or placed[0][0],
        clue=None,
        emptied=emptied is not None,
    )


def _only_step(work, groups, style, label) -> _Step | None:
    """A value that only one member of a group can still hold belongs to them.

    This holds only where the group's members must use up every value between
    them, as n people do over n seats. Given more values than members -- people
    over days, say -- a value only one member can hold may simply go unused, and
    "only Asha can take Tuesday" would not make it Asha's.
    """
    for group in groups:
        members = [name for name in group if name in work]
        choices = dict.fromkeys(v for name in members for v in work[name])
        if len(choices) != len(members):
            continue
        for value in choices:
            owners = [name for name in members if value in work[name]]
            if len(owners) == 1 and len(work[owners[0]]) > 1:
                work[owners[0]] = [value]
                return _Step(
                    sentence=_only_sentence(owners[0], value, style, label),
                    var=owners[0],
                    clue=None,
                    emptied=False,
                )
    return None


def _split(work, clues, groups, peers, index, style, label, cited) -> list[str]:
    """Try each value of the most constrained variable; keep the one that survives."""
    name = min(
        (n for n in work if len(work[n]) > 1),
        key=lambda n: (len(work[n]), index[n]),
    )
    outcomes = []
    for value in work[name]:
        branch = {n: ([value] if n == name else list(values)) for n, values in work.items()}
        broken = _run(branch, clues, groups, peers, style, label, set(cited))
        if broken is None and any(len(values) != 1 for values in branch.values()):
            raise NeedsSplit(f"the case {name} = {label(value)} needs a split of its own")
        outcomes.append((value, broken))
    survivors = [value for value, broken in outcomes if broken is None]
    if len(survivors) != 1:
        raise ValueError(f"{len(survivors)} cases survive for {name}; the puzzle is not unique")
    # Numbered as they are told, so the reader never meets a case 1 that was
    # never stated.
    sentences = []
    case = 0
    for value, broken in outcomes:
        if broken is None:
            continue
        case += 1
        again = broken.clue is not None and broken.clue.text in cited
        if broken.clue is not None:
            cited.add(broken.clue.text)
        sentences.append(_failed_sentence(name, value, case, broken, style, label, again))
    # Only the value is adopted, not the branch's domains: the rest of the
    # deduction is narrated by the caller's loop, where the reader can see it.
    work[name] = [survivors[0]]
    sentences.append(_kept_sentence(name, survivors[0], case + 1, style, label))
    return sentences


def _run(work, clues, groups, peers, style, label, cited) -> _Step | None:
    """Filter a branch to its end; return the step that emptied a domain, if any."""
    while (step := _one_step(work, clues, groups, peers, style, label, cited)) is not None:
        if step.emptied:
            return step
    return None


def _phrase(values, label) -> str:
    """List values, shortening a run of consecutive numbers to "1st to 4th"."""
    if len(values) > 2 and all(isinstance(value, int) for value in values):
        run = sorted(values)
        if run[-1] - run[0] == len(run) - 1:
            return f"{label(run[0])} to {label(run[-1])}"
    return or_list(map(label, values))


def _clue_sentence(clue, cut, style, label, again=False) -> str:
    parts = []
    for name, keep, gone in cut:
        if not keep:
            parts.append(f"nothing is left for {name}")
        elif style == "elimination":
            if len(keep) == 1 and len(gone) > 3:
                # Listing six places to rule out says less than naming the one left.
                parts.append(f"{name} can only be {label(keep[0])}")
            elif len(keep) == 1:
                parts.append(f"{name} cannot be {_phrase(gone, label)}, which leaves {label(keep[0])}")
            else:
                parts.append(f"{name} cannot be {_phrase(gone, label)}")
        elif len(keep) == 1:
            parts.append(f"{name} is {label(keep[0])}")
        else:
            parts.append(f"{name} must be {_phrase(keep, label)}")
    return f"From {clue.named(again)}, {'; '.join(parts)}."


_MANY = 3


def _taken_sentence(placed, affected, style, label) -> str:
    where = and_list(f"{name} at {label(value)}" for name, value in placed)
    if len(affected) > _MANY and all(len(keep) > 1 for _, keep, _ in affected):
        place = "that place is" if len(placed) == 1 else "those places are"
        return f"With {where} placed, {place} out for the others."
    parts = []
    for other, keep, gone in affected:
        if not keep:
            parts.append(f"nothing is left for {other}")
        elif len(keep) == 1:
            settled = f"{other} can only be" if style == "elimination" else f"{other} is"
            parts.append(f"{settled} {label(keep[0])}")
        elif style == "elimination":
            parts.append(f"{other} cannot be {_phrase(gone, label)}")
        else:
            parts.append(f"{other} must be {_phrase(keep, label)}")
    return f"With {where} placed, {'; '.join(parts)}."


def _only_sentence(name, value, style, label) -> str:
    if style == "elimination":
        return f"Only {name} can be {label(value)}, so {name} is {label(value)}."
    return f"{label(value)} is open to {name} alone, so {name} is {label(value)}."


def _failed_sentence(name, value, case, broken, style, label, again=False) -> str:
    if broken.clue is not None:
        reason = f"that would break {broken.clue.named(again)}"
        short = f"{broken.clue.named(again)} then fails"
    elif broken.var == name:
        reason = "two of them would then need the same place"
        short = "two of them then need the same place"
    else:
        reason = f"then {broken.var} has no place left"
        short = f"{broken.var} is then left with no place"
    if style == "elimination":
        return f"{name} cannot be {label(value)}: {reason}."
    return f"Case {case}, {name} at {label(value)}: {short}."


def _kept_sentence(name, value, case, style, label) -> str:
    if style == "elimination":
        return f"So {name} is {label(value)}."
    return f"Only case {case} survives, so {name} is {label(value)}."
