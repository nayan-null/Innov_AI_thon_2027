"""Hand-computed items for `scheduling` and `blood_relations`.

Each `facts` here was written out by hand and solved on paper, so these tests
fail if the English of a clue stops matching the check behind it, which the
contract test cannot see: it only compares the family with itself.
"""

from puzzles.core import FAMILIES
import puzzles.families  # noqa: F401  -- importing registers every family

# Monday to Thursday, one talk a day at most, three speakers.
#   Asha is Thursday. Meera is the day before Rahul and is not Monday, so Meera
#   is Tuesday or Wednesday; Wednesday would put Rahul on Thursday, which is
#   Asha's. So Meera is Tuesday and Rahul is Wednesday.
ONE_ATTRIBUTE = {
    "scenario": 0,
    "calendar": "week",
    "days": 4,
    "sessions": 1,
    "people": ["Meera", "Rahul", "Asha"],
    "clues": [
        {"type": "on_day", "a": "Asha", "d": 3, "say": 0},
        {"type": "gap", "a": "Meera", "b": "Rahul", "k": 1, "say": 0},
        {"type": "not_day", "a": "Meera", "d": 0, "say": 1},
    ],
    "question": {"type": "day_of", "who": "Rahul"},
}

# Monday and Tuesday, each with a morning and an afternoon session.
#   Asha is Tuesday morning. Meera speaks in a morning and on the same day as
#   Rahul but before him, so Rahul has the afternoon of Meera's day; Meera
#   cannot be Tuesday morning, so Meera is Monday morning, Rahul Monday
#   afternoon, and Vikram is left with Tuesday afternoon.
TWO_ATTRIBUTES = {
    "scenario": 1,
    "calendar": "numbered",
    "days": 2,
    "sessions": 2,
    "people": ["Meera", "Rahul", "Asha", "Vikram"],
    "clues": [
        {"type": "session", "a": "Meera", "s": 0, "say": 0},
        {"type": "before", "a": "Meera", "b": "Rahul", "say": 0},
        {"type": "same_day", "a": "Meera", "b": "Rahul", "say": 0},
        {"type": "on_day", "a": "Asha", "d": 1, "say": 0},
        {"type": "session", "a": "Asha", "s": 0, "say": 1},
    ],
    "question": {"type": "who_at", "d": 1, "s": 1},
}

# Meera is Rahul's mother; Asha is Rahul's sister, so Meera is Asha's mother
# too; Vikram married Asha, so Vikram is Meera's son-in-law. "Husband" is what
# makes him a son and not a daughter in law.
SON_IN_LAW = {
    "people": ["Meera", "Rahul", "Asha", "Vikram"],
    "links": [
        {"a": "Meera", "b": "Rahul", "rel": "mother", "say": 0},
        {"a": "Asha", "b": "Rahul", "rel": "sister", "say": 0},
        {"a": "Vikram", "b": "Asha", "rel": "husband", "say": 0},
    ],
    "question": {"x": "Vikram", "y": "Meera", "say": 0},
}

# Kabir's father and Meera's mother are brother and sister, so the two of them
# are cousins -- a word that needs no gender, which is why it is still the one
# answer although no clue says what Meera is.
COUSIN = {
    "people": ["Rahul", "Asha", "Kabir", "Meera"],
    "links": [
        {"a": "Rahul", "b": "Asha", "rel": "brother", "say": 0},
        {"a": "Kabir", "b": "Rahul", "rel": "son", "say": 0},
        {"a": "Meera", "b": "Asha", "rel": "child", "say": 0},
    ],
    "question": {"x": "Meera", "y": "Kabir", "say": 0},
}


def test_scheduling_over_days_alone():
    family = FAMILIES["scheduling"]
    assert family.solve(ONE_ATTRIBUTE) == {"Wednesday"}


def test_scheduling_prompt_says_what_the_checks_test():
    family = FAMILIES["scheduling"]
    assert family._prompt(ONE_ATTRIBUTE) == (
        "3 friends (Meera, Rahul, Asha) give talks at a conference over 4 days: "
        "Monday, Tuesday, Wednesday and Thursday, in that order. Each of them "
        "speaks on a different one of these 4 days.\n"
        "1. Asha speaks on Thursday.\n"
        "2. Meera's talk is on the day before Rahul's.\n"
        "3. Meera's talk is not on Monday.\n"
        "On which day is Rahul's talk? Answer with the day only."
    )


def test_scheduling_over_days_and_sessions():
    family = FAMILIES["scheduling"]
    assert family.solve(TWO_ATTRIBUTES) == {"Vikram"}


def test_scheduling_two_attribute_prompt():
    family = FAMILIES["scheduling"]
    assert family._prompt(TWO_ATTRIBUTES) == (
        "4 friends (Meera, Rahul, Asha, Vikram) are interviewed for one job over "
        "2 days: day 1 and day 2, in that order. Each day has a morning session "
        "and an afternoon session, the morning first, and each of them is "
        "interviewed in a different one of these 4 sessions.\n"
        "1. Meera is interviewed in the morning.\n"
        "2. Meera is interviewed before Rahul.\n"
        "3. Meera and Rahul are interviewed on the same day.\n"
        "4. Asha is interviewed on day 2.\n"
        "5. Asha's interview is in the morning.\n"
        "Who is interviewed on day 2 afternoon? Answer with the name only."
    )


def test_scheduling_traces_reach_the_hand_answer():
    family = FAMILIES["scheduling"]
    for facts, answer in ((ONE_ATTRIBUTE, "Wednesday"), (TWO_ATTRIBUTES, "Vikram")):
        for style in family.styles:
            assert family._trace(facts, style).endswith(f"\nANSWER: {answer}")


def test_blood_relations_son_in_law():
    family = FAMILIES["blood_relations"]
    assert family.solve(SON_IN_LAW) == {"son-in-law"}


def test_blood_relations_prompt_says_what_the_search_uses():
    family = FAMILIES["blood_relations"]
    assert family._prompt(SON_IN_LAW) == (
        "Meera, Rahul, Asha and Vikram belong to one family.\n"
        "1. Meera is the mother of Rahul.\n"
        "2. Asha is the sister of Rahul.\n"
        "3. Vikram is the husband of Asha.\n"
        "In this family each marriage is between a man and a woman, a parent's "
        "husband or wife counts as a parent too, and any two people with a "
        "parent in common are brother and sister.\n"
        "How is Vikram related to Meera? Answer with the relation word only."
    )


def _reworded(**rels) -> dict:
    links = [dict(link) for link in SON_IN_LAW["links"]]
    for index, rel in rels.items():
        links[int(index)]["rel"] = rel
    return dict(SON_IN_LAW, links=links)


def test_blood_relations_reads_a_gender_off_the_marriage():
    """"Spouse" still leaves one answer: Asha is a sister, so Vikram is a man.

    This is the only thing that makes the higher levels, where the asked
    person's own links name no gender, solvable at all.
    """
    family = FAMILIES["blood_relations"]
    assert family.solve(_reworded(**{"2": "spouse"})) == {"son-in-law"}


def test_blood_relations_with_no_gender_anywhere_two_words_fit():
    """With Asha a sibling and Vikram a spouse, nothing says which is which."""
    family = FAMILIES["blood_relations"]
    facts = _reworded(**{"1": "sibling", "2": "spouse"})
    assert family.solve(facts) == {"son-in-law", "daughter-in-law"}


def test_blood_relations_cousin_needs_no_gender():
    family = FAMILIES["blood_relations"]
    assert family.solve(COUSIN) == {"cousin"}


def test_blood_relations_traces_reach_the_hand_answer():
    family = FAMILIES["blood_relations"]
    for facts, answer in ((SON_IN_LAW, "son-in-law"), (COUSIN, "cousin")):
        for style in family.styles:
            assert family._trace(facts, style).endswith(f"\nANSWER: {answer}")
