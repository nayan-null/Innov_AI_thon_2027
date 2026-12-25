"""Hand-computed items for `floor_grid` and `age_coin_legs`.

Each `facts` here was written out and solved on paper, so these tests fail if
the English of a clue stops matching the check behind it, or if a line of the
working stops matching the arithmetic that produced the answer. The contract
test cannot see either: it only compares a family with itself.
"""

from puzzles.core import FAMILIES
import puzzles.families  # noqa: F401  -- importing registers every family

# Four flats, floor 1 at the bottom, one pet each.
#   Rahul is floor 1, so the cat is floor 3 and Meera, who keeps it, is too.
#   Asha is then floor 4 and Vikram takes the floor left over, floor 2. The dog
#   is on floor 4, which leaves the parrot and the rabbit for floors 1 and 2,
#   and the rabbit is the higher of those two, so Vikram on floor 2 has it.
PETS = {
    "attr": 0,
    "people": ["Meera", "Rahul", "Asha", "Vikram"],
    "values": ["cat", "dog", "parrot", "rabbit"],
    "clues": [
        {"type": "on_floor", "a": "Rahul", "f": 1, "say": 0},
        {"type": "gap", "a": "cat", "b": "Rahul", "k": 2, "say": 0},
        {"type": "same", "who": "Meera", "v": "cat", "say": 0},
        {"type": "above", "a": "Asha", "b": "Meera", "say": 0},
        {"type": "end", "a": "dog", "top": True, "say": 0},
        {"type": "higher", "a": "rabbit", "b": "parrot", "say": 0},
    ],
    "question": {"type": "attr_of", "who": "Vikram"},
}

# The same block, asked the other way round: who is on floor 2?
PETS_WHO = dict(PETS, question={"type": "who_on", "f": 2})

# 22 heads and 56 legs over hens and goats:
#   h + g = 22 and 2h + 4g = 56, so 2(22 - g) + 4g = 56, 44 + 2g = 56, g = 6,
#   and then h = 16. Sixteen hens have 32 legs, six goats have 24, total 56.
FARMYARD = {
    "scenario": "legs",
    "kinds": [["hens", "hen", 2], ["goats", "goat", 4]],
    "place": "a farmyard",
    "heads": "animals",
    "legs": "legs",
    "say": 0,
    "equations": [
        {"type": "total", "n": 22, "say": 0},
        {"type": "value", "v": 56, "say": 0},
    ],
    "bound": 22,
    "ask": 1,
}

# Ages that look forward:
#   a + r = 44 and a + 4 = 3(r + 4), that is a - 3r = 8. Then 44 - r - 3r = 8,
#   so r = 9 and a = 35. In 4 years Asha is 39 and Rahul is 13, and 3 x 13 = 39.
AGES = {
    "scenario": "ages",
    "people": ["Asha", "Rahul"],
    "say": 0,
    "equations": [
        {"type": "total", "n": 44, "say": 1},
        {"type": "times_in", "a": 0, "b": 1, "k": 3, "n": 4, "say": 0},
    ],
    "bound": 44,
    "ask": 0,
}


def test_floor_grid_reads_the_pet_off_the_block():
    assert FAMILIES["floor_grid"].solve(PETS) == {"rabbit"}


def test_floor_grid_reads_the_name_off_the_same_block():
    assert FAMILIES["floor_grid"].solve(PETS_WHO) == {"Vikram"}


def test_floor_grid_prompt_says_what_the_checks_test():
    assert FAMILIES["floor_grid"]._prompt(PETS) == (
        "4 friends (Meera, Rahul, Asha, Vikram) live in a block of 4 flats, one "
        "flat on each floor, with the floors numbered 1 to 4 from the bottom, so "
        "floor 1 is the bottom floor and floor 4 is the top. Each of them keeps a "
        "different pet: a cat, a dog, a parrot and a rabbit.\n"
        "1. Rahul lives on floor 1.\n"
        "2. The cat's owner lives exactly 2 floors above Rahul.\n"
        "3. Meera keeps the cat.\n"
        "4. Asha lives on the floor directly above Meera.\n"
        "5. The dog's owner lives on the top floor.\n"
        "6. The rabbit's owner lives somewhere above the parrot's owner.\n"
        "Which pet does Vikram keep? Answer with the pet only."
    )


def test_floor_grid_traces_reach_the_hand_answer():
    family = FAMILIES["floor_grid"]
    for facts, answer in ((PETS, "rabbit"), (PETS_WHO, "Vikram")):
        for style in family.styles:
            assert family._trace(facts, style).endswith(f"\nANSWER: {answer}")


def test_age_coin_legs_counts_the_goats():
    assert FAMILIES["age_coin_legs"].solve(FARMYARD) == {"6"}


def test_age_coin_legs_farmyard_prompt_states_the_unit():
    assert FAMILIES["age_coin_legs"]._prompt(FARMYARD) == (
        "A farmyard holds only hens and goats. Hens have 2 legs each and goats "
        "have 4 legs each. There are 22 animals in all. Between them they have "
        "56 legs.\n"
        "How many goats are there? Answer with the number of goats only."
    )


def test_age_coin_legs_works_forward_in_time():
    assert FAMILIES["age_coin_legs"].solve(AGES) == {"35"}


def test_age_coin_legs_ages_prompt_states_the_unit():
    assert FAMILIES["age_coin_legs"]._prompt(AGES) == (
        "Asha and Rahul are 2 friends. The sum of their present ages is 44 "
        "years. In 4 years Asha will be 3 times as old as Rahul.\n"
        "How old is Asha now, in years? Answer with the age in years only."
    )


def test_age_coin_legs_traces_reach_the_hand_answer():
    family = FAMILIES["age_coin_legs"]
    for facts, answer in ((FARMYARD, "6"), (AGES, "35")):
        for style in family.styles:
            assert family._trace(facts, style).endswith(f"\nANSWER: {answer}")


def test_age_coin_legs_working_shows_the_arithmetic_it_used():
    """The trace must contain the substitution a person would write by hand."""
    trace = FAMILIES["age_coin_legs"]._trace(FARMYARD, "substitution")
    assert "h + g = 22" in trace
    assert "2h + 4g = 56" in trace
    assert "2(22 - g) + 4g = 56" in trace
    assert "Check: 16 + 6 = 22 and 2 x 16 + 4 x 6 = 56." in trace
