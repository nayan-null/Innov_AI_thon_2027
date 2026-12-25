"""Hand-computed items for the held-out families `truth_tellers` and `syllogism`.

Each `facts` here was written out by hand and solved on paper, so these tests
fail if the English of a statement stops matching the check behind it, which
the contract test cannot see: it only compares a family with itself. These two
families are never trained on and carry the unseen-generalisation score, so a
wrong item moves the headline number rather than one training row.
"""

from puzzles.core import FAMILIES
import puzzles.families  # noqa: F401  -- importing registers every family

# Meera: "Rahul and Asha are both knights"; Rahul: "Meera is a knave";
# Asha: "Meera and Rahul are both knights". Writing (Meera, Rahul, Asha) for
# who is a knight, all eight readings are:
#   (T,T,T) Rahul's statement calls a knight a knave, so it is false of a knight;
#   (T,T,F) the same; (T,F,T) then Meera's statement is false of a knight;
#   (T,F,F) the same; (F,T,T) Meera is a knave whose statement is true;
#   (F,F,T) and (F,F,F) Rahul is a knave whose statement is true.
#   (F,T,F) stands: Meera's and Asha's statements are both false, as knaves'
#   statements must be, and Rahul's is true.
# So Rahul is the only knight.
ONE_KNIGHT = {
    "people": ["Meera", "Rahul", "Asha"],
    "statements": [
        {"by": "Meera", "type": "both_knights", "x": "Rahul", "y": "Asha", "say": 0},
        {"by": "Rahul", "type": "knave", "x": "Meera", "say": 0},
        {"by": "Asha", "type": "both_knights", "x": "Meera", "y": "Rahul", "say": 0},
    ],
    "question": {"type": "who"},
    "frame": 0,
}

# All cyclists are bakers, and no bakers are sailors. Every cyclist is then a
# baker and so not a sailor, which is B. A is false in every such situation,
# not merely unproven. C fails in the situation with one cyclist who is also a
# baker, one baker who is not, and one sailor.
NO_CYCLISTS_ARE_SAILORS = {
    "categories": [["cyclists", "cyclist"], ["bakers", "baker"], ["sailors", "sailor"]],
    "premises": [
        {"form": "all", "a": 0, "b": 1, "say": 0},
        {"form": "no", "a": 1, "b": 2, "say": 0},
    ],
    "options": [
        {"form": "some", "a": 2, "b": 0, "say": 0},
        {"form": "no", "a": 0, "b": 2, "say": 0},
        {"form": "all", "a": 1, "b": 0, "say": 0},
    ],
}


def test_truth_tellers_reads_the_statements_as_biconditionals():
    family = FAMILIES["truth_tellers"]
    prompt = family._prompt(ONE_KNIGHT)
    assert '1. Meera says, "Rahul and Asha are both knights."' in prompt
    assert '2. Rahul says, "Meera is a knave."' in prompt
    assert '3. Asha says, "Meera and Rahul are both knights."' in prompt
    assert family.solve(ONE_KNIGHT) == {"Rahul"}
    for style in family.styles:
        assert family._trace(ONE_KNIGHT, style).endswith("\nANSWER: Rahul")


def test_syllogism_keeps_only_the_conclusion_true_in_every_situation():
    family = FAMILIES["syllogism"]
    prompt = family._prompt(NO_CYCLISTS_ARE_SAILORS)
    assert "1. All cyclists are bakers." in prompt
    assert "2. No bakers are sailors." in prompt
    assert "A. Some sailors are cyclists." in prompt
    assert "B. No cyclists are sailors." in prompt
    assert "C. All bakers are cyclists." in prompt
    assert family.solve(NO_CYCLISTS_ARE_SAILORS) == {"B"}
    for style in family.styles:
        assert family._trace(NO_CYCLISTS_ARE_SAILORS, style).endswith("\nANSWER: B")


def test_truth_tellers_propagation_never_outruns_the_enumeration():
    """What the write-up settles in one step must hold in every reading left open.

    The trace reasons forward, statement by statement, while `solve` enumerates;
    this checks the two against each other on every statement shape and every
    partial picture of three people, which no single generated puzzle would.
    """
    import itertools

    from puzzles.families import truth_tellers as module

    people = ["Meera", "Rahul", "Asha"]
    shapes = [
        {"by": "Meera", "type": "knave", "x": "Rahul"},
        {"by": "Meera", "type": "both_knights", "x": "Rahul", "y": "Asha"},
        {"by": "Meera", "type": "both_knights", "x": "Asha", "y": "Rahul"},
        {"by": "Meera", "type": "knight_or", "x": "Rahul", "y": "Asha"},
        {"by": "Meera", "type": "knight_or", "x": "Asha", "y": "Rahul"},
        {"by": "Meera", "type": "some_knave"},
        {"by": "Meera", "type": "all_knaves"},
    ]
    readings = [
        dict(zip(people, bits)) for bits in itertools.product((False, True), repeat=3)
    ]
    for shape in shapes:
        for partial in itertools.product((None, True, False), repeat=len(people)):
            known = dict(zip(people, partial))
            open_to = [
                reading
                for reading in readings
                if all(
                    known[who] is None or known[who] == reading[who] for who in people
                )
            ]
            content = {module._content(shape, people, r) for r in open_to}
            state = module._state(shape, people, known)
            if state is not None:
                assert content == {state}, (shape, known, content, state)
            for want in (True, False):
                matching = [
                    reading
                    for reading in open_to
                    if module._content(shape, people, reading) == want
                ]
                for who, value in module._forced(shape, people, known, want):
                    assert all(reading[who] == value for reading in matching), (
                        shape, known, want, who, value,
                    )
