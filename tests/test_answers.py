import pytest

from evalkit.answers import extract_answer, normalise


@pytest.mark.parametrize("text,want", [
    ("so ANSWER: Leela", "Leela"),
    ("ANSWER: Ravi\nwait\nANSWER: Leela\n", "Leela"),
    ("ANSWER: Ravi\nANSWER:   \n", ""),
    ("no final line", None),
    ("ANSWER: Leela\r\nbecause", "Leela"),
    ("**ANSWER:** Leela", "** Leela"),
])
def test_extract(text, want):
    assert extract_answer(text) == want


@pytest.mark.parametrize("a,b", [
    ("**Leela**.", "leela"), ('"Leela"', "Leela"), ("The Leela", "leela"),
    ("1,200", "1200"), ("42 km", "42"), ("Tue", "Tuesday"), ("NE", "North-East"),
    ("north east", "North-East"), ("9:05", "09:05"), ("3.1", "3.10"), ("2.005", "2.01"),
    ("50%", "50"), ("75°", "75"), ("Rs. 500", "500"), ("42 km/h", "42"),
    ("** Leela", "Leela"), ("`Leela`", "Leela"), ("“Leela.”", "Leela"),
    ("**42** km", "42"), ("INR 500", "500"), ("$1,200.50", "1200.5"),
    ("₹500", "500"), ("-$5", "-5"), ("5 m/s", "5"), ("42 km.", "42"),
    ("1,00,000", "100000"), ("−5", "-5"), ("N", "North"), ("50", "50.0"),
    ("-0.001", "0"), ("An  apple", "apple"),
])
def test_equivalent(a, b):
    assert normalise(a) == normalise(b)


@pytest.mark.parametrize("a,b", [
    ("Leela or Ravi", "Leela"), ("42", "43"), ("12:30", "12:03"), ("-5", "5"), ("NE", "NW"),
    ("3 boys, 2 girls", "3"), ("15 August", "15 March"), ("3 am", "3 pm"),
    ("15 Aug", "15"), ("2 May", "2"), ("500", "5"), ("1,2,3", "123"), ("A", "B"),
])
def test_different(a, b):
    assert normalise(a) != normalise(b)


def test_very_long_number_does_not_crash():
    assert normalise("9" * 60) == "9" * 60
