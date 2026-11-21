import pytest

from tf.grading.alias import alias_match, gold_aliases, is_abstention
from tf.grading.normalize import canonical, normalize_answer, words_to_numbers


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("The Beatles", "beatles"),
        ("  An   Apple a day ", "apple day"),
        ("U.S.A.", "u s"),
        ("Rock 'n' Roll!", "rock n roll"),
        ("Café Society", "cafe society"),
        ("New_York", "new york"),
        ("Theatre", "theatre"),  # 'the' only removed as a whole word
        ("1,000,000", "1000000"),
    ],
)
def test_normalize(raw, expected):
    assert normalize_answer(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("seven", "7"), ("twenty one", "21"), ("one hundred and five", "105"), ("two thousand", "2000"), ("hundred years war", "100 years war"), ("henry eight", "henry 8"),
     # Years and lists: words that cannot continue a number start a new one (they used to be summed: 1945 -> 64).
     ("nineteen forty five", "1945"), ("nineteen eighty four", "1984"), ("twenty twenty", "2020"), ("nineteen hundred", "1900"),
     ("one thousand nine hundred and forty five", "1945"), ("two thousand and five", "2005"), ("one two three", "1 2 3"),
     ("twenty one hundred", "2100"), ("seven hundred and fifty thousand", "750000"), ("catch twenty two", "catch 22")],
)
def test_words_to_numbers(raw, expected):
    assert words_to_numbers(raw) == expected


def test_spelled_out_years_match_digits():
    assert alias_match("Nineteen forty-five", ["1945"])
    assert alias_match("It ended in 1984", ["Nineteen Eighty-Four"])
    assert not alias_match("Nineteen forty-five", ["64"])


@pytest.mark.parametrize(
    "pred,aliases,mode,ok",
    [
        ("Paris", ["Paris"], "exact", True),
        ("paris.", ["Paris"], "exact", True),
        ("It is Paris", ["Paris"], "exact", False),
        ("It is Paris", ["Paris"], "contains", True),
        ("Comparison", ["Paris"], "contains", False),  # no partial-word match
        ("The Rolling Stones", ["Rolling Stones"], "exact", True),
        ("Six", ["6"], "exact", True),
        ("6 sides", ["six"], "contains", True),
        ("Henry VIII", ["Henry the Eighth", "Henry VIII"], "exact", True),
        ("Shakespeare", ["William Shakespeare"], "contains", False),  # alias longer than prediction
        ("Shakespeare", ["William Shakespeare", "Shakespeare"], "exact", True),
        ("", ["Paris"], "contains", False),
        ("Beyoncé", ["Beyonce"], "exact", True),
    ],
)
def test_alias_match(pred, aliases, mode, ok):
    assert alias_match(pred, aliases, mode) is ok


def test_canonical_consistency():
    assert canonical("Twenty-One Pilots") == canonical("21 pilots")


def test_gold_aliases_dedup():
    ans = {"value": "Paris", "aliases": ["Paris", "Paris, France"], "normalized_value": "paris", "normalized_aliases": ["paris", "paris france"]}
    assert gold_aliases(ans) == ["Paris", "Paris, France", "paris", "paris france"]


def test_abstention():
    assert is_abstention(" UNKNOWN", "UNKNOWN")
    assert not is_abstention("Paris", "UNKNOWN")
    for variant in ("Unknown.", "unknown", "**UNKNOWN**", '"UNKNOWN"', "UNKNOWN - I am not sure"):
        assert is_abstention(variant, "UNKNOWN")
    assert not is_abstention("The answer is unknown to me", "UNKNOWN")


# Cases taken from gold answers in our TriviaQA splits.
@pytest.mark.parametrize(
    "pred,aliases,ok",
    [
        # Gold answer is the letter "A": article removal must not erase it.
        ("A", ["A"], True),
        ("a.", ["A"], True),
        ("B", ["A"], False),
        # Short aliases (Isaac Asimov has alias "Dr"; USA has "US"; New York has "NY") match only exactly.
        ("Dr. Seuss", ["Isaac Asimov", "Dr"], False),
        ("Isaac Asimov", ["Isaac Asimov", "Dr"], True),
        ("Let us think: it is France", ["United States", "US"], False),
        ("US", ["United States", "US"], True),
        ("The answer is the US", ["United States", "US"], False),  # hedged short form goes to the judge
        ("United States of America", ["United States"], True),
        ("I grew up in Paris", ["Up"], False),  # function-word alias
        ("Up", ["Up"], True),
        ("The Who", ["The Who", "Who"], True),
        ("I am not sure who", ["The Who", "Who"], False),
        # Numerals: digits and number words, inside longer answers.
        ("Four of them", ["Four", "4"], True),
        ("4", ["Four"], True),
        ("He won 10 points", ["10"], True),
        ("1984", ["one thousand, nine hundred and eighty-four"], True),
        ("Nineteen-sixties", ["Nineteen sixties"], True),
        ("the Thirty-sixth State", ["thirty sixth state"], True),
        ("C5", ["Sinclair C5", "C5"], True),
        ("The Sinclair C5 vehicle", ["Sinclair C5", "C5"], True),
        # Roman numerals are matched literally, not converted.
        ("Henry VIII", ["Henry VIII"], True),
        ("Henry 8", ["Henry VIII"], False),
        # Accents, apostrophes, hyphens.
        ("Bronte", ["Brontë"], True),
        ("O'Neill", ["O Neill"], True),
        ("Spider-Man", ["Spider Man"], True),
    ],
)
def test_alias_match_real_cases(pred, aliases, ok):
    assert alias_match(pred, aliases, "contains") is ok


def test_span_matchable_rule():
    from tf.grading.alias import span_matchable

    assert span_matchable("paris") and span_matchable("4") and span_matchable("c5")
    assert not span_matchable("dr") and not span_matchable("us") and not span_matchable("who")


def test_corrupted_beyonce_alias_is_repaired():
    # TriviaQA stores this gold answer as "Beyonc" (letter deleted) for three of our split questions.
    ans = {"value": "Beyonc", "aliases": ["Beyonc"], "normalized_value": "beyonc", "normalized_aliases": ["beyonc"]}
    al = gold_aliases(ans)
    assert "Beyoncé" in al
    for pred in ("Beyoncé", "Beyonce", "Beyoncé Knowles", "It's Beyonce."):
        assert alias_match(pred, al, "contains"), pred
    assert not alias_match("Rihanna", al, "contains")
