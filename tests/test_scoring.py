import pytest

from latkeys.scoring import answers_overlap, clean_aliases, is_correct, matched_answer, normalize


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("  The United States of America. ", "united states of america"),
        ("U.S.A.", "usa"),
        ("nü-metal", "nu metal"),
        ("Středočeský kraj", "stredocesky kraj"),
        ("O'Brien", "obrien"),
        ("a politician", "politician"),
        ("An apple a day", "apple day"),
        ("science-fiction/fantasy", "science fiction fantasy"),
        ("\n Paris,\tFrance", "paris france"),
        ("🇮🇳", ""),
        ("Theatre", "theatre"),  # "the" only as a whole word
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_prefix_match_basic():
    assert is_correct(" Paris. It is the largest city", ["Paris"])
    assert is_correct("\nParis", ["Paris"])
    assert is_correct(" the United States of America", ["United States of America"])
    assert is_correct(" a politician and", ["politician"])
    assert not is_correct(" the city of Paris", ["Paris"])  # must START with the answer
    assert not is_correct("", ["Paris"])


def test_prefix_match_needs_word_boundary():
    assert not is_correct(" police officer", ["pol", "politician"])
    assert not is_correct(" Parisian", ["Paris"])
    assert is_correct(" Paris-based", ["Paris"])  # hyphen is a boundary
    assert not is_correct(" Indiana", ["India"])


def test_aliases_are_used():
    answers = ["association football", "football", "soccer"]
    assert is_correct(" soccer.", answers)
    assert matched_answer(" Football is", answers) == "football"
    assert matched_answer(" tennis", answers) is None


def test_clean_aliases_drops_dangerous_short_forms():
    out = clean_aliases("India", ["India", "Bharat", "in", "IN", "🇮🇳", "IND", "Republic of India", ""])
    assert out == ["India", "Bharat", "IND", "Republic of India"]
    # the classic false positive this prevents
    assert not is_correct(" in the north of the country", out)


def test_clean_aliases_keeps_us_and_uk_and_canonical():
    out = clean_aliases("United States of America", ["U.S.", "US", "the US", "USA", "U. S."])
    assert out == ["United States of America", "U.S.", "USA", "U. S."]
    assert is_correct(" the U.S. state of", out)
    assert clean_aliases("Go", ["GO", "go"]) == ["Go"]  # canonical survives even if short
    assert clean_aliases("🏈", ["🏈"]) == []


def test_empty_alias_never_matches():
    assert not is_correct(" anything", ["", "🇮🇳", "The"])


def test_answers_overlap():
    assert answers_overlap(["Paris"], ["paris", "City of Light"])
    assert answers_overlap(["United States"], ["United States of America"])  # prefix either way
    assert not answers_overlap(["Paris"], ["Berlin"])
    assert not answers_overlap(["Paris"], ["Parisian"])
