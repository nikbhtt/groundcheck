from groundcheck.text import extract_citations, extract_entities, extract_numbers, split_sentences


def test_split_keeps_abbreviations_decimals_and_trailing_citations():
    text = "Uptime is 99.9% e.g. for Business [3]. Credits apply. [3] Team has none.\n- Bullet one is here.\n2. Step two follows."
    assert split_sentences(text) == [
        "Uptime is 99.9% e.g. for Business [3].",
        "Credits apply. [3]",
        "Team has none.",
        "Bullet one is here.",
        "Step two follows.",
    ]


def test_split_skips_headings_and_rules():
    assert split_sentences("# Answer\n---\nPlans renew yearly.") == ["Plans renew yearly."]


def test_citation_formats_and_non_citation_brackets():
    ids, text = extract_citations("Refunds take 30 days [1, 2][4-6] and [S2] says so [sic].")
    assert ids == ["1", "2", "4", "5", "6", "S2"]
    assert text == "Refunds take 30 days and says so [sic]."


def test_known_ids_are_recognised_even_when_not_numeric():
    ids, text = extract_citations("Prices rose [pricing-page].", {"pricing-page"})
    assert ids == ["pricing-page"] and text == "Prices rose."


def test_numbers_are_normalised():
    nums = {(n.value, n.kind) for n in extract_numbers("$1,200 or \u20b92 lakh, 12% and 1.5 million users within thirty days")}
    assert (1200.0, "money") in nums
    assert (200000.0, "money") in nums
    assert (12.0, "percent") in nums
    assert (1500000.0, "plain") in nums
    assert (30.0, "plain") in nums


def test_entities_skip_the_first_word_and_split_on_commas():
    assert extract_entities("Data is exported in CSV, JSON and Parquet by Acme Cloud.") == [
        "CSV", "JSON", "Parquet", "Acme Cloud"
    ]
