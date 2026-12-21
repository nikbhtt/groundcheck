import pytest

from groundcheck import check_answer
from groundcheck.checker import Settings


def verdicts(answer, sources):
    return [c.verdict for c in check_answer(answer, sources).claims]


def test_paraphrased_claim_with_correct_citation_is_supported(sources):
    res = check_answer("Annual plans get a full refund within 30 days of purchase [1].", sources)
    claim = res.claims[0]
    assert claim.verdict == "supported" and claim.evidence_source == "1"
    assert res.faithfulness == 1.0 and res.citation_accuracy == 1.0


def test_changed_figure_is_a_number_mismatch(sources):
    res = check_answer("Annual plans can be refunded in full within 60 days of purchase [1].", sources)
    c = res.claims[0]
    assert c.verdict == "number-mismatch" and c.severity == "high" and c.missing_numbers == ["60"]


def test_percent_must_not_match_money(sources):
    # "$10" is not the 10% credit in the SLA.
    assert verdicts("Customers receive a $10 service credit if uptime falls below 99.9% [3].", sources) == ["number-mismatch"]


@pytest.mark.parametrize("answer", [
    "Monthly plans are refundable [1].",
    "The Team plan includes an uptime SLA [3].",
])
def test_negation_flip_is_contradicted(sources, answer):
    assert verdicts(answer, sources) == ["contradicted"]


def test_claim_backed_by_another_source_is_wrong_citation(sources):
    c = check_answer("The Business plan costs $24 per user per month and adds SAML single sign-on [3].", sources).claims[0]
    assert c.verdict == "wrong-citation" and c.suggested_sources == ["2"]


def test_uncited_claim_suggests_a_source_and_low_severity(sources):
    c = check_answer("Credits must be requested within 15 days of the end of the affected month.", sources).claims[0]
    assert (c.verdict, c.severity, c.suggested_sources) == ("uncited", "low", ["3"])


def test_uncited_claim_nothing_backs_is_medium(sources):
    c = check_answer("Enterprise customers get a dedicated account manager and phone support.", sources).claims[0]
    assert (c.verdict, c.severity, c.suggested_sources) == ("uncited", "medium", [])


def test_citation_to_missing_source_is_bad_citation(sources):
    c = check_answer("The product is SOC 2 Type II certified [9].", sources).claims[0]
    assert c.verdict == "bad-citation" and "9" in c.reason


def test_unknown_name_makes_an_otherwise_matching_claim_partial(sources):
    res = check_answer("Data can be exported in CSV, JSON and Parquet from the admin console [4].", sources)
    assert res.claims[0].verdict == "partial" and res.claims[0].missing_entities == ["Parquet"]
    assert res.faithfulness == 0.5


def test_unrelated_claim_with_citation_is_unsupported(sources):
    assert verdicts("Our mobile app works offline on Android tablets [2].", sources) == ["unsupported"]


def test_meta_sentences_and_questions_are_not_claims(sources):
    res = check_answer("Sure! Here is what I found:\nDo you want more detail?\nLet me know if you need anything else.", sources)
    assert res.claims == [] and len(res.skipped) == 4 and res.faithfulness == 1.0


def test_sources_as_mapping_and_stricter_threshold():
    srcs = {"a": "Backups are kept for 35 days.", "b": {"title": "Regions", "text": "Data lives in Mumbai."}}
    assert [c.verdict for c in check_answer("Backups are kept for 35 days [a].", srcs).claims] == ["supported"]
    loose = check_answer("Backups are retained for 35 days [a].", srcs).claims[0]
    strict = check_answer("Backups are retained for 35 days [a].", srcs, settings=Settings(support=0.9)).claims[0]
    assert loose.verdict == "supported" and strict.verdict == "partial"


def test_bad_source_shape_raises():
    with pytest.raises(ValueError):
        check_answer("Anything at all here.", [{"text": "no id"}])


def test_negation_is_judged_on_the_matching_clause(sources):
    # The passage says monthly plans are *not refundable, but* can be cancelled any time.
    assert verdicts("You can cancel a monthly plan at any time and keep access until the billing period ends [1].", sources) == ["supported"]
    assert verdicts("Monthly plans can be refunded, and you can cancel at any time [1].", sources) == ["contradicted"]


def test_light_stemming_matches_word_forms(sources):
    assert verdicts("Backups last 35 days and use AES-256 encryption [4].", sources) == ["supported"]
