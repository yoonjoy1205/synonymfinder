import pytest

from streamlit_app import extract_keywords, get_synonyms, guess_derivations, POS_KR


def test_extract_keywords_simple():
    s = "She canceled the meeting due to illness"
    kws = [k for k, p in extract_keywords(s)]
    assert "meeting" in kws or "cancel" in kws


def test_get_synonyms_returns_list():
    syns = get_synonyms("protect", "VERB", max_syn=5)
    assert isinstance(syns, list)
    for item in syns:
        assert isinstance(item, str)


def test_guess_derivations_override():
    derivs, hints = guess_derivations("implement", "VERB")
    # override should include 'implementation' per DERIVATION_OVERRIDES
    assert any("implementation" == d.lower() for d in derivs)


def test_pos_korean_mapping():
    assert POS_KR.get("NOUN") == "명사"
    assert POS_KR.get("VERB") == "동사"
