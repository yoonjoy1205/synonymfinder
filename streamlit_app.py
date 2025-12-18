import streamlit as st
import pandas as pd

# -------- Safe imports (so the app doesn't crash immediately) --------
try:
    import spacy
except Exception as e:
    spacy = None
    SPACY_IMPORT_ERROR = str(e)

try:
    import nltk
    from nltk.corpus import wordnet as wn
except Exception as e:
    nltk = None
    wn = None
    NLTK_IMPORT_ERROR = str(e)

# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="유의어&품사 정리 챗봇 😎🩷", layout="wide")
st.title("유의어&품사 정리 챗봇 😎🩷")

# Default parameters
max_keywords = 10
max_syn = 8

def ensure_nltk():
    """Download NLTK resources if missing."""
    if nltk is None:
        return False, "NLTK가 설치되지 않았습니다. pip install nltk 해주세요."
    try:
        # wordnet 접근 테스트
        _ = wn.synsets("test")
        return True, "WordNet 리소스 OK"
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")
        return True, "WordNet 리소스 다운로드 완료"

@st.cache_resource
def load_spacy_model():
    """Load spaCy model; show a clear error if missing."""
    if spacy is None:
        raise RuntimeError("spaCy가 설치되지 않았습니다. pip install spacy")
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # 모델 미설치
        raise RuntimeError(
            "spaCy 모델 en_core_web_sm 이(가) 없습니다.\n"
            "터미널에서: python -m spacy download en_core_web_sm\n"
            "를 실행하세요."
        )

# -----------------------------
# NLP functions
# -----------------------------
POS_MAP = {
    "NOUN": "n",
    "VERB": "v",
    "ADJ": "a",
    "ADV": "r",
}

DERIVATION_SUFFIX_HINTS = {
    "NOUN": ["tion", "sion", "ment", "ness", "ity", "ship", "er", "or"],
    "VERB": ["ize", "ify", "ate", "en"],
    "ADJ":  ["able", "ible", "al", "ous", "ive", "less", "ful", "ic"],
    "ADV":  ["ly"],
}

def extract_keywords(doc):
    keywords = []
    seen = set()
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        if token.pos_ not in ["NOUN", "VERB", "ADJ", "ADV"]:
            continue
        lemma = token.lemma_.lower()
        if len(lemma) <= 2 or lemma in seen:
            continue
        seen.add(lemma)
        keywords.append((lemma, token.pos_))
    return keywords

def get_synonyms(word: str, spacy_pos: str, max_syn: int = 8):
    if wn is None:
        return []
    wn_pos = POS_MAP.get(spacy_pos)
    syns = set()
    synsets = wn.synsets(word, pos=wn_pos) if wn_pos else wn.synsets(word)
    for synset in synsets:
        for lemma in synset.lemmas():
            cand = lemma.name().replace("_", " ")
            if cand.lower() != word.lower():
                syns.add(cand)
    syn_list = sorted(syns, key=lambda x: (len(x), x.lower()))
    return syn_list[:max_syn]

def get_derivations(word: str, max_items: int = 10):
    if wn is None:
        return []
    deriv = set()
    for synset in wn.synsets(word):
        for lemma in synset.lemmas():
            for d in lemma.derivationally_related_forms():
                deriv.add(d.name().replace("_", " "))
    return sorted(deriv)[:max_items]

# -----------------------------
# Main UI
# -----------------------------
text = st.text_area(
    "영어 문장을 입력하세요",
    height=120,
    placeholder="The government implemented a new policy to protect the environment."
)

run = st.button("분석하기", type="primary")

if run:
    # 1) spaCy 모델 로드 (여기서 실패하면 이유를 사용자에게 보여줌)
    try:
        nlp = load_spacy_model()
    except Exception as e:
        st.error("spaCy 모델 로드 실패")
        st.code(str(e))
        st.stop()

    # 2) NLTK 리소스 확인
    ok, msg = ensure_nltk()
    if not ok:
        st.error(msg)
        st.stop()

    doc = nlp(text.strip())
    kws = extract_keywords(doc)[:max_keywords]

    rows = []
    for w, pos in kws:
        rows.append({
            "Keyword": w,
            "POS": pos,
            "Synonyms": ", ".join(get_synonyms(w, pos, max_syn=max_syn)) or "(not found)",
            "Derivations": ", ".join(get_derivations(w)) or "(not found)",
        })

    st.subheader("결과")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with st.expander("품사 변화(파생) 접미사 힌트"):
        for pos, suffixes in DERIVATION_SUFFIX_HINTS.items():
            st.write(f"- {pos}: " + ", ".join(suffixes))