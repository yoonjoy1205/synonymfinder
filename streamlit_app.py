import re
import streamlit as st
import pandas as pd
import spacy
from nltk.corpus import wordnet as wn

# -----------------------------
# Setup
# -----------------------------
@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

# 간단 품사 매핑 (spaCy -> WordNet)
POS_MAP = {
    "NOUN": wn.NOUN,
    "VERB": wn.VERB,
    "ADJ": wn.ADJ,
    "ADV": wn.ADV,
}

DERIVATION_SUFFIX_RULES = {
    # 매우 단순 규칙(정교화 가능). 실제로는 LLM/사전으로 보강 추천.
    "NOUN": ["tion", "sion", "ment", "ness", "ity", "ship", "er", "or", "ation"],
    "VERB": ["ize", "ify", "ate", "en"],
    "ADJ":  ["able", "ible", "al", "ous", "ive", "less", "ful", "ic"],
    "ADV":  ["ly"],
}

# 품사 한글 표기
POS_KR = {
    "NOUN": "명사",
    "VERB": "동사",
    "ADJ": "형용사",
    "ADV": "부사",
}

# 특정 단어에 대해 우선적으로 보강할 파생형(예: implement)
DERIVATION_OVERRIDES = {
    "implement": ["implementation", "implemental"],
    "protect": ["protection", "protective"],
}

# 간단한 형태소 합성 규칙: 접미사 결합 시 자주 발생하는 변형 처리
def _apply_morphological_rules(base: str, suffix: str):
    base_l = base
    suf = suffix
    variants = []

    # 1) 기본 연결(원형+접미사)
    variants.append(base_l + suf)

    # 2) 단어 끝 y -> i (apply -> application)
    if base_l.endswith("y") and suf.startswith("ation"):
        variants.append(base_l[:-1] + "i" + suf)

    # 3) 끝 e 제거 (make -> making 등의 경우, 여기서는 명사형 접미사에 적용)
    if base_l.endswith("e") and suf and suf[0] in "aeiou":
        variants.append(base_l[:-1] + suf)

    # 4) 중복 글자 방지 (implement + tion => implementation not implementtion)
    for v in variants[:]:
        v2 = re.sub(r"(.)\1{2,}", r"\1", v)
        if v2 != v:
            variants.append(v2)

    # 정제: 알파벳과 길이 체크
    out = []
    for v in variants:
        if v.isalpha() and len(v) <= 30 and v.lower() != base_l.lower():
            out.append(v)

    # 중복 제거하면서 순서 유지
    seen = set()
    res = []
    for v in out:
        if v.lower() not in seen:
            res.append(v)
            seen.add(v.lower())
    return res

def get_synonyms(word: str, spacy_pos: str, max_syn: int = 8):
    """WordNet 기반 유의어 수집(lemma 단위)"""
    wn_pos = POS_MAP.get(spacy_pos)
    if not wn_pos:
        wn_pos = None

    syns = set()
    # pos 지정 가능하면 지정해서 더 정확도 높임
    for synset in wn.synsets(word, pos=wn_pos) if wn_pos else wn.synsets(word):
        for lemma in synset.lemmas():
            cand = lemma.name().replace("_", " ")
            if cand.lower() != word.lower():
                syns.add(cand)

    # 너무 많은 경우 정렬 후 제한
    syn_list = sorted(syns, key=lambda x: (len(x), x.lower()))
    return syn_list[:max_syn]

def _normalize_candidate(cand: str) -> str:
    """연속된 같은 문자 반복을 하나로 축소한 후보(예: 'protecttion' -> 'protection')"""
    return re.sub(r"(.)\1{1,}", r"\1", cand)


def _is_plausible_derivation(word: str, cand: str) -> bool:
    cand = cand.strip()
    # 단어 형태인지 확인(공백 포함 단어는 제외)
    if ' ' in cand or not cand.isalpha():
        return False
    if cand.lower() == word.lower():
        return False
    # 너무 긴 반복문자(예: 'aaaa')는 제외
    if re.search(r"(.)\1{2,}", cand):
        return False

    # WordNet에 존재하면 신뢰
    try:
        if wn.synsets(cand):
            return True
    except Exception:
        pass

    # 기본 규칙: 후보가 원형으로 시작하고 알려진 접미사로 끝나면 허용
    for suffixes in DERIVATION_SUFFIX_RULES.values():
        for suf in suffixes:
            if cand.lower().startswith(word.lower()) and cand.lower().endswith(suf):
                return True

    return False


def guess_derivations(word: str, spacy_pos: str = None):
    """
    WordNet에서 파생형을 먼저 수집하고, 추가로 간단 접미사 규칙으로 후보를 생성합니다.
    spacy_pos를 주면 해당 품사 기반 힌트를 우선 생성합니다.

    반환값: (filtered_candidates, suffix_hints)
    """
    results = []

    # 1) WordNet 기반 derivationally_related_forms
    deriv = set()
    try:
        for synset in wn.synsets(word):
            for lemma in synset.lemmas():
                for d in lemma.derivationally_related_forms():
                    deriv.add(d.name().replace("_", " "))
    except Exception:
        deriv = set()

    if deriv:
        results.extend(sorted(deriv))

    # 2) 접미사 규칙 기반 후보 생성 (학습용 힌트)
    heuristics = []
    if spacy_pos:
        for pos, suffixes in DERIVATION_SUFFIX_RULES.items():
            if pos == spacy_pos:
                continue
            for suf in suffixes:
                # 여러 변형 후보를 생성해봄
                for cand in _apply_morphological_rules(word, suf):
                    if cand.lower() != word.lower() and len(cand) <= 30:
                        heuristics.append(cand)
    else:
        for pos, suffixes in DERIVATION_SUFFIX_RULES.items():
            for suf in suffixes[:3]:
                for cand in _apply_morphological_rules(word, suf):
                    if cand.lower() != word.lower() and len(cand) <= 30:
                        heuristics.append(cand)

    # 결합 후 정제: WordNet 결과 우선, 규칙 후보는 plausibility 검사 후 허용
    combined = []
    seen = set()

    # OVERRIDES가 있으면 먼저 넣어 우선순위 보장
    base_lower = word.lower()
    if base_lower in DERIVATION_OVERRIDES:
        for o in DERIVATION_OVERRIDES[base_lower]:
            if _is_plausible_derivation(word, o):
                combined.append(o)
                seen.add(o.lower())

    for cand in results + heuristics:
        cand = cand.strip()
        # normalize duplicate letters (protecttion -> protection)
        norm = _normalize_candidate(cand)

        chosen = None
        if cand.lower() not in seen and _is_plausible_derivation(word, cand):
            # if normalized form is different and also plausible, prefer normalized
            if norm.lower() != cand.lower() and _is_plausible_derivation(word, norm):
                chosen = norm
            else:
                chosen = cand
        elif norm.lower() not in seen and _is_plausible_derivation(word, norm):
            chosen = norm

        if chosen:
            combined.append(chosen)
            seen.add(chosen.lower())
        if len(combined) >= 6:
            break

    # suffix 힌트(학습용 표시)
    suffix_hints = []
    for pos, suffixes in DERIVATION_SUFFIX_RULES.items():
        suffix_hints.append(f"{pos}: " + ", ".join(suffixes))

    # 최종 중복 제거(대소문자 무시)
    final = []
    seen2 = set()
    for c in combined:
        cl = c.lower()
        if cl not in seen2:
            final.append(c)
            seen2.add(cl)

    return final, suffix_hints

def extract_keywords(text: str):
    """
    키워드: 기본적으로 content words 중심
    - NOUN/VERB/ADJ/ADV
    - 불용어 제외
    - lemma 사용
    """
    doc = nlp(text)
    keywords = []
    seen = set()

    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        if token.pos_ not in ["NOUN", "VERB", "ADJ", "ADV"]:
            continue

        lemma = token.lemma_.lower()
        if lemma in seen or len(lemma) <= 2:
            continue
        seen.add(lemma)
        keywords.append((lemma, token.pos_))
    return keywords

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="English Keyword Helper", layout="wide")
st.title("🧠 English Keyword Helper (Synonyms + Derivations)")

with st.sidebar:
    st.subheader("옵션")
    max_keywords = st.slider("최대 키워드 수", 3, 20, 10)
    max_syn = st.slider("키워드당 유의어 개수", 3, 15, 8)
    st.caption("※ WordNet 기반(학습용). 더 자연스러운 유의어는 LLM 연동 권장.")

text = st.text_area("영어 문장을 입력하세요", height=130, placeholder="e.g., Effective teams rely on balanced participation and social sensitivity.")

if st.button("분석하기", type="primary"):
    if not text.strip():
        st.warning("문장을 입력해주세요.")
        st.stop()

    kws = extract_keywords(text)[:max_keywords]

    rows = []
    for w, pos in kws:
        syns = get_synonyms(w, pos, max_syn=max_syn)
        derivs, suffix_hints = guess_derivations(w, pos)
        pos_kor = POS_KR.get(pos, pos)

        rows.append({
            "keyword": w,
            "POS": pos_kor,
            "synonyms (WordNet)": ", ".join(syns) if syns else "(not found)",
            "derivations (WordNet)": ", ".join(derivs) if derivs else "(not found)",
        })

    df = pd.DataFrame(rows)
    st.subheader("결과")
    st.dataframe(df, use_container_width=True)
    st.caption("※ 파생형 후보는 WordNet 기반 및 접미사 규칙으로 생성되며, 자동 필터링이 적용됩니다.")

    with st.expander("품사 변화(파생) 접미사 힌트 보기"):
        st.write("아래는 품사별로 자주 쓰이는 접미사 패턴(학습용)입니다. 실제 파생어 생성은 사전/LLM 연동 시 정확도가 크게 올라갑니다.")
        for h in suffix_hints:
            st.write("- " + h)
