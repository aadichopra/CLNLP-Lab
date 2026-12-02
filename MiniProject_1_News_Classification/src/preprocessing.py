import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CONTRACTION_MAP = {
    "can't": "cannot", "won't": "will not", "n't": " not",
    "'re": " are", "'s": " is", "'d": " would",
    "'ll": " will", "'ve": " have", "'m": " am"
}
DOMAIN_STOPS = set(ENGLISH_STOP_WORDS).union({"said", "new", "reported", "2026", "news"})

def normalize_article(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    text = raw_text.lower()
    for short, full in CONTRACTION_MAP.items():
        text = text.replace(short, full)
    text = re.sub(r"https?://\S+|www\.\S+|<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    cleaned = []
    for tok in text.split():
        if tok not in DOMAIN_STOPS and len(tok) > 2:
            if tok.endswith("ing") and len(tok) > 5:
                tok = tok[:-3]
            elif tok.endswith("ies") and len(tok) > 4:
                tok = tok[:-3] + "y"
            elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
                tok = tok[:-1]
            cleaned.append(tok)
    return " ".join(cleaned)
