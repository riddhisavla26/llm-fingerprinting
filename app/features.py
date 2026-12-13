import re
import numpy as np

STYLE_NAMES = [
    "curly_apostrophe", "straight_apostrophe", "curly_quotes", "straight_quotes",
    "em_dash", "en_dash", "hyphen", "comma", "semicolon", "colon", "parenthesis",
    "question", "exclamation", "ellipsis", "asterisk", "newline", "blank_line",
    "list_items_per_sentence", "digits", "uppercase", "avg_word_len",
    "avg_sentence_len", "type_token_ratio", "commas_per_sentence", "non_ascii",
]

KEEP = ["curly_apostrophe", "straight_apostrophe", "hyphen", "semicolon", "em_dash",
        "colon", "non_ascii", "digits", "comma", "commas_per_sentence",
        "avg_word_len", "uppercase", "type_token_ratio", "avg_sentence_len"]
KEEP_IDX = [STYLE_NAMES.index(c) for c in KEEP]


def style_matrix(texts):
    rows = []
    for t in texts:
        n_chars = max(len(t), 1)
        words = t.split()
        n_words = max(len(words), 1)
        sents = [s for s in re.split(r"[.!?]+(?:\s|$)", t) if s.strip()]
        n_sents = max(len(sents), 1)
        r = 100.0 / n_chars
        rows.append([
            t.count("’") * r, t.count("'") * r,
            (t.count("“") + t.count("”")) * r, t.count('"') * r,
            t.count("—") * r, t.count("–") * r, t.count("-") * r,
            t.count(",") * r, t.count(";") * r, t.count(":") * r,
            t.count("(") * r, t.count("?") * r, t.count("!") * r,
            (t.count("…") + t.count("...")) * r, t.count("*") * r,
            t.count("\n") * r, t.count("\n\n") * r,
            len(re.findall(r"^\s*(?:[-*•]|\d+[.)])\s", t, flags=re.M)) / n_sents,
            sum(c.isdigit() for c in t) * r,
            sum(c.isupper() for c in t) * r,
            sum(len(w) for w in words) / n_words,
            n_words / n_sents,
            len(set(w.lower() for w in words)) / n_words,
            t.count(",") / n_sents,
            sum(1 for c in t if ord(c) > 127) * r,
        ])
    return np.array(rows)


def style_selected(texts):
    return style_matrix(texts)[:, KEEP_IDX]