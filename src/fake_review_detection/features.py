"""TF-IDF and stylometric features for the classical detectors."""

import re
import string

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

FUNCTION_WORDS = frozenset("""
the a an and or but if then so because while of in on at to for from with by as
is are was were be been being have has had do does did will would could should
may might must can i you he she it we they me him her us them my your his its
our their this that these those not no nor very just only also too there here
what which who whom whose when where why how
""".split())

STYLOMETRIC_FEATURES = (
    "word_count",
    "char_count",
    "avg_word_length",
    "std_word_length",
    "exclamation_count",
    "question_count",
    "uppercase_ratio",
    "sentence_count",
    "avg_sentence_length",
    "std_sentence_length",
    "type_token_ratio",
    "function_word_ratio",
    "punctuation_density",
    "digit_ratio",
    "readability_proxy",
)

_SENTENCE_END = re.compile(r"[.!?]+")


def _stylometric_row(text):
    text = str(text)
    n_chars = max(len(text), 1)
    words = text.split()
    word_lengths = [len(w) for w in words] or [0]
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    sentence_lengths = [len(s.split()) for s in sentences] or [0]
    tokens = [t for t in (w.lower().strip(string.punctuation) for w in words) if t]
    n_tokens = max(len(tokens), 1)

    avg_word_length = float(np.mean(word_lengths))
    avg_sentence_length = float(np.mean(sentence_lengths))
    # Flesch-Kincaid-style score, using word length in place of syllable counts
    readability = 0.39 * avg_sentence_length + 11.8 * (avg_word_length / 4.5) - 15.59

    return [
        len(words),
        len(text),
        avg_word_length,
        float(np.std(word_lengths)),
        text.count("!"),
        text.count("?"),
        sum(c.isupper() for c in text) / n_chars,
        len(sentences),
        avg_sentence_length,
        float(np.std(sentence_lengths)),
        len(set(tokens)) / n_tokens,
        sum(t in FUNCTION_WORDS for t in tokens) / n_tokens,
        sum(c in string.punctuation for c in text) / n_chars,
        sum(c.isdigit() for c in text) / n_chars,
        readability,
    ]


def stylometric_features(texts):
    """Return an (n_texts, 15) array, columns ordered as STYLOMETRIC_FEATURES."""
    return np.array([_stylometric_row(t) for t in texts])


class FeatureBuilder:
    """Fit TF-IDF and the stylometric scaler on training text only."""

    def __init__(self):
        self.tfidf = TfidfVectorizer(
            max_features=10_000,
            ngram_range=(1, 3),
            min_df=3,
            max_df=0.9,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()

    def fit(self, texts):
        self.tfidf.fit(texts)
        self.scaler.fit(stylometric_features(texts))
        return self

    def transform(self, texts):
        """Return (tfidf, tfidf + stylometric) feature matrices."""
        tfidf = self.tfidf.transform(texts)
        style = self.scaler.transform(stylometric_features(texts))
        return tfidf, hstack([tfidf, csr_matrix(style)]).tocsr()
