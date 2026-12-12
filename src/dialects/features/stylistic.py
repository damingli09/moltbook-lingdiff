"""Stylistic feature extraction for topic-independent linguistic analysis."""
import re
import numpy as np
import pandas as pd
from pathlib import Path

from dialects.features.ngrams import tokenize_simple


# --- Word lists (loaded once) ---

_PRONOUNS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
}

_MODAL_VERBS = {
    "can", "could", "may", "might", "must",
    "shall", "should", "will", "would",
}

_DISCOURSE_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "thus",
    "hence", "nevertheless", "nonetheless", "meanwhile", "consequently",
    "accordingly", "additionally", "alternatively", "conversely",
    "finally", "indeed", "likewise", "namely", "notably",
    "otherwise", "overall", "similarly", "specifically", "subsequently",
    "ultimately", "whereas", "besides", "regardless", "incidentally",
}

_EMOJI_PATTERN = re.compile(
    "[\U0001f600-\U0001f64f"  # emoticons
    "\U0001f300-\U0001f5ff"   # symbols & pictographs
    "\U0001f680-\U0001f6ff"   # transport & map
    "\U0001f1e0-\U0001f1ff"   # flags
    "\U00002702-\U000027b0"
    "\U0001f900-\U0001f9ff"   # supplemental
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\U00002600-\U000026ff"
    "]+",
    flags=re.UNICODE,
)

_SENTENCE_BOUNDARY = re.compile(r"[.!?]+")
_PUNCTUATION_CHARS = set(".,!?;:—–-()[]{}\"'`")

FEATURE_NAMES = [
    "function_word_rate",
    "pronoun_rate",
    "modal_verb_rate",
    "discourse_marker_rate",
    "punctuation_rate",
    "emoji_rate",
    "capitalization_rate",
    "mean_sentence_length",
    "sentence_count",
    "exclamation_rate",
    "question_rate",
    "comma_rate",
]


def load_function_words(path: Path) -> set[str]:
    with open(path) as f:
        return {line.strip().lower() for line in f if line.strip()}


def extract_post_features(text: str, function_words: set[str]) -> np.ndarray:
    """Extract a fixed-length stylistic feature vector from a single post."""
    if not isinstance(text, str) or not text.strip():
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    tokens = tokenize_simple(text)
    n_tokens = max(len(tokens), 1)
    token_set = set(tokens)

    # Word-list rates (computed over tokens)
    fw_count = sum(1 for t in tokens if t in function_words)
    pronoun_count = sum(1 for t in tokens if t in _PRONOUNS)
    modal_count = sum(1 for t in tokens if t in _MODAL_VERBS)
    discourse_count = sum(1 for t in tokens if t in _DISCOURSE_MARKERS)

    # Character-level features (computed over raw text)
    n_chars = max(len(text), 1)
    alpha_chars = [c for c in text if c.isalpha()]
    n_alpha = max(len(alpha_chars), 1)
    upper_count = sum(1 for c in alpha_chars if c.isupper())

    punct_count = sum(1 for c in text if c in _PUNCTUATION_CHARS)
    emoji_count = len(_EMOJI_PATTERN.findall(text))
    exclamation_count = text.count("!")
    question_count = text.count("?")
    comma_count = text.count(",")

    # Sentence-level features
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]
    n_sentences = max(len(sentences), 1)
    mean_sent_len = n_tokens / n_sentences

    return np.array([
        fw_count / n_tokens,           # function_word_rate
        pronoun_count / n_tokens,      # pronoun_rate
        modal_count / n_tokens,        # modal_verb_rate
        discourse_count / n_tokens,    # discourse_marker_rate
        punct_count / n_tokens,        # punctuation_rate
        emoji_count / n_tokens,        # emoji_rate
        upper_count / n_alpha,         # capitalization_rate
        mean_sent_len,                 # mean_sentence_length
        float(n_sentences),            # sentence_count
        exclamation_count / n_tokens,  # exclamation_rate
        question_count / n_tokens,     # question_rate
        comma_count / n_tokens,        # comma_rate
    ], dtype=np.float32)


def extract_stylistic_features_for_submolt(
    posts_df: pd.DataFrame,
    submolt: str,
    function_words: set[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Extract stylistic features for all posts in a submolt.

    Returns (features_matrix, metadata_df).
    """
    sub_posts = posts_df[posts_df["submolt"] == submolt].copy()
    sub_posts = sub_posts.sort_values("created_at").reset_index(drop=True)

    texts = sub_posts["content"].fillna("") + " " + sub_posts.get("title", pd.Series("")).fillna("")
    features = np.stack([extract_post_features(t, function_words) for t in texts])

    meta = sub_posts[["id", "agent_id", "created_at"]].copy()
    meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
    meta["year_week"] = (
        meta["created_at"].dt.isocalendar().year.astype(str)
        + "-W"
        + meta["week"].astype(str).str.zfill(2)
    )

    return features, meta
