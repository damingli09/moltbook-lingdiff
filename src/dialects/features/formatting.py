import re
import pandas as pd
from tqdm import tqdm


def extract_formatting_features(
    df: pd.DataFrame,
    text_col: str = "content",
) -> pd.DataFrame:
    records = []
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0\U0001f900-\U0001f9FF]+",
        flags=re.UNICODE,
    )

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting formatting features"):
        text = row[text_col] if isinstance(row[text_col], str) else ""

        length = len(text)
        if length < 50:
            length_bin = "short"
        elif length < 200:
            length_bin = "medium"
        elif length < 500:
            length_bin = "long"
        else:
            length_bin = "very_long"

        records.append({
            "id": row["id"],
            "agent_id": row["agent_id"],
            "has_markdown_header": bool(re.search(r"^#{1,6}\s", text, re.MULTILINE)),
            "has_bold": "**" in text or "__" in text,
            "has_italic": bool(re.search(r"(?<!\*)\*(?!\*)|\b_\w", text)),
            "has_list": bool(re.search(r"^[\-\*]\s|^\d+\.\s", text, re.MULTILINE)),
            "has_link": bool(re.search(r"\[.*?\]\(.*?\)|https?://", text)),
            "has_codeblock": "```" in text or bool(re.search(r"^    \S", text, re.MULTILINE)),
            "has_emoji": bool(emoji_pattern.search(text)),
            "post_length_bin": length_bin,
            "n_paragraphs": max(1, text.count("\n\n") + 1),
        })

    result = pd.DataFrame(records)
    print(f"Formatting features: {len(result):,} posts")
    return result
