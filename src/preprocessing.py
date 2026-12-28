import re

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def clean_arabic(text: str) -> str:
    """Normalize Arabic text while preserving meaningful hamza characters."""
    text = str(text).strip().lower()
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    # Keep ؤ and ئ intact: replacing them can distort words (e.g. رائع).
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
