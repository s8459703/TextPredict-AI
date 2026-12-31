
import re
import json
import pandas as pd

from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data/raw/text_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess():
    print("Loading dataset...")

    df = pd.read_csv(RAW_FILE)

    print("Original dataset shape:", df.shape)

    print("Cleaning text...")

    df = df.dropna(subset=["text"]).copy()

    df["text"] = df["text"].apply(clean_text)

    df = df[df["text"].str.strip() != ""]

    df = df.drop_duplicates(
        subset=["text"]
    ).reset_index(drop=True)

    words = [
        word
        for text in df["text"]
        for word in text.split()
    ]

    word_frequency = Counter(words)

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_DIR / "cleaned_text.csv",
        index=False
    )

    # Save word frequencies
    freq_df = pd.DataFrame(
        word_frequency.most_common(),
        columns=["word", "frequency"]
    )

    freq_df.to_csv(
        OUTPUT_DIR / "word_frequency.csv",
        index=False
    )

    # Save vocabulary
    with open(
        OUTPUT_DIR / "vocabulary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            dict(word_frequency),
            file,
            indent=4
        )

    print("\n" + "=" * 45)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 45)
    print("Cleaned records:", len(df))
    print("Total words:", len(words))
    print("Unique words:", len(word_frequency))
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    preprocess()
