
import json
import re

from pathlib import Path
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein
from rapidfuzz.distance import DamerauLevenshtein

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"


class Autocorrect:

    def __init__(self):

        with open(
            DATA_DIR / "vocabulary.json",
            "r",
            encoding="utf-8"
        ) as file:
            vocabulary = json.load(file)

        self.vocabulary = {
            word: frequency
            for word, frequency in vocabulary.items()
            if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", word)
        }

        self.words = list(self.vocabulary)

    # 1. Levenshtein distance
    def levenshtein_search(self, word, limit=5):

        word = word.lower().strip()

        if not word:
            return []

        results = process.extract(
            word,
            self.words,
            scorer=Levenshtein.distance,
            limit=limit
        )

        return [
            (match, distance)
            for match, distance, index in results
        ]

    # 2. Damerau-Levenshtein distance
    def damerau_search(self, word, limit=5):

        word = word.lower().strip()

        if not word:
            return []

        results = process.extract(
            word,
            self.words,
            scorer=DamerauLevenshtein.distance,
            limit=limit
        )

        return [
            (match, distance)
            for match, distance, index in results
        ]

    # 3. RapidFuzz similarity
    def similarity_search(self, word, limit=5):

        word = word.lower().strip()

        if not word:
            return []

        results = process.extract(
            word,
            self.words,
            scorer=fuzz.ratio,
            limit=limit
        )

        return [
            (match, round(score, 2))
            for match, score, index in results
        ]

    # 4. Frequency-based correction
    def frequency_search(self, word, limit=5):

        word = word.lower().strip()

        if not word:
            return []

        candidates = process.extract(
            word,
            self.words,
            scorer=DamerauLevenshtein.distance,
            score_cutoff=2,
            limit=None
        )

        candidates.sort(
            key=lambda x: (
                x[1],
                -self.vocabulary[x[0]],
                x[0]
            )
        )

        return [
            (match, self.vocabulary[match])
            for match, distance, index
            in candidates[:limit]
        ]

    # Return the best correction
    def correct_word(self, word):

        word = word.lower().strip()

        if not word:
            return ""

        if word in self.vocabulary:
            return word

        suggestions = self.frequency_search(
            word, limit=1
        )

        if suggestions:
            return suggestions[0][0]

        return word

    # Correct a complete sentence
    def correct_sentence(self, sentence):

        def replace_word(match):

            original = match.group()
            corrected = self.correct_word(original)

            if original.isupper():
                return corrected.upper()

            if original.istitle():
                return corrected.capitalize()

            return corrected

        return re.sub(
            r"[A-Za-z]+(?:'[A-Za-z]+)?",
            replace_word,
            sentence
        )


if __name__ == "__main__":

    print("Loading autocorrect engine...")

    model = Autocorrect()

    print("\nTEXTPREDICT AI - AUTOCORRECT")
    print("=" * 45)

    print("Vocabulary size:", len(model.vocabulary))

    word = input("\nEnter a misspelled word: ")

    print("\nLevenshtein suggestions:")
    print(model.levenshtein_search(word))

    print("\nDamerau-Levenshtein suggestions:")
    print(model.damerau_search(word))

    print("\nRapidFuzz similarity:")
    print(model.similarity_search(word))

    print("\nFrequency-based suggestions:")
    print(model.frequency_search(word))

    print("\nBest correction:")
    print(model.correct_word(word))

    sentence = input("\nEnter a sentence: ")

    print("\nCorrected sentence:")
    print(model.correct_sentence(sentence))

    print("\nAutocorrect testing completed!")
