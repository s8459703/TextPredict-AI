
import json
import pandas as pd

from pathlib import Path
from collections import defaultdict, Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"


class TrieNode:

    def __init__(self):
        self.children = {}
        self.is_word = False
        self.frequency = 0


class Autocomplete:

    def __init__(self):

        with open(
            DATA_DIR / "vocabulary.json",
            "r",
            encoding="utf-8"
        ) as file:
            self.vocabulary = json.load(file)

        self.root = TrieNode()
        self.bigrams = defaultdict(Counter)

        self.build_trie()
        self.build_bigrams()

    # 1. Prefix-based autocomplete
    def prefix_search(self, prefix, limit=5):

        prefix = prefix.lower().strip()

        if not prefix:
            return []

        matches = [
            word for word in self.vocabulary
            if word.startswith(prefix)
        ]

        return sorted(matches)[:limit]

    # 2. Frequency-based autocomplete
    def frequency_search(self, prefix, limit=5):

        prefix = prefix.lower().strip()

        if not prefix:
            return []

        matches = [
            (word, frequency)
            for word, frequency
            in self.vocabulary.items()
            if word.startswith(prefix)
        ]

        matches.sort(
            key=lambda x: (-x[1], x[0])
        )

        return [
            word for word, frequency
            in matches[:limit]
        ]

    # 3. Build Trie structure
    def build_trie(self):

        for word, frequency in self.vocabulary.items():

            node = self.root

            for char in word:

                if char not in node.children:
                    node.children[char] = TrieNode()

                node = node.children[char]

            node.is_word = True
            node.frequency = frequency

    def trie_search(self, prefix, limit=5):

        prefix = prefix.lower().strip()

        if not prefix:
            return []

        node = self.root

        for char in prefix:

            if char not in node.children:
                return []

            node = node.children[char]

        results = []

        def collect_words(current_node, word):

            if current_node.is_word:
                results.append(
                    (word, current_node.frequency)
                )

            for char, child in current_node.children.items():
                collect_words(child, word + char)

        collect_words(node, prefix)

        results.sort(
            key=lambda x: (-x[1], x[0])
        )

        return [
            word for word, frequency
            in results[:limit]
        ]

    # 4. Bigram next-word prediction
    def build_bigrams(self):

        df = pd.read_csv(
            DATA_DIR / "cleaned_text.csv"
        )

        for sentence in df["text"].dropna():

            words = str(sentence).split()

            for first, second in zip(
                words, words[1:]
            ):
                self.bigrams[first][second] += 1

    def predict_next_word(self, text, limit=5):

        words = text.lower().strip().split()

        if not words:
            return []

        last_word = words[-1]

        predictions = self.bigrams.get(
            last_word, Counter()
        ).most_common(limit)

        return [
            word for word, frequency
            in predictions
        ]


if __name__ == "__main__":

    print("Loading autocomplete engine...")

    model = Autocomplete()

    print("\nTEXTPREDICT AI - AUTOCOMPLETE")
    print("=" * 45)

    print("Vocabulary size:", len(model.vocabulary))

    prefix = input("\nEnter a word prefix: ")

    print("\nPrefix-based suggestions:")
    print(model.prefix_search(prefix))

    print("\nFrequency-based suggestions:")
    print(model.frequency_search(prefix))

    print("\nTrie-based suggestions:")
    print(model.trie_search(prefix))

    text = input("\nEnter text for next-word prediction: ")

    print("\nNext-word predictions:")
    print(model.predict_next_word(text))

    print("\nAutocomplete testing completed!")
