
import time

from src.autocomplete import Autocomplete
from src.feedback import (
    save_feedback,
    feedback_summary,
    algorithm_summary
)

model = Autocomplete()

prefix = input("Enter a word prefix: ").strip()

start = time.perf_counter()

suggestions = model.trie_search(prefix)

elapsed = (time.perf_counter() - start) * 1000

print("\nSuggestions:")

if not suggestions:
    print("No suggestions found.")
    raise SystemExit

for index, word in enumerate(suggestions, 1):
    print(f"{index}. {word}")

choice = int(
    input("\nSelect suggestion (0 to reject): ")
)

if choice < 0 or choice > len(suggestions):
    print("Invalid selection.")
    raise SystemExit

accepted = int(choice > 0)

suggestion = (
    suggestions[choice - 1]
    if accepted else suggestions[0]
)

rating = int(input("Rate the suggestions (1-5): "))

save_feedback(
    task="Autocomplete",
    algorithm="Trie Search",
    user_input=prefix,
    suggestion=suggestion,
    accepted=accepted,
    rating=rating,
    response_time_ms=elapsed
)

print("\nUSER EXPERIENCE SUMMARY")

for key, value in feedback_summary().items():
    print(f"{key}: {value}")

print("\nALGORITHM SUMMARY")
print(algorithm_summary().to_string(index=False))
