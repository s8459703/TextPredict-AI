
import time
import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from autocomplete import Autocomplete
from autocorrect import Autocorrect

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

sns.set_theme(style="whitegrid")

print("Loading NLP models...")

autocomplete = Autocomplete()
autocorrect = Autocorrect()


# -----------------------------------
# 1. Autocomplete test dataset
# -----------------------------------

valid_words = [
    word
    for word, frequency
    in autocomplete.vocabulary.items()
    if word.isalpha()
    and len(word) >= 5
    and frequency >= 5
]

sample_words = random.sample(
    valid_words,
    min(200, len(valid_words))
)

autocomplete_tests = [
    (word[:3], word)
    for word in sample_words
]


# -----------------------------------
# 2. Autocorrect test dataset
# -----------------------------------

autocorrect_tests = [
    ("recieve", "receive"),
    ("teh", "the"),
    ("freind", "friend"),
    ("langauge", "language"),
    ("beleive", "believe"),
    ("studnet", "student"),
    ("informaton", "information"),
    ("compoter", "computer"),
    ("lettter", "letter"),
    ("goverment", "government"),
    ("becuase", "because"),
    ("diffrent", "different"),
    ("importent", "important"),
    ("famliy", "family"),
    ("peopel", "people"),
    ("probem", "problem"),
    ("schoool", "school"),
    ("writting", "writing"),
    ("sucess", "success"),
    ("knowlege", "knowledge"),
    ("buisness", "business"),
    ("beautifull", "beautiful"),
    ("exampel", "example"),
    ("happend", "happened"),
    ("togther", "together"),
    ("anothr", "another"),
    ("sentnce", "sentence"),
    ("qustion", "question"),
    ("answr", "answer"),
    ("developmnt", "development")
]


# -----------------------------------
# 3. Evaluation function
# -----------------------------------

def evaluate_algorithm(
    name, task, algorithm, test_data
):

    top1 = 0
    top5 = 0
    reciprocal_rank = 0
    successful = 0
    response_times = []
    details = []

    total = len(test_data)

    if total == 0:
        raise ValueError("Test dataset is empty.")

    for query, expected in test_data:

        start = time.perf_counter()

        predictions = algorithm(query, limit=5)

        end = time.perf_counter()

        elapsed = (end - start) * 1000
        response_times.append(elapsed)

        # Autocorrect returns tuples.
        # Autocomplete returns strings.
        predictions = [
            item[0] if isinstance(item, tuple)
            else item
            for item in predictions
        ]

        if predictions:
            successful += 1

        correct_top1 = bool(
            predictions and predictions[0] == expected
        )

        correct_top5 = expected in predictions

        rank = 0

        if correct_top1:
            top1 += 1

        if correct_top5:
            top5 += 1
            rank = predictions.index(expected) + 1
            reciprocal_rank += 1 / rank

        details.append({
            "Task": task,
            "Algorithm": name,
            "Input": query,
            "Expected": expected,
            "Predictions": ", ".join(predictions),
            "Top_1_Correct": correct_top1,
            "Top_5_Correct": correct_top5,
            "Rank": rank,
            "Response_Time_ms": elapsed
        })

    result = {
        "Task": task,
        "Algorithm": name,
        "Test_Samples": total,
        "Top_1_Accuracy": round(top1 / total * 100, 2),
        "Top_5_Accuracy": round(top5 / total * 100, 2),
        "MRR": round(reciprocal_rank / total, 4),
        "Avg_Response_Time_ms": round(
            sum(response_times) / total, 4
        ),
        "Success_Rate": round(
            successful / total * 100, 2
        )
    }

    return result, details


# -----------------------------------
# 4. Evaluate all algorithms
# -----------------------------------

algorithms = [
    (
        "Prefix Search",
        "Autocomplete",
        autocomplete.prefix_search,
        autocomplete_tests
    ),
    (
        "Frequency Search",
        "Autocomplete",
        autocomplete.frequency_search,
        autocomplete_tests
    ),
    (
        "Trie Search",
        "Autocomplete",
        autocomplete.trie_search,
        autocomplete_tests
    ),
    (
        "Levenshtein",
        "Autocorrect",
        autocorrect.levenshtein_search,
        autocorrect_tests
    ),
    (
        "Damerau-Levenshtein",
        "Autocorrect",
        autocorrect.damerau_search,
        autocorrect_tests
    ),
    (
        "RapidFuzz Similarity",
        "Autocorrect",
        autocorrect.similarity_search,
        autocorrect_tests
    ),
    (
        "Frequency Correction",
        "Autocorrect",
        autocorrect.frequency_search,
        autocorrect_tests
    )
]

results = []
all_details = []

for name, task, function, tests in algorithms:

    print(f"\nEvaluating {name}...")

    result, details = evaluate_algorithm(
        name, task, function, tests
    )

    results.append(result)
    all_details.extend(details)


# -----------------------------------
# 5. Export evaluation results
# -----------------------------------

results_df = pd.DataFrame(results)

details_df = pd.DataFrame(all_details)

results_df.to_csv(
    OUTPUT_DIR / "evaluation_results.csv",
    index=False
)

details_df.to_csv(
    OUTPUT_DIR / "evaluation_details.csv",
    index=False
)

print("\n" + "=" * 60)
print("ALGORITHM EVALUATION RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))


# -----------------------------------
# 6. Generate evaluation charts
# -----------------------------------

chart_metrics = [
    (
        "Top_1_Accuracy",
        "Top-1 Accuracy (%)",
        "top1_accuracy"
    ),
    (
        "Top_5_Accuracy",
        "Top-5 Accuracy (%)",
        "top5_accuracy"
    ),
    (
        "Avg_Response_Time_ms",
        "Average Response Time (ms)",
        "response_time"
    ),
    (
        "MRR",
        "Mean Reciprocal Rank",
        "mrr_comparison"
    )
]

for task in ["Autocomplete", "Autocorrect"]:

    task_df = results_df[
        results_df["Task"] == task
    ]

    for metric, title, filename in chart_metrics:

        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=task_df,
            x=metric,
            y="Algorithm",
            hue="Algorithm",
            palette="viridis",
            legend=False
        )

        plt.title(f"{task} - {title}")
        plt.xlabel(title)
        plt.ylabel("Algorithm")

        if "Accuracy" in metric:
            plt.xlim(0, 100)

        elif metric == "MRR":
            plt.xlim(0, 1)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{task.lower()}_{filename}.png",
            dpi=300
        )

        plt.close()


# -----------------------------------
# 7. Identify best algorithms
# -----------------------------------

for task in ["Autocomplete", "Autocorrect"]:

    task_df = results_df[
        results_df["Task"] == task
    ]

    best = task_df.sort_values(
        ["Top_1_Accuracy", "MRR",
         "Avg_Response_Time_ms"],
        ascending=[False, False, True]
    ).iloc[0]

    fastest = task_df.loc[
        task_df["Avg_Response_Time_ms"].idxmin()
    ]

    print(f"\n{task.upper()}")
    print("Best ranked algorithm:", best["Algorithm"])
    print("Top-1 Accuracy:", best["Top_1_Accuracy"], "%")
    print("Fastest algorithm:", fastest["Algorithm"])
    print(
        "Response time:",
        fastest["Avg_Response_Time_ms"],
        "ms"
    )

print("\nEvaluation completed successfully!")
print("Results saved to:", OUTPUT_DIR)
