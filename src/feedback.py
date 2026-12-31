
import csv
import pandas as pd

from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEEDBACK_FILE = OUTPUT_DIR / "user_feedback.csv"

COLUMNS = [
    "timestamp",
    "task",
    "algorithm",
    "user_input",
    "suggestion",
    "accepted",
    "rating",
    "response_time_ms",
    "keystrokes_saved"
]


def initialize_feedback():

    if not FEEDBACK_FILE.exists():

        with open(
            FEEDBACK_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(COLUMNS)


def save_feedback(
    task,
    algorithm,
    user_input,
    suggestion,
    accepted,
    rating,
    response_time_ms
):

    initialize_feedback()

    if accepted not in (0, 1):
        raise ValueError("Accepted must be 0 or 1.")

    if not 1 <= rating <= 5:
        raise ValueError("Rating must be between 1 and 5.")

    keystrokes_saved = 0

    if (
        task.lower() == "autocomplete"
        and accepted == 1
        and suggestion.lower().startswith(
            user_input.lower()
        )
    ):

        keystrokes_saved = max(
            len(suggestion) - len(user_input),
            0
        )

    record = [
        datetime.now().isoformat(timespec="seconds"),
        task,
        algorithm,
        user_input,
        suggestion,
        accepted,
        rating,
        round(response_time_ms, 4),
        keystrokes_saved
    ]

    with open(
        FEEDBACK_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(record)

    print("Feedback saved successfully!")


def load_feedback():

    initialize_feedback()

    return pd.read_csv(
        FEEDBACK_FILE,
        keep_default_na=False
    )


def feedback_summary():

    df = load_feedback()

    if df.empty:

        return {
            "total_interactions": 0,
            "accepted_suggestions": 0,
            "rejected_suggestions": 0,
            "acceptance_rate": 0,
            "rejection_rate": 0,
            "average_rating": 0,
            "total_keystrokes_saved": 0,
            "average_response_time_ms": 0
        }

    total = len(df)

    accepted = int(df["accepted"].sum())

    rejected = total - accepted

    return {
        "total_interactions": total,
        "accepted_suggestions": accepted,
        "rejected_suggestions": rejected,
        "acceptance_rate": round(
            accepted / total * 100, 2
        ),
        "rejection_rate": round(
            rejected / total * 100, 2
        ),
        "average_rating": round(
            df["rating"].mean(), 2
        ),
        "total_keystrokes_saved": int(
            df["keystrokes_saved"].sum()
        ),
        "average_response_time_ms": round(
            df["response_time_ms"].mean(), 4
        )
    }


def algorithm_summary():

    df = load_feedback()

    if df.empty:
        return pd.DataFrame()

    summary = df.groupby(
        ["task", "algorithm"]
    ).agg(
        interactions=("accepted", "count"),
        acceptance_rate=("accepted", "mean"),
        average_rating=("rating", "mean"),
        average_response_time_ms=(
            "response_time_ms", "mean"
        ),
        keystrokes_saved=(
            "keystrokes_saved", "sum"
        )
    ).reset_index()

    summary["acceptance_rate"] *= 100

    return summary.round(2)


if __name__ == "__main__":

    initialize_feedback()

    print("=" * 45)
    print("TEXTPREDICT AI - USER FEEDBACK")
    print("=" * 45)

    for metric, value in feedback_summary().items():
        print(f"{metric}: {value}")

    print("\nFeedback system initialized!")
    print("File location:", FEEDBACK_FILE)
