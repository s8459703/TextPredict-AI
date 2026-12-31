
import nltk
import pandas as pd
from pathlib import Path
from nltk.corpus import brown

# Download dataset
nltk.download("brown")

# Create dataset folder
output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

# Extract sentences and categories
records = []

for category in brown.categories():
    for sentence in brown.sents(categories=category):
        records.append({
            "category": category,
            "text": " ".join(sentence)
        })

# Create CSV dataset
df = pd.DataFrame(records)

output_file = output_dir / "text_dataset.csv"
df.to_csv(output_file, index=False)

print("Dataset downloaded successfully!")
print("Total records:", len(df))
print("Columns:", df.columns.tolist())
print("Saved to:", output_file)

print(df.head())
