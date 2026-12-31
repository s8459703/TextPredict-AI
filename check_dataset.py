
from pathlib import Path
import pandas as pd

data_folder = Path("data/raw")

print("=" * 50)
print("TEXTPREDICT AI - DATASET INSPECTION")
print("=" * 50)

files = [f for f in data_folder.rglob("*") if f.is_file()]

if not files:
    print("No dataset found in data/raw/")

for file in files:
    print(f"\nFile Name: {file.name}")
    print(f"File Type: {file.suffix}")
    print(f"File Size: {file.stat().st_size / 1024:.2f} KB")

    try:
        if file.suffix.lower() == ".csv":
            df = pd.read_csv(file)

            print("\nDataset Shape:", df.shape)
            print("\nColumn Names:", df.columns.tolist())
            print("\nFirst 5 Rows:")
            print(df.head())
            print("\nMissing Values:")
            print(df.isnull().sum())

        elif file.suffix.lower() == ".txt":
            with open(file, "r", encoding="utf-8",
                      errors="replace") as f:
                sample = f.read(1000)

            print("\nText Sample:")
            print(sample)

        else:
            print("File detected. Further inspection needed.")

    except Exception as e:
        print("Error:", e)

print("\nDataset inspection completed.")
