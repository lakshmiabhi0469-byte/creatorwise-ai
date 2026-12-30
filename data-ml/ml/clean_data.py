from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("CREATORWISE AI - DATA CLEANING")
print("=" * 50)

for file in RAW_DIR.iterdir():

    if file.suffix.lower() not in [".csv", ".txt"]:
        continue

    output_file = OUTPUT_DIR / f"{file.stem}_cleaned.csv"

    total = 0
    valid = 0
    rejected = 0

    with file.open(
        encoding="utf-8-sig", errors="replace", newline=""
    ) as source, output_file.open(
        "w", encoding="utf-8", newline=""
    ) as target:

        reader = csv.DictReader(source)

        writer = csv.writer(target)
        writer.writerow(["WordIndex", "likesCount", "word"])

        for row in reader:
            total += 1

            word = (row.get("word") or "").strip()

            try:
                index = int(row["WordIndex"])
                likes = int(row["likesCount"])
            except (ValueError, TypeError, KeyError):
                rejected += 1
                continue

            if not word or index < 1 or likes < 0:
                rejected += 1
                continue

            writer.writerow([index, likes, word.lower()])
            valid += 1

    print(f"\nDataset: {file.name}")
    print(f"Total rows: {total}")
    print(f"Valid rows: {valid}")
    print(f"Rejected rows: {rejected}")
    print(f"Saved: {output_file.name}")

print("\nData cleaning completed.")