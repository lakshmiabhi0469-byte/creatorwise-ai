from pathlib import Path
import csv
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

print("CREATORWISE AI - DATA QUALITY AUDIT")
print("=" * 55)

for file in sorted(RAW_DIR.iterdir()):

    if file.suffix.lower() not in [".csv", ".txt"]:
        continue

    counts = Counter()
    total = 0

    with file.open(
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            total += 1

            word = (row.get("word") or "").strip()

            if not word:
                counts["Missing word"] += 1
                continue

            try:
                index = int(row["WordIndex"])
                likes = int(row["likesCount"])

            except (ValueError, TypeError, KeyError):
                counts["Invalid number"] += 1
                continue

            if index < 1:
                counts["Invalid index"] += 1

            elif likes < 0:
                counts["Negative likes"] += 1

            else:
                counts["Valid rows"] += 1

    print(f"\nDataset: {file.name}")
    print(f"Total rows: {total}")

    for reason, number in counts.items():
        print(f"{reason}: {number}")

    print("-" * 55)

print("\nDataset audit completed.")