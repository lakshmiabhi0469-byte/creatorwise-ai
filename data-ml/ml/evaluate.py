from pathlib import Path
import csv

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

print("CREATORWISE AI - DATASET INSPECTION")
print("=" * 50)

for file in RAW_DIR.iterdir():
    if file.is_file():
        print(f"\nFile: {file.name}")
        print(f"Size: {file.stat().st_size / (1024 * 1024):.2f} MB")

        if file.suffix.lower() == ".csv":
            with file.open(
                encoding="utf-8-sig", errors="replace", newline=""
            ) as f:
                reader = csv.reader(f)
                print("Columns:", next(reader, []))
                print("First 5 rows:")

                for i, row in enumerate(reader):
                    if i == 5:
                        break
                    print(row)

        elif file.suffix.lower() == ".txt":
            with file.open(
                encoding="utf-8", errors="replace"
            ) as f:
                print("First 5 lines:")

                for i, line in enumerate(f):
                    if i == 5:
                        break
                    print(line.strip())

print("\nInspection completed.")