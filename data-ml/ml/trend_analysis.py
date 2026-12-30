from pathlib import Path
import csv
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "reports" / "keywords"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Common words to exclude from keyword analysis
STOP_WORDS = {
    "the", "a", "an", "and", "or", "is", "are",
    "was", "were", "to", "of", "in", "on", "for",
    "with", "it", "this", "that", "i", "you",
    "we", "they", "my", "your", "at", "by",
    "from", "as", "be", "have", "has", "but",
    "our", "more", "their", "can", "about",
    "how", "what", "all", "not", "one",
    "her", "his", "who", "now", "thank",
    "time", "day", "link", "bio", "new",
    "get", "its", "also", "just", "out",
    "will", "been", "when", "where",
    "why", "there", "some", "them",
    "these", "those", "than", "into",
    "would", "could", "should", "very",
    "only", "then", "here"
}

print("CREATORWISE AI - KEYWORD INTELLIGENCE")
print("=" * 55)

files = sorted(INPUT_DIR.glob("*_cleaned.csv"))

if not files:
    print("No cleaned datasets found.")
    raise SystemExit(1)

for file in files:

    keywords = defaultdict(lambda: [0, 0])

    with file.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            word = row["word"].strip().lower()
            likes = int(row["likesCount"])

            # Remove short and common words
            if len(word) < 3 or word in STOP_WORDS:
                continue

            # Keep alphabetic keywords only
            if not word.isalpha():
                continue

            keywords[word][0] += 1
            keywords[word][1] += likes

    results = []

    for word, values in keywords.items():

        frequency = values[0]
        average_likes = values[1] / frequency

        results.append([
            word,
            frequency,
            round(average_likes, 2)
        ])

    # Sort by frequency, highest first
    results.sort(key=lambda x: (-x[1], x[0]))

    output_file = OUTPUT_DIR / f"{file.stem}_keywords.csv"

    with output_file.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Keyword",
            "Frequency",
            "Average_Likes"
        ])

        writer.writerows(results)

    print(f"\nDataset: {file.name}")
    print(f"Unique keywords: {len(results)}")

    print("\nTop 10 keywords:")

    for rank, item in enumerate(results[:10], start=1):

        print(
            f"{rank}. {item[0]} | "
            f"Frequency: {item[1]} | "
            f"Average likes: {item[2]}"
        )

    print(f"\nReport saved: {output_file.name}")

print("\nKeyword analysis completed.")