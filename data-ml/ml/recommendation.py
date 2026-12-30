import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

product_path = BASE_DIR / "data/raw/products.csv"

influencer_path = (
    BASE_DIR / "data/processed/skincare_influencers_cleaned.csv"
)

output_path = (
    BASE_DIR / "data/optimized/influencer_recommendations.csv"
)

print("=" * 60)
print("CREATORWISE AI - PRODUCT RECOMMENDATION ENGINE")
print("=" * 60)

# Load datasets
products = pd.read_csv(product_path)
influencers = pd.read_csv(influencer_path)

print("Total Products:", len(products))
print("Total Influencers:", len(influencers))

# Display available products
print("\nAVAILABLE PRODUCTS")
print("-" * 60)

print(products[
    ["product_id", "product_name", "brand"]
].to_string(index=False))

# Select product
product_id = input("\nEnter Product ID: ").strip().upper()

selected = products[
    products["product_id"].str.upper() == product_id
]

if selected.empty:
    print("Invalid Product ID.")

else:
    product = selected.iloc[0]

    category = product["category"]
    product_name = product["product_name"]
    brand = product["brand"]

    print("\nSELECTED PRODUCT")
    print("-" * 60)
    print("Brand:", brand)
    print("Product:", product_name)
    print("Category:", category)

    country = input("\nEnter country code (IN): ").strip()

    # Filter influencers
    filtered = influencers[
        (influencers["category"].str.lower() == category.lower()) &
        (influencers["country_code"].str.lower() == country.lower())
    ].copy()

    if filtered.empty:
        print("No matching influencers found.")

    else:
        # Product-specific relevance
        keywords = ["sunscreen", "sun care", "spf"]

        def calculate_relevance(text):
            text = str(text).lower()

            if any(word in text for word in keywords):
                return 100
            elif "skin" in text:
                return 70
            else:
                return 40

        filtered["relevance_score"] = (
            filtered["specialization"]
            .apply(calculate_relevance)
        )

        # Engagement score
        filtered["engagement_score"] = (
            filtered["engagement_rate"].clip(upper=10) * 10
        )

        # Exclude flagged engagement from scoring
        filtered.loc[
            filtered["review_required"] == True,
            "engagement_score"
        ] = 0

        # Reach score
        filtered["reach_score"] = (
            filtered["followers"] /
            filtered["followers"].max()
        ) * 100

        # Final recommendation score
        filtered["recommendation_score"] = (
            filtered["relevance_score"] * 0.60 +
            filtered["engagement_score"] * 0.25 +
            filtered["reach_score"] * 0.15
        ).round(2)

        filtered["match_type"] = (
            filtered["relevance_score"].map({
                100: "Direct Match",
                70: "Related Match",
                40: "General Match"
            })
        )

        # Attach selected product information
        filtered["product_id"] = product_id
        filtered["product_name"] = product_name
        filtered["brand"] = brand

        # Rank influencers
        ranking = filtered.sort_values(
            "recommendation_score",
            ascending=False
        ).head(10)

        print("\nTOP 10 RECOMMENDATIONS")
        print("-" * 60)

        print(ranking[
            [
                "name",
                "followers",
                "match_type",
                "recommendation_score"
            ]
        ].to_string(index=False))

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        ranking.to_csv(output_path, index=False)

        print("\nSaved:", output_path.name)
        print("Recommendation completed!")