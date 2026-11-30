"""End-to-end execution pipeline for Smart Food Recommendation & Price Optimization."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import download_dataset, load_and_clean_data
from src.pricing_analysis import discount_sensitivity_grid
from src.recommender import FoodRecommender

BASE_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = BASE_DIR / "charts"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

BENCHMARK_QUERIES = [
    ("chicken biryani", 300.0),
    ("masala dosa", 150.0),
    ("paneer butter masala", 280.0),
    ("veg burger", 200.0),
    ("chocolate shake", 180.0),
    ("fried rice", 220.0),
    ("tandoori roti", 100.0),
    ("margherita pizza", 350.0),
]


def generate_charts(
    catalog: pd.DataFrame,
    eval_df: pd.DataFrame,
    sens_df: pd.DataFrame,
) -> None:
    """Generate and save EDA, recommendation benchmark, and margin simulation charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Dish Price Distribution (Capped at INR 800 for readability)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sub = catalog[catalog["price_inr"] <= 800]
    sns.histplot(sub["price_inr"], bins=40, kde=True, color="#2ca02c", ax=ax)
    ax.axvline(catalog["price_inr"].median(), color="#d62728", linestyle="--", label=f"Median: ₹{catalog['price_inr'].median():.0f}")
    ax.set_title("Menu Item Price Distribution (<= ₹800)")
    ax.set_xlabel("Dish Price (INR)")
    ax.set_ylabel("Count of Menu Items")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_dish_price_distribution.png", dpi=160)
    plt.close(fig)

    # 2. Recommender Mode Comparison (Coherence vs Diversity)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    melted = eval_df.melt(
        id_vars="mode",
        value_vars=["query_token_coherence_at_10", "intra_list_diversity"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="mode", y="Score", hue="Metric", ax=ax)
    ax.set_title("Recommender Comparison: Query Coherence@10 vs Intra-List Diversity")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_recommender_comparison.png", dpi=160)
    plt.close(fig)

    # 3. Simulated Contribution Margin Heatmap
    piv = sens_df.pivot(
        index="discount_pct", columns="order_value_inr", values="contribution_margin_inr"
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("Simulated Platform Contribution Margin (INR) by Basket Size & Discount %")
    ax.set_xlabel("Order Value (INR)")
    ax.set_ylabel("Platform Discount (%)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_simulated_margin_heatmap.png", dpi=160)
    plt.close(fig)


def run_pipeline() -> dict:
    """Execute cleaning, recommender evaluation, margin simulation, and save evidence."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    download_dataset()
    catalog, rest_clean, quality = load_and_clean_data()
    catalog.to_csv(PROCESSED_DIR / "clean_menu_catalog.csv", index=False)
    rest_clean.to_csv(PROCESSED_DIR / "clean_restaurants.csv", index=False)

    rec = FoodRecommender(catalog)
    eval_df = rec.evaluate_proxy_metrics(BENCHMARK_QUERIES)
    eval_df.to_csv(PROCESSED_DIR / "recommender_benchmark.csv", index=False)

    sample_biryani_stats, _ = rec.compare_dish_prices("biryani")
    sens_df = discount_sensitivity_grid()
    sens_df.to_csv(PROCESSED_DIR / "margin_sensitivity.csv", index=False)

    generate_charts(catalog, eval_df, sens_df)

    evidence = {
        "dataset": {
            "source": "Public GitHub Swiggy Bangalore Menu & Restaurant Archive (rahul08Yadav/Swiggy_restuarant_menu_scraping)",
            "license_note": "No explicit OSI/CC license in source repository; raw CSVs are excluded from git redistribution.",
            "multi_branch_dedup_note": "Raw restaurant file has 1,948 rows (1,947 unique res_name+Location) across 1,430 unique res_name; menu CSV joins only on res_name, so deduplication keeps the highest-reviewed branch per chain.",
            "collaborative_filtering_omitted_reason": "No genuine user-item click or order interaction logs are present in the dataset; fabricating synthetic user-interaction matrices was intentionally avoided.",
            "quality": quality,
        },
        "benchmark_limitation_note": "Proxy metrics across 8 sample queries check query coherence, budget compliance, diversity, and latency; 8 queries do NOT establish general recommendation accuracy without genuine user click/relevance labels.",
        "recommender_proxy_evaluation": eval_df.to_dict(orient="records"),
        "sample_price_comparison_biryani": sample_biryani_stats,
        "simulated_unit_economics_note": "Simulated contribution-margin model using configurable assumptions (22% commission, ₹35 delivery cost, ₹15 customer fee, 2% PG fee).",
    }

    with open(BASE_DIR / "evidence.json", "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    return evidence


if __name__ == "__main__":
    ev = run_pipeline()
    print("Project 3 Pipeline Complete!")
    print(pd.DataFrame(ev["recommender_proxy_evaluation"]).to_string(index=False))
