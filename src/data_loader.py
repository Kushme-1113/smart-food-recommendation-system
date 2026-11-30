"""Data downloading, parsing, cleaning, and validation for Swiggy Menu & Restaurant data."""

import ast
from pathlib import Path
import re
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

DATASET_URLS = {
    "Swiggy_menu_data.csv": "https://raw.githubusercontent.com/rahul08Yadav/Swiggy_restuarant_menu_scraping/master/Swiggy_menu_data.csv",
    "Swiggy_restuarant_data.csv": "https://raw.githubusercontent.com/rahul08Yadav/Swiggy_restuarant_menu_scraping/master/Swiggy_restuarant_data.csv",
}


def download_dataset(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    """Download public Swiggy menu and restaurant CSV files if not present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in DATASET_URLS.items():
        dest = raw_dir / fname
        if dest.exists() and not force:
            continue
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def _parse_rupee(val: object) -> float:
    if pd.isna(val):
        return np.nan
    nums = re.findall(r"\d+(?:\.\d+)?", str(val).replace(",", ""))
    return float(nums[0]) if nums else np.nan


def _parse_rating(val: object) -> Tuple[float, int]:
    """Parse stringified list like \"['4.1*', '500+ ratings']\" into (rating, min_count)."""
    if pd.isna(val):
        return np.nan, 0
    try:
        parsed = ast.literal_eval(str(val))
        r_str = str(parsed[0]).replace("*", "").strip()
        c_str = str(parsed[1]) if len(parsed) > 1 else ""
        rating = float(r_str) if r_str not in {"--", "", "nan"} else np.nan
        c_nums = re.findall(r"\d+", c_str)
        count = int(c_nums[0]) if c_nums else 0
        return rating, count
    except Exception:
        return np.nan, 0


_CUISINE_PREFIX_RE = re.compile(
    r"^(?:O?pens\s+next\s+at\s+.*?(?:today|tomorrow|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|R?estaurant\s+Closed)\s*",
    re.IGNORECASE,
)


def _clean_cuisines(val: object) -> str:
    if pd.isna(val):
        return ""
    cleaned = _CUISINE_PREFIX_RE.sub("", str(val)).strip()
    return cleaned if cleaned else "General"


def _clean_location(val: object) -> str:
    if pd.isna(val):
        return "Bangalore"
    parts = [p.strip() for p in str(val).split(",") if p.strip()]
    if len(parts) == 2 and parts[0].lower() == parts[1].lower():
        return parts[0]
    return ", ".join(dict.fromkeys(parts)) if parts else "Bangalore"


def load_and_clean_data(raw_dir: Path = RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load, parse, deduplicate, and merge restaurant & menu datasets."""
    menu_raw = pd.read_csv(raw_dir / "Swiggy_menu_data.csv")
    rest_raw = pd.read_csv(raw_dir / "Swiggy_restuarant_data.csv")

    # Clean restaurants
    rest = rest_raw.copy()
    rest["res_name"] = rest["res_name"].astype(str).str.strip()
    rest["cost_for_2_inr"] = rest["cost_for_2"].apply(_parse_rupee)
    parsed_ratings = rest["rating_data"].apply(_parse_rating)
    rest["rating"] = [x[0] for x in parsed_ratings]
    rest["rating_count_min"] = [x[1] for x in parsed_ratings]
    rest["area"] = rest["Location"].apply(_clean_location)
    rest["cuisines_text"] = rest["res_type"].apply(_clean_cuisines)
    rest["offer_text"] = rest["Offer"].astype(str).str.strip()

    # Deduplicate restaurants by res_name (keep highest rating_count_min, then rating)
    rest_clean = (
        rest.sort_values(["rating_count_min", "rating"], ascending=[False, False])
        .drop_duplicates(subset=["res_name"])
        .reset_index(drop=True)
    )

    # Bayesian weighted rating (handles '--*' / Too Few Ratings gracefully)
    global_mean = float(rest_clean["rating"].dropna().mean())
    m_prior = 50.0
    rest_clean["bayesian_rating"] = np.where(
        rest_clean["rating"].notna(),
        (rest_clean["rating_count_min"] * rest_clean["rating"] + m_prior * global_mean)
        / (rest_clean["rating_count_min"] + m_prior),
        global_mean,
    ).round(3)

    # Clean menu items
    menu = menu_raw.copy()
    menu["res_name"] = menu["res_name"].astype(str).str.strip()
    menu["food_category"] = menu["Food_types"].astype(str).str.strip()
    menu["dish_name"] = menu["Cuisine_name"].astype(str).str.strip()
    menu["price_inr"] = menu["price"].apply(_parse_rupee)

    menu = menu.dropna(subset=["dish_name", "price_inr"])
    menu = menu[(menu["price_inr"] > 0) & (menu["price_inr"] <= 10000)].copy()
    menu = menu.drop_duplicates(subset=["res_name", "food_category", "dish_name"]).reset_index(
        drop=True
    )

    # Merge menu with restaurant metadata
    catalog = menu.merge(
        rest_clean[
            [
                "res_name",
                "cuisines_text",
                "rating",
                "rating_count_min",
                "bayesian_rating",
                "cost_for_2_inr",
                "area",
                "offer_text",
            ]
        ],
        on="res_name",
        how="inner",
    )
    catalog["item_id"] = np.arange(len(catalog))

    quality = {
        "raw_menu_rows": int(len(menu_raw)),
        "raw_restaurant_rows": int(len(rest_raw)),
        "clean_unique_restaurants": int(len(rest_clean)),
        "clean_menu_items": int(len(menu)),
        "merged_catalog_items": int(len(catalog)),
        "merged_restaurants": int(catalog["res_name"].nunique()),
        "restaurants_with_numeric_rating": int(rest_clean["rating"].notna().sum()),
        "restaurants_too_few_ratings": int(rest_clean["rating"].isna().sum()),
        "median_dish_price_inr": float(catalog["price_inr"].median()),
        "mean_dish_price_inr": round(float(catalog["price_inr"].mean()), 2),
        "global_mean_rating": round(global_mean, 3),
    }

    return catalog, rest_clean, quality
