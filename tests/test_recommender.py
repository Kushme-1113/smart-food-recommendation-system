"""Automated tests for Smart Food Recommendation & Price Optimization."""

from pathlib import Path
import sys
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import _clean_cuisines
from src.pricing_analysis import simulate_order_unit_economics
from src.recommender import FoodRecommender


def test_clean_cuisines_strips_scraped_status_prefixes():
    assert _clean_cuisines("pens next at 7 am, todaySouth Indian, North Indian") == "South Indian, North Indian"
    assert _clean_cuisines("estaurant ClosedSouth Indian, Andhra") == "South Indian, Andhra"
    assert _clean_cuisines("pens next at 11 am, TuesdayMaharashtrian") == "Maharashtrian"


def _sample_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"item_id": 0, "res_name": "Spice Hub", "cuisines_text": "North Indian, Biryani", "rating": 4.3, "rating_count_min": 500, "bayesian_rating": 4.28, "cost_for_2_inr": 400.0, "area": "HSR", "offer_text": "20% off", "food_category": "Biryani", "dish_name": "Chicken Dum Biryani", "price_inr": 240.0},
            {"item_id": 1, "res_name": "Spice Hub", "cuisines_text": "North Indian, Biryani", "rating": 4.3, "rating_count_min": 500, "bayesian_rating": 4.28, "cost_for_2_inr": 400.0, "area": "HSR", "offer_text": "20% off", "food_category": "Biryani", "dish_name": "Veg Paneer Biryani", "price_inr": 210.0},
            {"item_id": 2, "res_name": "Udupi Sagar", "cuisines_text": "South Indian", "rating": 4.1, "rating_count_min": 200, "bayesian_rating": 4.08, "cost_for_2_inr": 200.0, "area": "Indiranagar", "offer_text": "No offer", "food_category": "Dosa", "dish_name": "Masala Dosa", "price_inr": 80.0},
            {"item_id": 3, "res_name": "Dosa Plaza", "cuisines_text": "South Indian", "rating": 3.9, "rating_count_min": 100, "bayesian_rating": 3.93, "cost_for_2_inr": 250.0, "area": "HSR", "offer_text": "10% off", "food_category": "Dosa", "dish_name": "Butter Masala Dosa", "price_inr": 110.0},
            {"item_id": 4, "res_name": "Burger Barn", "cuisines_text": "Fast Food, Burgers", "rating": 4.0, "rating_count_min": 150, "bayesian_rating": 4.0, "cost_for_2_inr": 350.0, "area": "Koramangala", "offer_text": "No offer", "food_category": "Burgers", "dish_name": "Crispy Veg Burger", "price_inr": 140.0},
        ]
    )


def test_search_and_budget_filter():
    rec = FoodRecommender(_sample_catalog())
    res = rec.search(query="dosa", max_price=90.0)
    assert len(res) == 1
    assert res.iloc[0]["res_name"] == "Udupi Sagar"


def test_content_and_hybrid_recommendation_with_explanation():
    rec = FoodRecommender(_sample_catalog())
    recs = rec.recommend("chicken biryani", max_price=250.0, top_k=3, mode="hybrid")
    assert not recs.empty
    assert recs.iloc[0]["dish_name"] == "Chicken Dum Biryani"
    assert (recs["price_inr"] <= 250.0).all()
    assert "explanation" in recs.columns


def test_cold_start_and_impossible_budget_edge_case():
    rec = FoodRecommender(_sample_catalog())
    cs = rec.recommend_cold_start(max_price=150.0, top_k=5)
    assert not cs.empty
    assert (cs["price_inr"] <= 150.0).all()

    empty = rec.recommend("chicken biryani", max_price=1.0)
    assert empty.empty


def test_price_comparison_and_margin_simulation():
    prev_cow = pd.options.mode.copy_on_write
    pd.options.mode.copy_on_write = True
    try:
        rec = FoodRecommender(_sample_catalog())
        stats, comp = rec.compare_dish_prices("Dosa", area="HSR")
        assert stats["min_price_inr"] == 110.0
        assert len(comp) == 1
        stats_all, comp_all = rec.compare_dish_prices("Dosa")
        assert stats_all["min_price_inr"] == 80.0
        assert stats_all["max_price_inr"] == 110.0
        assert len(comp_all) == 2
    finally:
        pd.options.mode.copy_on_write = prev_cow

    sim = simulate_order_unit_economics(
        order_value_inr=250.0,
        commission_pct=22.0,
        platform_discount_pct=10.0,
        delivery_cost_inr=35.0,
        customer_delivery_fee_inr=15.0,
        payment_gateway_pct=2.0,
    )
    # Rev: 55 + 15 = 70; Cost: 25 + 35 + 5 = 65 => Margin = +5.0
    assert sim["contribution_margin_inr"] == pytest.approx(5.0)
