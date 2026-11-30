"""Interactive Streamlit UI for Smart Food Recommendation & Price Optimization."""

from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.pricing_analysis import discount_sensitivity_grid, simulate_order_unit_economics
from src.recommender import FoodRecommender

CATALOG_PATH = BASE_DIR / "data" / "processed" / "clean_menu_catalog.csv"
DEMO_CATALOG_PATH = BASE_DIR / "demo_data" / "synthetic_menu_catalog.csv"

st.set_page_config(
    page_title="Smart Food Recommendation & Price Optimization",
    page_icon="🍽️",
    layout="wide",
)

st.title("Smart Food Recommendation & Price Optimization")

if CATALOG_PATH.exists():
    active_path = CATALOG_PATH
    is_synthetic = False
    st.caption(
        "Full Local Mode (132,440-item cleaned archive) | Explainable TF-IDF & Cold-Start "
        "Recommender + Price Comparison + Simulated Unit Economics"
    )
elif DEMO_CATALOG_PATH.exists():
    active_path = DEMO_CATALOG_PATH
    is_synthetic = True
    st.info(
        "**Synthetic Public Demo Mode:** To respect third-party data permissions, this hosted "
        "preview uses a **synthetic** 1,200-item catalog across 50 synthetic restaurants "
        "(zero scraped platform data). All TF-IDF recommendation, cold-start, price-comparison, "
        "and margin simulation algorithms run identically to the offline benchmark."
    )
else:
    st.error("Catalog not found. Run `python3 -m src.pipeline` or restore `demo_data/synthetic_menu_catalog.csv`.")
    st.stop()


@st.cache_resource
def load_recommender(path_str: str, _version: int = 2) -> FoodRecommender:
    df = pd.read_csv(path_str)
    return FoodRecommender(df)


rec = load_recommender(str(active_path), _version=2)
catalog = rec.catalog

# Sidebar Filters
st.sidebar.header("Preferences & Budget")
budget = st.sidebar.slider("Max Dish Budget (INR)", 50, 1000, 250, 25)
min_rating = st.sidebar.slider("Minimum Bayesian Rating", 3.0, 4.5, 3.8, 0.1)
areas = ["All"] + sorted(catalog["area"].dropna().unique().tolist())
selected_area = st.sidebar.selectbox("Area", areas)
cuisines = ["All"] + sorted(
    {c.strip() for row in catalog["cuisines_text"].dropna() for c in str(row).split(",") if c.strip()}
)
selected_cuisine = st.sidebar.selectbox("Cuisine Preference", cuisines)
mode = st.sidebar.selectbox("Ranking Mode", ["hybrid", "content", "popularity"])

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Smart Recommendations",
        "Dish & Restaurant Search",
        "Price Comparison",
        "Discount & Margin Simulator",
    ]
)

with tab1:
    st.subheader("Explainable Dish Recommendations")
    seed_query = st.text_input(
        "What are you craving? (Leave blank for Cold-Start recommendations)",
        value="chicken biryani",
    )
    recs = rec.recommend(
        seed_query=seed_query,
        max_price=float(budget),
        min_rating=float(min_rating),
        area=selected_area,
        cuisine_filter=selected_cuisine,
        top_k=10,
        mode=mode,
    )
    if recs.empty:
        st.warning("No matching dishes found under the current budget/area filters. Try increasing the budget.")
    else:
        st.dataframe(
            recs[
                [
                    "dish_name",
                    "res_name",
                    "area",
                    "price_inr",
                    "bayesian_rating",
                    "score",
                    "explanation",
                ]
            ],
            use_container_width=True,
        )

with tab2:
    st.subheader("Search Restaurants & Menu Items")
    q = st.text_input("Search keyword (dish, restaurant, or category)", value="dosa")
    res = rec.search(
        query=q,
        max_price=float(budget),
        area=selected_area,
        cuisine_filter=selected_cuisine,
        top_k=25,
    )
    st.write(f"Found {len(res)} top matches (capped at 25):")
    st.dataframe(res, use_container_width=True)

with tab3:
    st.subheader("Transparent Cross-Restaurant Price Comparison")
    comp_dish = st.text_input("Compare prices for dish:", value="Masala Dosa")
    stats, comp_df = rec.compare_dish_prices(comp_dish, area=selected_area, top_n=20)
    if stats.get("count", 1) == 0 or comp_df.empty:
        st.info("No matching listings found.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Listings Found", stats["matching_listings"])
        c2.metric("Lowest Price", f"₹{stats['min_price_inr']:.0f}")
        c3.metric("Median Price", f"₹{stats['median_price_inr']:.0f}")
        c4.metric("Highest Price", f"₹{stats['max_price_inr']:.0f}")
        st.dataframe(comp_df, use_container_width=True)

with tab4:
    st.subheader("Simulated Discount & Contribution-Margin Lab")
    st.warning(
        "This unit-economics calculator is a transparent simulation using editable assumptions, "
        "not internal Swiggy financial data."
    )
    col1, col2, col3 = st.columns(3)
    ov = col1.number_input("Order Value (INR)", min_value=50.0, max_value=2000.0, value=250.0, step=25.0)
    comm = col2.slider("Restaurant Commission (%)", 10.0, 30.0, 22.0, 1.0)
    disc = col3.slider("Platform Discount (%)", 0.0, 30.0, 10.0, 1.0)

    sim = simulate_order_unit_economics(
        order_value_inr=ov, commission_pct=comm, platform_discount_pct=disc
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Gross Commission", f"₹{sim['gross_commission_inr']:.2f}")
    m2.metric("Platform Discount Cost", f"₹{sim['platform_discount_cost_inr']:.2f}")
    m3.metric(
        "Contribution Margin / Order",
        f"₹{sim['contribution_margin_inr']:.2f}",
        delta=f"{sim['contribution_margin_pct']:.1f}%",
    )

    grid = discount_sensitivity_grid(commission_pct=comm)
    piv = grid.pivot(
        index="discount_pct", columns="order_value_inr", values="contribution_margin_inr"
    )
    fig = px.imshow(
        piv.values,
        x=[f"₹{int(c)}" for c in piv.columns],
        y=[f"{int(r)}%" for r in piv.index],
        text_auto=".1f",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        title="Contribution Margin (INR) Sensitivity: Basket Size vs Discount %",
    )
    fig.update_layout(xaxis_title="Order Value", yaxis_title="Platform Discount %")
    st.plotly_chart(fig, use_container_width=True)
