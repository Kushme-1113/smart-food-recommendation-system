# Smart Food Recommendation & Price Optimization

**Live Demo:** https://smart-food-recommendation-system-glnbqhetdx7s5lykzpgrrx.streamlit.app/ *(Synthetic 1,200-item catalog public demo — offline 132,440-item metrics preserved in `evidence.json`)*

An explainable food discovery, cross-restaurant price comparison, and simulated contribution-margin application built on **132,440 menu items** across **1,109 restaurants**.

## 1. Business Problem
Price-sensitive users (such as college students) struggle to find high-rated dishes within strict budgets across fragmented restaurant menus, while food-delivery platforms risk negative unit economics when applying blanket percentage discounts to low-AOV orders.

## 2. Project Objective
Deliver a fast, explainable content-based and cold-start food recommender with strict budget filtering, transparent cross-restaurant price comparison, and a simulated discount/contribution-margin sensitivity tool.

## 3. Dataset and Source
- **Source:** Public GitHub Swiggy Bangalore Menu & Restaurant Archive (`Swiggy_menu_data.csv`, `Swiggy_restuarant_data.csv`).
- **Scale:** 206,390 raw menu rows and 1,948 restaurant listings cleaned and merged into **132,440 menu items** across **1,109 restaurants** (median dish price `₹151`).
- See [DATASET.md](DATASET.md) for parsing, Bayesian rating smoothing, and limitations.

## 4. Technical Methodology
1. **Text & Metadata Vectorization:** Built an 8,000-feature bigram `TfidfVectorizer` over `dish_name + food_category + cuisines_text`.
2. **Bayesian Rating Smoothing:** Handled 644 `"Too Few Ratings"` restaurants via Bayesian prior (`m = 50`, global mean `3.993`).
3. **Hybrid Budget-Aware Ranking:** Combined TF-IDF cosine similarity (`0.65`), normalized Bayesian rating (`0.25`), and budget fit (`0.10`), capped at max 2 dishes per restaurant for variety, with human-readable explanation strings.
4. **Cold-Start & Price Comparison:** Added zero-history cold-start ranking and cross-restaurant price benchmarking (`savings_vs_median_inr`).
5. **Simulated Margin Lab:** Parameterized contribution-margin simulator across basket sizes (`₹150–₹500`) and discount levels (`0%–20%`).

## 5. Architecture
```mermaid
flowchart LR
    A[Menu & Restaurant CSVs] --> B[Price & Rating Parser]
    B --> C[Merged Catalog 132.4k Items]
    C --> D[TF-IDF Vectorizer]
    C --> E[Cold-Start & Price Comparator]
    D --> F[Hybrid Budget-Aware Ranker]
    F & E --> G[Explainable Streamlit UI]
    G --> H[Simulated Margin Sensitivity Lab]
```

## 6. Model Evaluation (8 Structural Sanity Queries)
| Mode | Coherence@10 | Budget Compliance | Intra-List Diversity | Unique Restaurants | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid** | **1.0000** | **100.0%** | **0.2975** | **9.00** | **79.24** |
| Content-Based | 1.0000 | 100.0% | 0.2921 | 9.00 | 75.53 |
| Popularity | 0.0875 | 100.0% | 0.9210 | 5.00 | 79.22 |

*Limitation:* Genuine user click/order logs are unavailable, so collaborative filtering was omitted and offline NDCG/Recall was not fabricated. **These eight benchmark queries are structural sanity checks (testing query coherence, budget compliance, diversity, and latency), NOT a measure of general recommendation accuracy.**

## 7. Key Findings
- Hybrid ranking achieves `1.0000` query coherence and `100%` budget compliance in `79.24 ms` average latency while diversifying across `9.00` unique restaurants per top-10 list.
- Cross-restaurant comparison on `"biryani"` (`3,757` listings, `504` restaurants) shows a wide spread (`₹40` min vs `₹210` median), enabling transparent budget discovery.
- Simulated unit economics show `10%` platform discounts remain marginally positive (`+₹5.00`) at `₹250` AOV under `22%` commission and `₹35` delivery cost, highlighting why minimum order values matter.

## 8. Dashboard & Charts
![Smart Food Recommendation Streamlit UI](charts/04_dashboard_preview.png)

- `charts/04_dashboard_preview.png` — Live Streamlit Recommender & Margin Simulator UI
- `charts/01_dish_price_distribution.png` — Menu item price distribution (median `₹151`)
- `charts/02_recommender_comparison.png` — Coherence@10 vs Intra-List Diversity across modes
- `charts/03_simulated_margin_heatmap.png` — Simulated contribution margin heatmap

## 9. Installation Instructions
```bash
pip install -r requirements.txt
python3 -m src.pipeline
pytest -v
streamlit run app/app.py
```

## 10. Limitations
- Absence of user-level interaction logs prevents collaborative filtering and true offline NDCG evaluation; the 8 benchmark queries are structural sanity checks only.
- Static public Bangalore snapshot (not internal Swiggy data); prices/offers may differ from live menus.
- Restaurant-name deduplication: `Swiggy_restuarant_data.csv` lists 1,948 rows across 1,430 unique `res_name` (multi-branch chains), while `Swiggy_menu_data.csv` joins only on `res_name`, so deduplication retains the highest-reviewed branch per chain.
- Unit-economics calculator uses explicit assumptions, not internal Swiggy financial data.

## 11. Future Improvements
- Log implicit clicks/add-to-cart events to train a two-stage retrieval + LightGBM Learning-to-Rank model.
- Add embedding-based semantic search (e.g., `sentence-transformers`) for typo-tolerant dish discovery.
