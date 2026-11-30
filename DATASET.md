# Dataset Documentation — Smart Food Recommendation & Price Optimization

## Source & Provenance
- **Dataset:** Public GitHub archive of Bangalore restaurant & menu listings (`rahul08Yadav/Swiggy_restuarant_menu_scraping`: `Swiggy_menu_data.csv` and `Swiggy_restuarant_data.csv`).
- **Usage Note:** Publicly archived static CSV snapshot used strictly for educational portfolio and offline ML prototyping. No live scraping or bypassing of website restrictions was performed, and this does not represent Swiggy internal production data.

## Cleaning & Validation Summary
- **Raw Menu Rows:** 206,390 | **Raw Restaurant Rows:** 1,948
- **Clean Unique Restaurants:** 1,429 (`785` with numeric ratings, `644` labeled `"Too Few Ratings"` handled via Bayesian weighted rating with prior `m = 50`, global mean `3.993`).
- **Clean Menu Items:** 168,425 (after removing missing/non-positive prices and duplicates).
- **Merged Catalog:** **132,440 menu items** across **1,109 restaurants** in Bangalore.
- **Dish Price Distribution:** Median = **₹151.00**, Mean = **₹213.90**.

## Key Limitations
1. **No User-Interaction Logs:** The dataset contains no user IDs, click logs, or order histories. Consequently, **collaborative filtering was intentionally omitted** rather than fabricating synthetic user-item ratings.
2. **No Offline Relevance Labels:** True click/conversion labels are unavailable, so ranking evaluation uses structural proxy metrics (query token coherence, budget compliance, intra-list diversity, restaurant spread, and latency).
3. **Static Snapshot & Multi-Branch Deduplication:** Menu prices and offers reflect a historical snapshot. Additionally, `Swiggy_restuarant_data.csv` has 1,948 rows across 1,430 unique `res_name` (multi-branch chains), while `Swiggy_menu_data.csv` joins only on `res_name`; deduplication keeps the highest-reviewed branch per chain.
4. **No Explicit Repository License:** The upstream GitHub archive (`rahul08Yadav/Swiggy_restuarant_menu_scraping`) has no LICENSE file; raw CSVs are excluded from git redistribution via `.gitignore`.
