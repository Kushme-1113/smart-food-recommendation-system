# Technical Report — Smart Food Recommendation & Price Optimization

## 1. Executive Summary
We built an explainable food recommendation, price comparison, and unit-economics simulation application over **132,440 cleaned menu items** across **1,109 Bangalore restaurants**. Because genuine user-interaction logs are absent, we implemented a **TF-IDF Content-Based engine**, a **Cold-Start budget/rating recommender**, and a **Budget-Aware Hybrid Re-Ranker**—omitting collaborative filtering honestly and documenting the limitation.

## 2. Recommender Benchmark (8 Benchmark Queries, Top-10, Budget-Constrained)
| Mode | Query Token Coherence@10 | Budget Compliance (%) | Intra-List Diversity | Avg Unique Restaurants (Top-10) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (Selected)** | **1.0000** | **100.0%** | **0.4258** | **8.75** | **78.89** |
| Content-Based (TF-IDF) | 1.0000 | 100.0% | 0.4135 | 8.62 | 75.81 |
| Popularity Baseline | 0.0875 | 100.0% | 0.9132 | 5.00 | 79.17 |

*Interpretation:* Popularity achieves high diversity (`0.9132`) only because it ignores the user's dish query (`0.0875` coherence). The **Hybrid** ranker (`0.65 * cosine_sim + 0.25 * norm_bayesian_rating + 0.10 * budget_fit`) maintains **1.0000** query coherence and **100.0%** budget compliance while improving intra-list diversity (`0.4258` vs `0.4135`) and spreading recommendations across **8.75 unique restaurants** per top-10 list in **78.89 ms**.

## 3. Price Comparison & Simulated Unit Economics
- **Cross-Restaurant Price Comparison:** For `"biryani"`, the engine surfaces **3,757 matching listings across 504 restaurants** (`₹40` min, `₹210` median) and computes per-item savings vs median price.
- **Simulated Discount & Contribution-Margin Lab:** Under configurable assumptions (`22%` commission, `₹35` delivery cost, `₹15` customer delivery fee, `2%` payment gateway fee), a `₹250` order with a `10%` platform discount yields a **+₹5.00 contribution margin (2.0%)**, whereas a `15%` discount turns the order negative (`-₹7.50`), demonstrating minimum basket thresholds required to fund campus/student discounts sustainably.
