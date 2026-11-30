"""Explainable Content-Based, Cold-Start, and Hybrid Food Recommendation Engine."""

import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FoodRecommender:
    """Content-based and budget-aware hybrid food recommender with cold-start support."""

    def __init__(self, catalog: pd.DataFrame) -> None:
        self.catalog = catalog.copy().reset_index(drop=True)
        self.catalog["soup"] = (
            self.catalog["dish_name"].fillna("")
            + " "
            + self.catalog["food_category"].fillna("")
            + " "
            + self.catalog["cuisines_text"].fillna("")
        )
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=8000, stop_words="english"
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.catalog["soup"])

        r_min = float(self.catalog["bayesian_rating"].min())
        r_max = float(self.catalog["bayesian_rating"].max())
        self.catalog["norm_rating"] = (
            (self.catalog["bayesian_rating"] - r_min) / (r_max - r_min + 1e-9)
        )

    def _apply_filters(
        self,
        max_price: Optional[float] = None,
        min_rating: Optional[float] = None,
        area: Optional[str] = None,
        cuisine_filter: Optional[str] = None,
    ) -> np.ndarray:
        mask = np.ones(len(self.catalog), dtype=bool)
        if max_price is not None:
            mask = mask & (self.catalog["price_inr"].to_numpy() <= float(max_price))
        if min_rating is not None:
            mask = mask & (self.catalog["bayesian_rating"].to_numpy() >= float(min_rating))
        if area and area != "All":
            a_low = area.strip().lower()
            mask = mask & np.fromiter(
                (a_low in str(x).lower() for x in self.catalog["area"]),
                dtype=bool,
                count=len(self.catalog),
            )
        if cuisine_filter and cuisine_filter != "All":
            c_low = cuisine_filter.strip().lower()
            mask = mask & np.fromiter(
                (
                    (c_low in str(c).lower()) or (c_low in str(f).lower())
                    for c, f in zip(self.catalog["cuisines_text"], self.catalog["food_category"])
                ),
                dtype=bool,
                count=len(self.catalog),
            )
        return mask

    def search(
        self,
        query: str = "",
        max_price: Optional[float] = None,
        area: Optional[str] = None,
        cuisine_filter: Optional[str] = None,
        top_k: int = 20,
    ) -> pd.DataFrame:
        """Search restaurants and dishes with preference and budget filters."""
        mask = self._apply_filters(max_price=max_price, area=area, cuisine_filter=cuisine_filter)
        if query and query.strip():
            q_low = query.strip().lower()
            q_mask = np.fromiter(
                (
                    (q_low in str(d).lower()) or (q_low in str(r).lower()) or (q_low in str(f).lower())
                    for d, r, f in zip(
                        self.catalog["dish_name"],
                        self.catalog["res_name"],
                        self.catalog["food_category"],
                    )
                ),
                dtype=bool,
                count=len(self.catalog),
            )
            mask = mask & q_mask

        sub = self.catalog[mask].sort_values(
            ["bayesian_rating", "price_inr"], ascending=[False, True]
        )
        return sub.head(top_k)[
            [
                "item_id",
                "dish_name",
                "food_category",
                "res_name",
                "area",
                "price_inr",
                "bayesian_rating",
                "cuisines_text",
                "offer_text",
            ]
        ].reset_index(drop=True)

    def recommend(
        self,
        seed_query: str,
        max_price: Optional[float] = None,
        min_rating: Optional[float] = None,
        area: Optional[str] = None,
        cuisine_filter: Optional[str] = None,
        top_k: int = 10,
        mode: str = "hybrid",
    ) -> pd.DataFrame:
        """Recommend dishes using content-based, popularity, or budget-aware hybrid ranking."""
        if not seed_query or not seed_query.strip():
            return self.recommend_cold_start(
                max_price=max_price or 300.0,
                preferred_cuisines=[cuisine_filter] if cuisine_filter and cuisine_filter != "All" else None,
                area=area,
                top_k=top_k,
            )

        mask = self._apply_filters(
            max_price=max_price, min_rating=min_rating, area=area, cuisine_filter=cuisine_filter
        )
        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            return pd.DataFrame()

        q_vec = self.vectorizer.transform([seed_query.strip()])
        sims = cosine_similarity(q_vec, self.tfidf_matrix[valid_idx]).ravel()

        sub = self.catalog.iloc[valid_idx].copy()
        sub["similarity"] = np.round(sims, 4)

        if max_price and max_price > 0:
            sub["budget_fit"] = 1.0 - (sub["price_inr"] / float(max_price)).clip(0, 1) * 0.5
        else:
            sub["budget_fit"] = 0.5

        if mode == "content":
            sub["score"] = sub["similarity"]
        elif mode == "popularity":
            sub["score"] = sub["norm_rating"]
        else:  # hybrid
            sub["score"] = (
                0.65 * sub["similarity"]
                + 0.25 * sub["norm_rating"]
                + 0.10 * sub["budget_fit"]
            )

        # Keep diverse restaurants (max 2 dishes per restaurant in top_k)
        sub = sub.sort_values("score", ascending=False)
        selected_rows = []
        rest_counts: Dict[str, int] = {}
        for _, row in sub.iterrows():
            rname = row["res_name"]
            if rest_counts.get(rname, 0) >= 2:
                continue
            rest_counts[rname] = rest_counts.get(rname, 0) + 1
            selected_rows.append(row)
            if len(selected_rows) >= top_k:
                break

        out = pd.DataFrame(selected_rows).reset_index(drop=True)
        if out.empty:
            return out

        budget_txt = f"Under ₹{int(max_price)} budget" if max_price else "No budget cap"
        out["explanation"] = out.apply(
            lambda r: (
                f"Text match sim={r['similarity']:.2f} ({r['food_category']}) | "
                f"Bayesian rating {r['bayesian_rating']:.2f}★ | {budget_txt}"
            ),
            axis=1,
        )
        return out[
            [
                "item_id",
                "dish_name",
                "food_category",
                "res_name",
                "area",
                "price_inr",
                "bayesian_rating",
                "similarity",
                "score",
                "explanation",
            ]
        ]

    def recommend_cold_start(
        self,
        max_price: float = 250.0,
        preferred_cuisines: Optional[List[str]] = None,
        area: Optional[str] = None,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Cold-start recommendations for new users without dish history."""
        mask = self._apply_filters(max_price=max_price, area=area)
        if preferred_cuisines:
            c_pat = "|".join([c.strip() for c in preferred_cuisines if c and c != "All"])
            if c_pat:
                mask = mask & (
                    self.catalog["cuisines_text"].str.contains(c_pat, case=False, na=False)
                    | self.catalog["food_category"].str.contains(c_pat, case=False, na=False)
                ).to_numpy(dtype=bool)

        sub = self.catalog[mask].copy()
        if sub.empty:
            return pd.DataFrame()

        # Value-for-money + Bayesian rating score
        sub["value_score"] = 0.7 * sub["norm_rating"] + 0.3 * (
            1.0 - (sub["price_inr"] / float(max_price)).clip(0, 1)
        )
        sub = sub.sort_values("value_score", ascending=False)

        # 1 dish per restaurant for cold-start variety
        out = sub.drop_duplicates(subset=["res_name"]).head(top_k).reset_index(drop=True)
        out["similarity"] = 0.0
        out["score"] = out["value_score"].round(4)
        out["explanation"] = out.apply(
            lambda r: (
                f"Cold-start popular pick ({r['bayesian_rating']:.2f}★) | "
                f"₹{int(r['price_inr'])} <= ₹{int(max_price)} budget"
            ),
            axis=1,
        )
        return out[
            [
                "item_id",
                "dish_name",
                "food_category",
                "res_name",
                "area",
                "price_inr",
                "bayesian_rating",
                "similarity",
                "score",
                "explanation",
            ]
        ]

    def compare_dish_prices(
        self, dish_keyword: str, area: Optional[str] = None, top_n: int = 15
    ) -> Tuple[Dict[str, object], pd.DataFrame]:
        """Transparent cross-restaurant price comparison for a given dish keyword."""
        if not dish_keyword or not dish_keyword.strip():
            return {"count": 0}, pd.DataFrame()

        kw_low = dish_keyword.strip().lower()
        mask = np.fromiter(
            (kw_low in str(d).lower() for d in self.catalog["dish_name"]),
            dtype=bool,
            count=len(self.catalog),
        )
        if area and area != "All":
            a_low = area.strip().lower()
            mask = mask & np.fromiter(
                (a_low in str(x).lower() for x in self.catalog["area"]),
                dtype=bool,
                count=len(self.catalog),
            )

        sub = self.catalog.loc[mask].copy()
        if sub.empty:
            return {"count": 0}, pd.DataFrame()

        med_price = float(sub["price_inr"].median())
        sub["savings_vs_median_inr"] = (med_price - sub["price_inr"]).round(2)
        sub = sub.sort_values(["price_inr", "bayesian_rating"], ascending=[True, False])

        stats = {
            "dish_keyword": dish_keyword.strip(),
            "matching_listings": int(len(sub)),
            "unique_restaurants": int(sub["res_name"].nunique()),
            "min_price_inr": float(sub["price_inr"].min()),
            "median_price_inr": round(med_price, 2),
            "max_price_inr": float(sub["price_inr"].max()),
        }
        cols = [
            "dish_name",
            "res_name",
            "area",
            "price_inr",
            "savings_vs_median_inr",
            "bayesian_rating",
            "offer_text",
        ]
        return stats, sub.head(top_n)[cols].reset_index(drop=True)

    def evaluate_proxy_metrics(
        self, benchmark_queries: List[Tuple[str, float]]
    ) -> pd.DataFrame:
        """Compare Popularity, Content-Based, and Hybrid modes on structural proxy metrics.

        Note: Because genuine user click/order logs are absent in this dataset,
        we evaluate metadata coherence, budget compliance, diversity, and latency
        rather than fabricating offline NDCG/Recall from synthetic labels.
        """
        rows = []
        for mode in ["popularity", "content", "hybrid"]:
            coherences = []
            diversities = []
            budget_hits = []
            unique_rests = []
            latencies = []

            for query, budget in benchmark_queries:
                t0 = time.perf_counter()
                recs = self.recommend(query, max_price=budget, top_k=10, mode=mode)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if recs.empty:
                    continue

                q_tokens = set(query.lower().split())
                hits = recs.apply(
                    lambda r: any(
                        tok in (str(r["dish_name"]) + " " + str(r["food_category"])).lower()
                        for tok in q_tokens
                    ),
                    axis=1,
                ).mean()
                coherences.append(float(hits))
                budget_hits.append(float((recs["price_inr"] <= budget).mean()))
                unique_rests.append(int(recs["res_name"].nunique()))

                # Intra-list diversity: 1 - average pairwise TF-IDF cosine similarity
                item_ids = recs["item_id"].values
                if len(item_ids) > 1:
                    vecs = self.tfidf_matrix[item_ids]
                    sim_mat = cosine_similarity(vecs)
                    triu = sim_mat[np.triu_indices_from(sim_mat, k=1)]
                    diversities.append(float(1.0 - np.mean(triu)))

            rows.append(
                {
                    "mode": mode,
                    "query_token_coherence_at_10": round(float(np.mean(coherences)), 4),
                    "budget_compliance_pct": round(float(np.mean(budget_hits)) * 100.0, 2),
                    "intra_list_diversity": round(float(np.mean(diversities)), 4),
                    "avg_unique_restaurants_in_top10": round(float(np.mean(unique_rests)), 2),
                    "avg_latency_ms": round(float(np.mean(latencies)), 2),
                }
            )
        return pd.DataFrame(rows)
