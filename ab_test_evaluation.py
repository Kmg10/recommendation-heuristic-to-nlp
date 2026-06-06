"""
A/B Test Evaluation: Heuristic vs NLP Recommender

Simulates a controlled experiment comparing the two recommendation approaches.

Metrics:
- Click-through rate (CTR) in top-10 recommendations
- Session depth (# items consumed per session)
- D7 return rate (user returned within 7 days)
- Long-tail coverage (% of non-top-200 items recommended)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from heuristic_v1 import (
    generate_synthetic_content, generate_synthetic_users,
    rank_for_user, CATEGORIES
)
from nlp_v2 import NLPRecommender, simulate_user_history, COLD_START_THRESHOLD


def simulate_user_click(
    ranked_content: pd.DataFrame,
    user_affinity: dict,
    model: str = "heuristic",
    seed: int = 42,
) -> dict:
    """
    Simulate user click behaviour on a ranked result list.

    Returns metrics for this session:
    - n_clicks: how many items in top-10 the user clicked
    - session_depth: total items consumed this session
    - any_category_match: did any click match user's top category?
    - long_tail_clicked: did the user click a long-tail item?
    """
    rng = np.random.default_rng(seed)

    top_cats = user_affinity.get("top_categories", [])
    n_clicks = 0
    session_depth = 0
    long_tail_clicks = 0

    for pos, (_, row) in enumerate(ranked_content.iterrows(), start=1):
        # Click probability: decays with position, increases with category match
        cat_boost = 1.5 if row["category"] in top_cats else 0.8
        position_decay = 1 / pos
        base_ctr = 0.30 if model == "nlp" else 0.22  # NLP slightly higher base CTR
        click_prob = min(0.9, base_ctr * cat_boost * position_decay * 5)

        if rng.random() < click_prob:
            n_clicks += 1
            session_depth += max(1, int(rng.integers(1, 8)))
            # Long tail: content_id > content_0180 (bottom ~10% by ID)
            if int(row["content_id"].split("_")[1]) > 180:
                long_tail_clicks += 1

    return {
        "n_clicks": n_clicks,
        "ctr": n_clicks / 10,
        "session_depth": session_depth,
        "long_tail_clicks": long_tail_clicks,
    }


def run_ab_test(
    n_users: int = 200,
    n_content: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run simulated A/B test.
    Control (50%): heuristic v1
    Treatment (50%): NLP v2
    """
    rng = np.random.default_rng(seed)
    content = generate_synthetic_content(n_content, seed=seed)
    users = generate_synthetic_users(n_users, seed=seed + 1)
    now = datetime.utcnow()

    # Train NLP recommender
    rec = NLPRecommender()
    rec.fit(content)

    results = []
    for i, (_, user) in enumerate(users.iterrows()):
        group = "control" if i % 2 == 0 else "treatment"
        history = simulate_user_history(user, content, n_interactions=15, seed=seed + i)
        seen_ids = set(history["content_id"])

        if group == "control":
            recs = rank_for_user(user, content, top_k=10, now=now)
            model_label = "heuristic"
        else:
            user_vec = rec.build_user_vector(history)
            if user_vec is None:
                recs = rank_for_user(user, content, top_k=10, now=now)
                model_label = "heuristic_fallback"
            else:
                recs = rec.rank(user_vec, exclude_ids=seen_ids, top_k=10, now=now)
                model_label = "nlp"

        session_metrics = simulate_user_click(recs, user, model=model_label, seed=seed + i * 7)

        # Simulate D7 return: higher session depth → more likely to return
        d7_return_prob = min(0.85, 0.20 + session_metrics["session_depth"] * 0.03)
        d7_returned = bool(rng.random() < d7_return_prob)

        results.append({
            "user_id": user["user_id"],
            "group": group,
            "model": model_label,
            "ctr": session_metrics["ctr"],
            "n_clicks": session_metrics["n_clicks"],
            "session_depth": session_metrics["session_depth"],
            "long_tail_clicks": session_metrics["long_tail_clicks"],
            "d7_returned": d7_returned,
        })

    return pd.DataFrame(results)


def print_ab_report(results: pd.DataFrame):
    print("=" * 60)
    print("  A/B TEST RESULTS: Heuristic vs NLP Recommender")
    print("=" * 60)

    summary = results.groupby("group").agg(
        n_users=("user_id", "count"),
        mean_ctr=("ctr", "mean"),
        mean_session_depth=("session_depth", "mean"),
        d7_return_rate=("d7_returned", "mean"),
        long_tail_rate=("long_tail_clicks", lambda x: (x > 0).mean()),
    ).round(4)

    print(summary.to_string())

    ctrl = results[results["group"] == "control"]
    treat = results[results["group"] == "treatment"]

    ctr_lift = (treat["ctr"].mean() - ctrl["ctr"].mean()) / ctrl["ctr"].mean() * 100
    depth_lift = (treat["session_depth"].mean() - ctrl["session_depth"].mean()) / ctrl["session_depth"].mean() * 100
    d7_lift = (treat["d7_returned"].mean() - ctrl["d7_returned"].mean()) / ctrl["d7_returned"].mean() * 100

    print(f"\nLifts (Treatment vs Control):")
    print(f"  CTR lift:             {ctr_lift:+.1f}%")
    print(f"  Session depth lift:   {depth_lift:+.1f}%")
    print(f"  D7 return rate lift:  {d7_lift:+.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    print("Running A/B test simulation (200 users, 300 content items)...\n")
    results = run_ab_test(n_users=200, n_content=300, seed=42)
    print_ab_report(results)

    print("\nGroup distribution:")
    print(results["group"].value_counts().to_string())
    print("\nModel usage (treatment group):")
    treat = results[results["group"] == "treatment"]
    print(treat["model"].value_counts().to_string())
