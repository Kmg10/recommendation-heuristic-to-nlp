"""
Phase 1: Heuristic Content Recommender

Simple hand-crafted ranking for a vernacular content platform.
Built in 2 weeks, shipped as MVP. Measurable above no-personalisation baseline.

Score = w_cat * category_match + w_rec * recency + w_eng * engagement_score
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


CATEGORIES = [
    "agriculture", "weather", "government_schemes", "rural_business",
    "health", "education", "local_news", "entertainment"
]

WEIGHTS = {
    "category_match": 0.50,
    "recency":        0.25,
    "engagement":     0.25,
}


def recency_score(published_at: datetime, now: datetime, half_life_days: float = 7.0) -> float:
    """Exponential decay: content loses half its recency score every 7 days."""
    age_days = (now - published_at).total_seconds() / 86400
    return float(np.exp(-age_days * np.log(2) / half_life_days))


def engagement_score(views: int, likes: int, shares: int, smoothing: int = 10) -> float:
    """
    Engagement rate with additive smoothing to avoid division by zero
    and prevent brand-new viral content from dominating.

    Shares weighted 3x — stronger intent signal than likes.
    """
    weighted_eng = likes + 3 * shares
    rate = weighted_eng / (views + smoothing)
    # Soft cap at 0.3 (very high engagement)
    return min(1.0, rate / 0.3)


def category_match_score(content_category: str, user_top_categories: list[str]) -> float:
    """
    Binary match: 1.0 if content category is in user's top-3 consumed categories.
    0.5 for secondary match (category adjacent to user interest — not used in v1).
    """
    if content_category in user_top_categories[:3]:
        return 1.0
    return 0.0


def generate_synthetic_content(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    now = datetime.utcnow()

    cat_probs = [0.30, 0.15, 0.12, 0.10, 0.10, 0.08, 0.08, 0.07]
    ages_days = rng.exponential(scale=5, size=n)

    df = pd.DataFrame({
        "content_id": [f"content_{i:04d}" for i in range(n)],
        "category":   rng.choice(CATEGORIES, n, p=cat_probs),
        "published_at": [now - timedelta(days=float(d)) for d in ages_days],
        "views":      rng.integers(10, 10000, n),
        "likes":      rng.integers(0, 500, n),
        "shares":     rng.integers(0, 100, n),
        "title":      [f"Content piece about {rng.choice(CATEGORIES)}" for _ in range(n)],
    })
    return df


def generate_synthetic_users(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = []
    for i in range(n):
        # Each user has 1-3 dominant categories
        n_cats = rng.integers(1, 4)
        top_cats = list(rng.choice(CATEGORIES, n_cats, replace=False))
        users.append({
            "user_id": f"user_{i:04d}",
            "top_categories": top_cats,
            "n_interactions": int(rng.integers(5, 200)),
        })
    return pd.DataFrame(users)


def rank_for_user(
    user: dict,
    content_df: pd.DataFrame,
    top_k: int = 10,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Rank all content for a user and return top-K."""
    if now is None:
        now = datetime.utcnow()

    scored = content_df.copy()
    scored["cat_score"] = scored["category"].apply(
        lambda c: category_match_score(c, user["top_categories"])
    )
    scored["rec_score"] = scored["published_at"].apply(
        lambda t: recency_score(t, now)
    )
    scored["eng_score"] = scored.apply(
        lambda r: engagement_score(r["views"], r["likes"], r["shares"]),
        axis=1,
    )
    scored["final_score"] = (
        WEIGHTS["category_match"] * scored["cat_score"]
        + WEIGHTS["recency"] * scored["rec_score"]
        + WEIGHTS["engagement"] * scored["eng_score"]
    )

    return (
        scored
        .sort_values("final_score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    content = generate_synthetic_content(200)
    users = generate_synthetic_users(5)

    print("Phase 1 Heuristic Recommender\n")
    for _, user in users.iterrows():
        print(f"\nUser {user['user_id']} (top cats: {user['top_categories']})")
        recs = rank_for_user(user, content, top_k=5)
        display = recs[["content_id", "category", "cat_score", "rec_score", "eng_score", "final_score"]]
        print(display.round(3).to_string(index=False))
