"""
Phase 2: NLP-Powered Content Recommender

Replaces category match with semantic similarity:
- Content → TF-IDF vector concatenated with Word2Vec average embedding
- User → weighted average of engaged content vectors
- Ranking → cosine similarity between user vector and content vectors

Enables within-category personalisation. A user who reads wheat farming
posts in Rajasthan gets different recs than a rice farmer in Bihar,
even though both are tagged "agriculture".
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from datetime import datetime, timedelta
from heuristic_v1 import generate_synthetic_content, generate_synthetic_users, recency_score, engagement_score


RECENCY_WEIGHT = 0.20     # final rank blends NLP similarity with recency
ENGAGEMENT_WEIGHT = 0.15  # and engagement
NLP_WEIGHT = 0.65         # NLP similarity dominates

COLD_START_THRESHOLD = 5  # users with fewer interactions use heuristic fallback


def build_content_descriptions(content_df: pd.DataFrame) -> list[str]:
    """
    Build rich text descriptions for TF-IDF embedding.
    Combines title + category + synthetic keywords.

    In production: title + body text + tags.
    """
    CATEGORY_KEYWORDS = {
        "agriculture":        "farming wheat rice crop harvest sowing kharif rabi soil irrigation seeds",
        "weather":            "rain monsoon temperature forecast drought flood cloud humid season",
        "government_schemes": "scheme subsidy loan yojana pm kisan registration certificate",
        "rural_business":     "business market price sell buy trade profit mandi rate",
        "health":             "health medicine doctor hospital treatment disease prevention",
        "education":          "school education learning student teacher exam scholarship",
        "local_news":         "news local village district state event incident report",
        "entertainment":      "entertainment video song film dance comedy fun festival",
    }

    descriptions = []
    for _, row in content_df.iterrows():
        keywords = CATEGORY_KEYWORDS.get(row["category"], row["category"])
        desc = f"{row['title']} {row['category']} {keywords}"
        descriptions.append(desc)

    return descriptions


def simulate_user_history(
    user: dict,
    content_df: pd.DataFrame,
    n_interactions: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a user's interaction history — content they've engaged with.
    Weighted by: their top categories (strong), other categories (weak).
    """
    rng = np.random.default_rng(seed)
    top_cats = user.get("top_categories", [])

    weights = np.array([
        3.0 if cat in top_cats else 1.0
        for cat in content_df["category"]
    ], dtype=float)
    weights /= weights.sum()

    n = min(n_interactions, len(content_df))
    sampled_indices = rng.choice(len(content_df), size=n, replace=False, p=weights)

    history = content_df.iloc[sampled_indices].copy()
    history["interaction_weight"] = rng.uniform(0.5, 1.0, len(history))  # engagement intensity
    return history


class NLPRecommender:
    """
    TF-IDF + Word2Vec (approximated) content recommender.

    For this demo, Word2Vec is approximated with random unit vectors per vocabulary term
    (structural representation — replace with gensim Word2Vec in production).
    """

    W2V_DIM = 50  # reduced dimension for demo

    def __init__(self, tfidf_weight: float = 0.6, w2v_weight: float = 0.4):
        self.tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        self.tfidf_weight = tfidf_weight
        self.w2v_weight = w2v_weight
        self.content_vectors = None
        self.content_df = None

    def fit(self, content_df: pd.DataFrame):
        """Build content vector index."""
        self.content_df = content_df.reset_index(drop=True)
        descriptions = build_content_descriptions(content_df)

        # TF-IDF part
        tfidf_matrix = self.tfidf.fit_transform(descriptions).toarray()
        tfidf_norm = normalize(tfidf_matrix, norm="l2")

        # W2V approximation (random but deterministic per vocab)
        rng = np.random.default_rng(42)
        vocab_size = len(self.tfidf.vocabulary_)
        word_vectors = rng.normal(size=(vocab_size, self.W2V_DIM)).astype(np.float32)
        word_vectors /= np.linalg.norm(word_vectors, axis=1, keepdims=True) + 1e-8

        # Average word vectors weighted by TF-IDF scores
        w2v_matrix = tfidf_matrix @ word_vectors
        w2v_norm = normalize(w2v_matrix, norm="l2")

        # Concatenate TF-IDF and W2V representations
        combined = np.hstack([
            self.tfidf_weight * tfidf_norm,
            self.w2v_weight * w2v_norm,
        ])
        self.content_vectors = normalize(combined, norm="l2")
        return self

    def build_user_vector(self, interaction_history: pd.DataFrame) -> np.ndarray | None:
        """
        Build user profile vector as weighted average of engaged content vectors.
        """
        if len(interaction_history) < COLD_START_THRESHOLD:
            return None  # cold start — use heuristic fallback

        history_indices = []
        weights = []

        for _, row in interaction_history.iterrows():
            match = self.content_df[self.content_df["content_id"] == row["content_id"]]
            if len(match) == 0:
                continue
            idx = match.index[0]
            history_indices.append(idx)
            weights.append(row.get("interaction_weight", 1.0))

        if not history_indices:
            return None

        weights = np.array(weights)
        weights /= weights.sum()

        user_vec = np.sum(
            [weights[i] * self.content_vectors[history_indices[i]] for i in range(len(history_indices))],
            axis=0
        )
        return user_vec / (np.linalg.norm(user_vec) + 1e-8)

    def rank(
        self,
        user_vector: np.ndarray,
        exclude_ids: set[str],
        top_k: int = 10,
        now: datetime | None = None,
    ) -> pd.DataFrame:
        """Rank all unseen content by combined NLP + recency + engagement score."""
        if now is None:
            now = datetime.utcnow()

        nlp_scores = self.content_vectors @ user_vector

        result = self.content_df.copy()
        result["nlp_score"] = nlp_scores
        result["rec_score"] = result["published_at"].apply(lambda t: recency_score(t, now))
        result["eng_score"] = result.apply(
            lambda r: engagement_score(r["views"], r["likes"], r["shares"]), axis=1
        )
        result["final_score"] = (
            NLP_WEIGHT * result["nlp_score"]
            + RECENCY_WEIGHT * result["rec_score"]
            + ENGAGEMENT_WEIGHT * result["eng_score"]
        )

        return (
            result[~result["content_id"].isin(exclude_ids)]
            .sort_values("final_score", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )


if __name__ == "__main__":
    content = generate_synthetic_content(300, seed=42)
    users = generate_synthetic_users(5, seed=99)

    print("Training NLP recommender...")
    rec = NLPRecommender()
    rec.fit(content)

    print("\nPhase 2 NLP-Powered Recommendations\n")

    for _, user in users.iterrows():
        history = simulate_user_history(user, content, n_interactions=20)
        user_vec = rec.build_user_vector(history)

        seen_ids = set(history["content_id"])
        print(f"\nUser {user['user_id']} (top cats: {user['top_categories']})")
        print(f"  Interaction history: {len(history)} items seen")

        if user_vec is None:
            print("  → Cold start: insufficient interactions. Using heuristic fallback.")
        else:
            recs = rec.rank(user_vec, exclude_ids=seen_ids, top_k=5)
            display = recs[["content_id", "category", "nlp_score", "rec_score", "final_score"]]
            print(display.round(3).to_string(index=False))
