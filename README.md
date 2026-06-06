# Recommendation: Heuristic to NLP

Evolution of the first recommendation model at Ank Aha — from a hand-crafted heuristic ranker to an NLP-powered content recommender. Documents both stages, what changed, and why.

## Problem

Ank Aha is a vernacular content platform. The first version of recommendations used a simple heuristic ranker based on category tags and recency. This worked for cold start but plateaued quickly — it couldn't model the nuance of user interest within a category. A user interested in "agriculture" might only care about wheat farming in Rajasthan, not general agri content.

## Evolution

### Phase 1 — Heuristic Ranker
- Category match (binary): same category as user's most-consumed type
- Recency decay: exponential, 7-day half-life
- Engagement normalisation: likes + 3×shares / (views + 10)

**Limitation**: All users in "agriculture" see the same content. No personalisation within category.

### Phase 2 — TF-IDF + Word2Vec Recommender
- Content representation: TF-IDF on title + description text, concatenated with Word2Vec average embedding
- User profile: weighted average of content vectors for content the user engaged with
- Cosine similarity ranking: user vector vs content vectors
- Cold start: fall back to heuristic ranker for new users (< 5 interactions)

**Improvement**: Within-category personalisation. A wheat farmer in Rajasthan sees different content than a rice farmer in Bihar, even though both are tagged "agriculture."

## Files
- `heuristic_v1.py` — Phase 1: category + recency + engagement heuristic
- `nlp_v2.py` — Phase 2: TF-IDF + Word2Vec content vectors + user profiles
- `ab_test_evaluation.py` — A/B evaluation: heuristic vs NLP recommender
- `requirements.txt`

## Outcome
The NLP ranker showed measurable improvement in session depth and D7 retention in an A/B test vs the heuristic baseline. The biggest gain was in long-tail content discovery — NLP could surface relevant content that the heuristic would have ranked low due to recency or tag mismatch.

> **Note:** Educational implementation with synthetic vernacular content data.
