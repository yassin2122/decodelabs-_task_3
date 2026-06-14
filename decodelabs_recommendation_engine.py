"""
================================================================================
DecodeLabs | Project 3: AI Recommendation Logic
Role: Principal AI Engineer | Content-Based Filtering Engine
================================================================================

ARCHITECTURAL OVERVIEW (IPO Model)
─────────────────────────────────────────────────────────────────────────────
INPUT   → User preference profile (explicit tags or implicit behavior)
PROCESS → Vectorize into shared vocabulary space → Score via Jaccard + TF-IDF
            weighted Cosine Similarity
OUTPUT  → Top-N ranked recommendation list (truncated to reduce choice overload)
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import math


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — MOCK DATASET (10+ items mapped to descriptive tag strings)
# Each item represents a course/job/product. Tags are the "content" for filtering.
# ═══════════════════════════════════════════════════════════════════════════════

DATASET = [
    {
        "id": "C001",
        "title": "Python for Data Science",
        "tags": ["python", "data", "pandas", "numpy", "analysis", "beginner"],
    },
    {
        "id": "C002",
        "title": "Machine Learning Fundamentals",
        "tags": ["python", "machine-learning", "scikit-learn", "models", "prediction", "intermediate"],
    },
    {
        "id": "C003",
        "title": "Deep Learning with PyTorch",
        "tags": ["python", "deep-learning", "pytorch", "neural-networks", "gpu", "advanced"],
    },
    {
        "id": "C004",
        "title": "Cloud DevOps on AWS",
        "tags": ["cloud", "aws", "devops", "automation", "infrastructure", "intermediate"],
    },
    {
        "id": "C005",
        "title": "React Frontend Mastery",
        "tags": ["javascript", "react", "frontend", "ui", "beginner", "web"],
    },
    {
        "id": "C006",
        "title": "NLP & Text Processing",
        "tags": ["python", "nlp", "text", "tokenization", "transformers", "advanced"],
    },
    {
        "id": "C007",
        "title": "SQL & Database Design",
        "tags": ["sql", "database", "data", "analysis", "beginner", "relational"],
    },
    {
        "id": "C008",
        "title": "Kubernetes & Container Orchestration",
        "tags": ["cloud", "kubernetes", "docker", "devops", "automation", "advanced"],
    },
    {
        "id": "C009",
        "title": "Computer Vision with OpenCV",
        "tags": ["python", "computer-vision", "opencv", "deep-learning", "image", "advanced"],
    },
    {
        "id": "C010",
        "title": "Data Engineering Pipelines",
        "tags": ["python", "data", "pipeline", "cloud", "automation", "intermediate"],
    },
    {
        "id": "C011",
        "title": "Reinforcement Learning",
        "tags": ["python", "machine-learning", "deep-learning", "neural-networks", "advanced", "research"],
    },
    {
        "id": "C012",
        "title": "JavaScript Algorithms & DSA",
        "tags": ["javascript", "algorithms", "data-structures", "beginner", "interview", "web"],
    },
]


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SHARED VOCABULARY SPACE
# Both user profiles AND item vectors must map to THIS exact token list.
# Discrepancies (e.g., "ML" vs "machine-learning") break the math entirely.
# ═══════════════════════════════════════════════════════════════════════════════

SHARED_VOCABULARY = sorted({
    tag for item in DATASET for tag in item["tags"]
})

print("📐 Shared Vocabulary Space:")
print(f"   {SHARED_VOCABULARY}\n")
print(f"   Vocabulary size: {len(SHARED_VOCABULARY)} tokens\n")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — VECTORIZER: Tag Sets → Binary Vectors over Shared Vocabulary
# Each position in the vector = 1 if the token is present, 0 otherwise.
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_tags(raw_tags: list[str]) -> list[str]:
    """
    Strict normalization layer: lowercase + strip whitespace.
    Prevents 'Python' vs 'python' from producing silent mismatches.
    """
    return [tag.strip().lower() for tag in raw_tags]


def vectorize_binary(tags: list[str], vocabulary: list[str]) -> np.ndarray:
    """
    Maps a tag list to a binary vector aligned to the shared vocabulary.
    [python, cloud, ...] → [1, 0, 1, ...]
    
    This is the core encoding step: qualitative → quantitative.
    """
    normalized = set(normalize_tags(tags))
    return np.array([1 if token in normalized else 0 for token in vocabulary], dtype=float)


# Build binary matrix for all items
item_vectors_binary = np.array([
    vectorize_binary(item["tags"], SHARED_VOCABULARY)
    for item in DATASET
])


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SIMILARITY METRIC A: JACCARD SIMILARITY (Baseline)
# Formula: |A ∩ B| / |A ∪ B|  →  Intersection over Union
# Limitation: treats all tags equally — "python" (used by 9/12 items) gets
# the same weight as "pytorch" (used by 1/12 items). Generic noise dominates.
# ═══════════════════════════════════════════════════════════════════════════════

def jaccard_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Binary overlap metric. Best for quick set-comparison baselines.
    Returns 0.0 (no overlap) to 1.0 (identical).
    """
    intersection = np.sum(np.minimum(vec_a, vec_b))
    union = np.sum(np.maximum(vec_a, vec_b))
    return float(intersection / union) if union > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — SIMILARITY METRIC B: TF-IDF WEIGHTED COSINE SIMILARITY (Advanced)
# 
# TF-IDF Principle applied here:
#   TF  (Term Frequency)  → How often a tag appears in THIS item's profile
#   IDF (Inverse Doc Freq)→ log(N / df) penalizes tags appearing in MANY items
#
# Result: "python" (appears in 9/12 items) → LOW IDF weight (generic noise)
#         "pytorch" (appears in 1/12 items)→ HIGH IDF weight (specific signal)
#
# Cosine Similarity then measures the ANGLE between two weighted vectors,
# not their raw dot product — normalizing for profile length differences.
# ═══════════════════════════════════════════════════════════════════════════════

def compute_idf_weights(item_matrix: np.ndarray, vocabulary: list[str]) -> np.ndarray:
    """
    Computes IDF weight per token across the full item corpus.
    IDF(t) = log((1 + N) / (1 + df(t))) + 1   [smoothed to prevent zero division]
    
    High IDF = rare/specific tag = more discriminative power
    Low IDF  = common/generic tag = penalized in scoring
    """
    N = item_matrix.shape[0]
    doc_freq = np.sum(item_matrix > 0, axis=0)  # how many items contain each token
    idf = np.log((1 + N) / (1 + doc_freq)) + 1
    return idf


def apply_tfidf_weights(binary_vector: np.ndarray, idf_weights: np.ndarray) -> np.ndarray:
    """
    Multiply binary presence (TF=1 for tags in profile) by IDF penalty weights.
    Returns a weighted vector in the same shared vocabulary space.
    """
    return binary_vector * idf_weights


def cosine_similarity_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Cosine similarity: measures directional alignment between two vectors.
    Cos(θ) = (A · B) / (||A|| × ||B||)
    Returns -1.0 to 1.0 (in practice 0.0–1.0 for non-negative vectors).
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))


# Pre-compute IDF weights from the item corpus
idf_weights = compute_idf_weights(item_vectors_binary, SHARED_VOCABULARY)

# Build TF-IDF weighted matrix for all items
item_vectors_tfidf = np.array([
    apply_tfidf_weights(vec, idf_weights)
    for vec in item_vectors_binary
])

# Display IDF weights so we can see which tags are penalized vs rewarded
idf_table = sorted(
    zip(SHARED_VOCABULARY, idf_weights),
    key=lambda x: x[1]
)
print("⚖️  IDF Weights (Low = Generic/Penalized, High = Specific/Rewarded):")
for token, weight in idf_table:
    bar = "█" * int(weight * 4)
    print(f"   {token:<25} {weight:.4f}  {bar}")
print()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — TOP-N RECOMMENDATION ENGINE
# Accepts a user profile → scores all items → returns ranked Top-N list
# ═══════════════════════════════════════════════════════════════════════════════

def get_recommendations(
    user_tags: list[str],
    top_n: int = 5,
    metric: str = "tfidf_cosine"  # or "jaccard"
) -> pd.DataFrame:
    """
    Core recommendation function.
    
    Parameters:
        user_tags : list of preference tags (normalized internally)
        top_n     : how many results to return (truncation = less choice overload)
        metric    : "tfidf_cosine" (advanced) or "jaccard" (baseline)
    
    Returns:
        Ranked DataFrame with item ID, title, score, and matching tags
    """
    # Normalize & vectorize user profile
    user_vec_binary = vectorize_binary(user_tags, SHARED_VOCABULARY)
    
    scores = []
    for i, item in enumerate(DATASET):
        if metric == "tfidf_cosine":
            user_vec_weighted = apply_tfidf_weights(user_vec_binary, idf_weights)
            score = cosine_similarity_score(user_vec_weighted, item_vectors_tfidf[i])
        else:  # jaccard baseline
            score = jaccard_similarity(user_vec_binary, item_vectors_binary[i])
        
        # Find matching tags for transparency
        item_tags = set(normalize_tags(item["tags"]))
        user_tags_norm = set(normalize_tags(user_tags))
        matching = item_tags & user_tags_norm
        
        scores.append({
            "rank": None,
            "id": item["id"],
            "title": item["title"],
            "score": round(score, 4),
            "matching_tags": ", ".join(sorted(matching)) if matching else "—",
            "all_tags": ", ".join(item["tags"]),
        })
    
    # Sort by score descending, assign ranks, truncate
    df = pd.DataFrame(scores)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df[df["score"] > 0].head(top_n)[["rank", "id", "title", "score", "matching_tags"]]


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — DEMO: USER QUERY PROFILES
# ═══════════════════════════════════════════════════════════════════════════════

USER_PROFILE = ["python", "deep-learning", "neural-networks", "advanced"]

print("=" * 70)
print("👤 USER PREFERENCE PROFILE:", USER_PROFILE)
print("=" * 70)

print("\n🔵 METRIC A — Jaccard Similarity (Baseline):")
print("   [Binary overlap — no IDF weighting, generic tags dominate]\n")
results_jaccard = get_recommendations(USER_PROFILE, top_n=5, metric="jaccard")
print(results_jaccard.to_string(index=False))

print("\n🟢 METRIC B — TF-IDF Weighted Cosine Similarity (Advanced):")
print("   [Penalizes generic tags like 'python', rewards specific ones like 'pytorch']\n")
results_tfidf = get_recommendations(USER_PROFILE, top_n=5, metric="tfidf_cosine")
print(results_tfidf.to_string(index=False))

# ── Second user profile for comparison ──
USER_PROFILE_2 = ["cloud", "devops", "automation", "kubernetes"]

print("\n" + "=" * 70)
print("👤 USER PREFERENCE PROFILE 2:", USER_PROFILE_2)
print("=" * 70)

print("\n🟢 Top-5 Recommendations (TF-IDF Cosine):\n")
results2 = get_recommendations(USER_PROFILE_2, top_n=5, metric="tfidf_cosine")
print(results2.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINEERING OPTIMIZATION NOTES
# ───────────────────────────────────────────────────────────────────────────────
# 1. SHARED TOKEN SPACE eliminates string matching failures: both user profiles
#    and item vectors map to the EXACT same vocabulary array. A tag not in the
#    vocabulary simply scores 0 — no exceptions, no silent mismatches.
#
# 2. IDF PENALTY addresses the "python problem": when 9 of 12 items share a
#    tag, that tag carries no discriminative signal. IDF down-weights it
#    mathematically, letting rare/specific tags (pytorch, kubernetes) drive
#    the matching — surface-level similarity gives way to niche alignment.
#
# 3. COSINE over DOT PRODUCT: dot product grows with vector length (more tags =
#    higher raw score). Cosine normalizes by vector magnitude so items with 3
#    tags and items with 10 tags compete on direction, not tag count.
#
# 4. TOP-N TRUNCATION is not just UX polish — it's a mathematical decision:
#    items below a score threshold add noise (false positives). Cutting at N=5
#    means the engine surfaces signal, not an exhaustive ranked list the user
#    must wade through (choice overload solved at the output layer).
# ═══════════════════════════════════════════════════════════════════════════════
