# DecodeLabs — Project 3: AI Recommendation Engine

> **Role:** Principal AI Engineer · **Track:** DecodeLabs Training Program  
> **Domain:** Content-Based Filtering · Pattern Alignment · Choice Overload Mitigation

---

## Overview

This project implements a **pure content-based filtering engine** that solves the *choice overload* problem by acting as a digital matchmaker — mapping user preference profiles to item attributes using similarity mathematics, without requiring collective community data.

The engine supports two similarity metrics:

| Metric | Strategy | Strength | Limitation |
|---|---|---|---|
| **Jaccard Similarity** | Set intersection ÷ union | Fast, interpretable | Treats all tags equally — generic noise dominates |
| **TF-IDF Cosine Similarity** | IDF-weighted vector angle | Penalizes generic tags, rewards rare specifics | Slightly higher compute |

---

## Architecture — IPO Model

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                              │
│  User preference tags  →  ["python", "deep-learning", ...]      │
│  Source: explicit profile OR implicit click/browse history       │
└───────────────────────────┬─────────────────────────────────────┘
                            │  normalize_tags()
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                       PROCESS LAYER                             │
│                                                                 │
│   Shared Vocabulary Space (43 tokens)                           │
│   ["advanced", "algorithms", "analysis", "automation", ...]     │
│                        │                                        │
│         ┌──────────────┼──────────────┐                         │
│         ▼              ▼              ▼                         │
│    vecBinary()    compute_idf()  apply_tfidf()                  │
│    [1,0,1,0,...]  weights/token  weighted vectors               │
│         │                              │                        │
│         ▼                              ▼                        │
│   Jaccard Score              Cosine Similarity Score            │
│   |A∩B| / |A∪B|          (A·B) / (‖A‖ × ‖B‖)                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │  sort + truncate
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                        OUTPUT LAYER                             │
│  Top-N ranked recommendation list  (default N = 5)             │
│  → Truncation = choice overload mitigation at output layer      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
project-3-recommendation-engine/
│
├── decodelabs_recommendation_engine.py   # Single-file engine (main script)
├── README.md                             # This file
│
└── (optional extensions)
    ├── data/
    │   └── items.json                    # Swap in a real dataset
    ├── api/
    │   └── recommend.py                  # Flask/FastAPI wrapper
    └── tests/
        └── test_similarity.py            # Unit tests for metrics
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install numpy pandas scikit-learn
```

### 2. Run with the default dataset

```bash
python decodelabs_recommendation_engine.py
```

### 3. Customize the user profile

Edit the `USER_PROFILE` variable near the bottom of the script:

```python
USER_PROFILE = ["cloud", "devops", "kubernetes", "automation"]
```

Then re-run — the engine rescores all 12 items against your new profile.

### 4. Change the number of results

```python
results = get_recommendations(USER_PROFILE, top_n=3, metric="tfidf_cosine")
```

---

## Core Concepts

### Shared Vocabulary Space

Both user profiles and item vectors must be encoded against the **exact same token list**. Any tag outside this list silently scores 0 — it never breaks the arithmetic.

```python
SHARED_VOCABULARY = sorted({tag for item in DATASET for tag in item["tags"]})
# → ["advanced", "algorithms", "analysis", "automation", "aws", "beginner", ...]
```

**Why this matters:** A tag string mismatch like `"ML"` vs `"machine-learning"` would silently return zero overlap without the normalization layer. `normalize_tags()` strips whitespace and lowercases everything before any vector is built.

---

### Jaccard Similarity (Baseline)

```
J(A, B) = |A ∩ B| / |A ∪ B|
```

For two binary vectors:

```
User:  [1, 0, 1, 1, 0]
Item:  [1, 1, 1, 0, 0]
       ───────────────
∩      [1, 0, 1, 0, 0]  → sum = 2
∪      [1, 1, 1, 1, 0]  → sum = 4
J = 2/4 = 0.5
```

**Limitation:** `"python"` (in 9/12 items) gets the same weight as `"pytorch"` (in 1/12 items). Generic tags dominate the score.

---

### TF-IDF Cosine Similarity (Advanced)

**Step 1 — Compute IDF weights per token:**

```
IDF(t) = log((1 + N) / (1 + df(t))) + 1
```

Where `N` = corpus size, `df(t)` = number of items containing token `t`.

```
"python"   → df=9/12  → IDF = 1.49  (penalized — generic)
"pytorch"  → df=1/12  → IDF = 2.87  (rewarded — specific)
```

**Step 2 — Weight vectors:**

```python
weighted_vector = binary_vector * idf_weights
```

**Step 3 — Cosine distance:**

```
cos(θ) = (A · B) / (‖A‖ × ‖B‖)
```

Cosine normalizes by vector magnitude, so a 10-tag item doesn't automatically outrank a 4-tag item with perfect matches. What matters is **directional alignment**, not raw tag count.

---

### Why Cosine over Dot Product?

| Property | Dot Product | Cosine Similarity |
|---|---|---|
| Sensitive to vector length | ✅ Yes (longer = bigger) | ❌ No (normalized) |
| Reflects tag count inflation | ✅ Yes | ❌ No |
| Measures matching quality | Partial | ✅ Pure angle |
| Range | Unbounded | 0.0 – 1.0 |

---

## Sample Output

**User profile:** `["python", "deep-learning", "neural-networks", "advanced"]`

### Jaccard (Baseline)

```
rank   id                       title  score   matching_tags
   1  C003  Deep Learning with PyTorch  0.6667  advanced, deep-learning, neural-networks, python
   2  C011      Reinforcement Learning  0.6667  advanced, deep-learning, neural-networks, python
   3  C009  Computer Vision w/ OpenCV  0.4286  advanced, deep-learning, python
   4  C006       NLP & Text Processing  0.2500  advanced, python
   5  C010  Data Engineering Pipelines  0.1111  python
```

> C003 and C011 tie at Jaccard = 0.6667 because binary overlap can't distinguish them.

### TF-IDF Cosine (Advanced)

```
rank   id                                title  score   matching_tags
   1  C011               Reinforcement Learning  0.7282  advanced, deep-learning, neural-networks, python
   2  C003           Deep Learning with PyTorch  0.7037  advanced, deep-learning, neural-networks, python
   3  C009          Computer Vision with OpenCV  0.4253  advanced, deep-learning, python
   4  C006                NLP & Text Processing  0.2148  advanced, python
   5  C008  Kubernetes & Container Orchestration  0.1317  advanced
```

> C011 now edges out C003 because `"research"` (unique to C011) carries a higher IDF reward. The IDF penalty on `"python"` reduces the noise from that generic tag, letting rare specifics drive the ranking.

---

## Engineering Design Decisions

### 1. Content-Based vs Collaborative Filtering

**Collaborative filtering** requires a dense matrix of user–item interactions ("users who bought X also bought Y"). It fails cold-start — new items with no interaction history are invisible.

**Content-based filtering** maps item attributes directly to user profile features. No historical data required. Works from day one.

### 2. Normalization prevents silent math failures

```python
def normalize_tags(raw_tags):
    return [tag.strip().lower() for tag in raw_tags]
```

Without this: `"Python"` ≠ `"python"` ≠ `"PYTHON"`. The vector entry for `"python"` stays 0 despite the match. With normalization: all three collapse to the same token before any vector is built.

### 3. Top-N truncation is a mathematical decision, not just UX

Items below the score threshold are false positives — they share low-signal generic tags (e.g., `"beginner"`) rather than meaningful niche overlap. Truncating at N=5 means the engine surfaces signal. Exposing a ranked list of 50 would reintroduce the choice overload problem the engine is designed to solve.

### 4. IDF smoothing prevents zero-division

```python
IDF(t) = log((1 + N) / (1 + df(t))) + 1
```

The `+1` inside the log prevents division-by-zero if a token appears in every document. The `+1` outside the log ensures IDF is always positive, so multiplying by a binary `1` never nullifies a token entirely.

---

## Extending the Engine

### Swap in a real dataset

Replace `DATASET` with JSON-loaded data:

```python
import json
with open("data/items.json") as f:
    DATASET = json.load(f)
```

Each item needs: `id`, `title`, `tags` (list of strings).

### Add implicit signals

Instead of explicit tags, derive them from click history:

```python
def tags_from_history(clicked_ids, dataset):
    seen = [item for item in dataset if item["id"] in clicked_ids]
    return list({tag for item in seen for tag in item["tags"]})

USER_PROFILE = tags_from_history(["C003", "C009"], DATASET)
```

### Wrap as a REST endpoint

```python
# api/recommend.py
from flask import Flask, request, jsonify
from decodelabs_recommendation_engine import get_recommendations

app = Flask(__name__)

@app.route("/recommend", methods=["POST"])
def recommend():
    tags = request.json.get("tags", [])
    top_n = request.json.get("top_n", 5)
    results = get_recommendations(tags, top_n=top_n, metric="tfidf_cosine")
    return jsonify(results.to_dict(orient="records"))
```

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Vector math, dot products, norms |
| `pandas` | ≥ 2.0 | Ranked output formatting |
| `scikit-learn` | ≥ 1.3 | TfidfVectorizer reference (IDF computed manually for transparency) |

Install all:

```bash
pip install numpy pandas scikit-learn
```

---

## Key Vocabulary

| Term | Definition |
|---|---|
| **Content-Based Filtering** | Recommends items based on attribute similarity to the user's own profile, not community behavior |
| **Shared Vocabulary Space** | The fixed token list both user and item vectors are encoded against |
| **Vectorization** | Converting a tag list to a numerical array aligned to the shared vocabulary |
| **IDF (Inverse Document Frequency)** | A weight that penalizes tokens appearing in many items and rewards rare, specific ones |
| **Cosine Similarity** | Measures the angle between two vectors — directional alignment, not magnitude |
| **Jaccard Similarity** | Set overlap metric: intersection divided by union of two binary sets |
| **Top-N Truncation** | Returning only the highest-scoring N results to reduce choice overload |
| **Cold Start** | The problem collaborative filters face when an item has no interaction history |

---

*DecodeLabs Training Track · Project 3 of N · Built with Python + NumPy*
