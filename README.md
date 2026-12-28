# Hybrid e-commerce recommender

A two-stage recommender that combines collaborative filtering, multilingual text embeddings and a
learning-to-rank model. It handles new customers and new products, explains each recommendation, and serves
them in about 40 ms (p95) on a laptop CPU. Built on 3.1 million real interactions.

**What it shows, in three lines**

- With a strict temporal evaluation, the hybrid improves NDCG@10 by **27%** over the best single model for
  customers with 5+ purchases (0.0230 against 0.0182, 95% CI of the difference: +0.0024 to +0.0074).
- The best single model was not ALS or item-kNN. It was a list of **recently popular items**. Under the more
  common leave-last-out protocol the conclusion reverses.
- Two evaluation traps were found and fixed along the way: a [price field that leaked the
  future](docs/evaluation.md#leakage-controls) and a [ranker that memorised one
  date](docs/evaluation.md#8-what-changed-after-the-protocol-was-written).

![Recommendations with reasons](docs/img/customer.png)

**Demo video** (1 min 12, with music): click the image to play it.

[![Watch the demo video](docs/img/demo.jpg)](docs/demo.mp4)

*Live demo link: to be added after deployment.*

## How it works

```mermaid
flowchart LR
  I[Interactions] --> ALS & KNN[Item-kNN] & T[Trending] & C[Trending by category]
  X[Item text] --> E[multilingual-e5<br/>embeddings] --> S[Semantic]
  ALS & KNN & S & T & C -->|up to 200 each| U[Candidates<br/>+ their source]
  U --> F[21 features] --> R[LightGBM<br/>LambdaRank]
  R --> P[MMR diversity<br/>+ business rules] --> A[API / app<br/>+ reasons]
  E --> Q[Search<br/>EN / FR / AR]
```

1. **Candidates.** Five generators propose up to 200 items each. All of them score a *history*, not a user id:
   ALS computes the user vector on the fly from past items. One click is enough to personalise, with no retraining.
2. **Re-ranking.** LambdaRank orders the candidates with generator scores, item age and popularity, category
   match, and customer activity. It is trained on six past cutoff dates.
3. **Post-processing.** MMR for diversity, no item already bought (unless consumable), a category cap, and an
   out-of-stock filter (this dataset has no stock data, so it is inactive).
4. **Cold start.** New customers get trending items. New products can only enter through text similarity.

## Results

Test period: December 2022 to April 2023. Models saw nothing after 30 November 2022, and rank the full
catalogue of 112,745 items. Details in [docs/evaluation.md](docs/evaluation.md).

**Customers with 5+ purchases** (4,198 customers, lists of 10)

| Model | NDCG | Recall | MAP | HitRate | MRR | Coverage | Diversity | Novelty | Top-1% share |
|---|---|---|---|---|---|---|---|---|---|
| Popularity (global) | 0.0024 | 0.0055 | 0.0010 | 0.0102 | 0.0022 | 0.01% | 0.98 | 7.9 | 100% |
| Popularity (recent) | 0.0182 | 0.0260 | 0.0134 | 0.0414 | 0.0207 | 0.01% | 0.98 | 10.0 | 80% |
| Popularity (by category) | 0.0109 | 0.0184 | 0.0070 | 0.0305 | 0.0117 | 0.37% | 0.84 | 12.7 | 43% |
| Item-kNN | 0.0063 | 0.0102 | 0.0037 | 0.0212 | 0.0073 | 5.52% | 0.85 | 12.9 | 41% |
| ALS | 0.0068 | 0.0116 | 0.0040 | 0.0219 | 0.0078 | 0.91% | 0.87 | 10.4 | 88% |
| BPR | 0.0028 | 0.0055 | 0.0015 | 0.0105 | 0.0032 | 1.93% | 0.91 | 10.0 | 75% |
| Semantic (e5) | 0.0031 | 0.0060 | 0.0018 | 0.0095 | 0.0030 | 18.11% | 0.41 | 17.6 | 4% |
| Rank fusion (RRF) | 0.0147 | 0.0234 | 0.0094 | 0.0436 | 0.0170 | 1.99% | 0.85 | 11.0 | 72% |
| Hybrid without semantic | 0.0227 | 0.0336 | **0.0158** | 0.0569 | **0.0264** | 0.58% | 0.91 | 12.2 | 53% |
| Hybrid (re-ranker only) | **0.0230** | **0.0363** | 0.0152 | **0.0624** | 0.0261 | 1.21% | 0.87 | 12.7 | 47% |
| **Hybrid + MMR + rules** (final) | **0.0230** | **0.0363** | 0.0153 | 0.0619 | 0.0261 | 1.18% | 0.87 | 12.6 | 47% |

**By segment, and with the other protocol**

| Model | 1–4 purchases<br/>NDCG@10 | 1–4 purchases<br/>Recall@10 | New customers<br/>NDCG@10 | New customers<br/>Recall@10 | Leave-last-out<br/>NDCG@10 |
|---|---|---|---|---|---|
| Popularity (global) | 0.0051 | 0.0102 | 0.0068 | 0.0144 | 0.0149 |
| Popularity (recent) | 0.0203 | 0.0346 | 0.0294 | 0.0518 | 0.0061 |
| Popularity (by category) | 0.0111 | 0.0198 | 0.0107 | 0.0199 | 0.0076 |
| Item-kNN | 0.0041 | 0.0071 | 0 | 0 | **0.0415** |
| ALS | 0.0055 | 0.0102 | 0 | 0 | 0.0330 |
| BPR | 0.0051 | 0.0102 | 0.0068 | 0.0144 | 0.0156 |
| Semantic (e5) | 0.0040 | 0.0073 | 0 | 0 | 0.0092 |
| Rank fusion (RRF) | 0.0153 | 0.0270 | 0.0108 | 0.0199 | 0.0380 |
| Hybrid without semantic | 0.0224 | 0.0365 | 0.0294 | 0.0518 | 0.0268 |
| Hybrid (re-ranker only) | **0.0235** | **0.0401** | 0.0294 | 0.0518 | 0.0303 |
| **Hybrid + MMR + rules** (final) | 0.0232 | 0.0395 | **0.0296** | **0.0522** | 0.0300 |

K = 20 is in [reports/results_temporal.json](reports/results_temporal.json).

**New products** (never sold before the cutoff, 18% of test purchases)

| | Semantic | Hybrid | Collaborative or popularity |
|---|---|---|---|
| Recall@10, competing with the full catalogue | 0.0056 | 0.0021 | 0 |
| Recall@10, ranking new products only (random: 0.0018) | 0.0264 | 0.0271 | 0 |

### What the numbers say

- **Absolute values are low, and that is the honest level.** The task is to name the exact products, among
  112,745, that someone will buy and review in the next months. 6% of lists contain at least one.
- **Time matters more than taste here.** Games sell at launch. Item age is the ranker's most important feature
  (43% of gain), and collaborative models trained on years of history miss the current season.
- **The protocol decides the winner.** Leave-last-out puts item-kNN first and the hybrid fourth. In that
  setup, models learn from purchases made after the moment they predict, while trends are measured at the wrong date.
- **Embeddings did not significantly improve accuracy** (warm customers: +0.0004 NDCG@10, 95% CI −0.0012 to
  +0.0019). They double catalogue coverage, and they are the only route for new products and for search.
- **Popularity bias falls but remains.** The top 1% of items takes 47% of slots, against 80% for recent popularity.
- **MMR costs nothing and changes little** (diversity 0.866 → 0.873). Validation allowed only a mild setting.
- **New products are still under-served** once they compete with proven ones. `new_item_slots` can reserve
  positions for exploration; it is off by default because offline data cannot value it.

## Explanations

Each reason names a generator that really retrieved the item *and* pushed its score up, measured with SHAP
values. The product quoted is the one that contributed most to that generator's score. Tests enforce this.

| Recommended | Reason shown |
|---|---|
| Nintendo Joy-Con (R) | Because you bought "PowerA Joy Con Comfort Grips for Nintendo Switch": also bought by the same customers |
| Playstation Media Remote | Similar to "PDP Universal PS4/PS5 Media Remote Control…" (product description) |
| SanDisk 128GB microSDXC for Nintendo Switch | Popular in Nintendo Switch Accessories, 100% of your recent purchases |
| PlayStation 5 Console | Trending: popular in the last 30 days |

## Search

30 hand-written queries: 10 needs, each in English, French and Arabic, over an English-only catalogue.

| Precision@10 | English | French | Arabic |
|---|---|---|---|
| Vectors (default) | **0.94** | **0.54** | **0.29** |
| BM25 | 0.76 | 0.05 | 0.00 |
| Both (RRF) | 0.88 | 0.39 | 0.28 |

Vectors make French and Arabic usable where keywords fail, but Arabic remains weak. "manette sans fil pour PS4"
returns PS4 stands and mounts, not controllers. The vector variant was chosen on these same 30 queries, so
the figures are slightly optimistic.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 3 GB of disk. No GPU.

```bash
uv sync
uv run python tasks.py all      # download (840 MB), prepare, embed, tune, train, evaluate, build
uv run python tasks.py app      # demo app  -> http://127.0.0.1:8501
uv run python tasks.py serve    # API docs  -> http://127.0.0.1:8000/docs
uv run python tasks.py mlflow   # experiments -> http://127.0.0.1:5000
uv run python tasks.py check    # ruff, mypy, pytest
```

Each stage also runs alone: `download`, `prepare`, `embed`, `tune`, `train`, `evaluate`, `evaluate-llo`, `index`,
`search-eval`, `latency`, `demo`, `space`. With Docker, after training:
`docker compose up --build` (API image 1.2 GB, app 1.4 GB). The API needs a minute or two to load the model from a
Windows folder; `/health` answers once it is ready.

| Endpoint | p50 | p95 |
|---|---|---|
| `GET /recommend/{user_id}?k=10` | 31 ms | 40 ms |
| `POST /recommend/session` (anonymous) | 26 ms | 29 ms |
| `GET /similar/{item_id}` | 14 ms | 17 ms |
| `GET /search?q=` | 17 ms | 19 ms |

Also `POST /feedback` (stored in SQLite for the next retraining) and `GET /health`. Latency was measured one
request at a time on an i9-11900H, in process, not under load. In the Docker container, over HTTP, p95 for
recommendations ranged from about 40 to 90 ms between runs on the same busy laptop.

**Deploy the demo.** The app runs from a fresh clone with the small bundle in `app/demo_bundle` (150 anonymised
customers, 6,000 products). Steps are in [docs/deploy.md](docs/deploy.md).

## Project layout

```
src/recsys/data/         download, cleaning, temporal split
src/recsys/evaluation/   the one metric function every model goes through
src/recsys/models/       generators, two-stage hybrid, post-processing, text encoder
src/recsys/pipeline/     tuning, training, evaluation, model bundle
src/recsys/              explain, search, service, api
app/  tests/  docs/  reports/  docker/  deploy/
```

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), Video Games: 3,079,098 interactions, 2,049,700
users, 112,745 items, 2016 to April 2023. 76% of users appear once. No licence is stated, so treat it as
research and education only. See the [data card](docs/data_card.md).

## Limitations

- **Offline metrics are not business impact.** They reward guessing what people found on their own.
- Reviews stand in for purchases, and arrive later than them.
- The test set was evaluated twice; the [evaluation notes](docs/evaluation.md) explain why.
- Test users are people who came back and reviewed, not a sample of all visitors.
- One category, one marketplace, one test window that includes Christmas.

## Next steps

- **A/B test.** Randomise by customer: recent popularity against the hybrid. Primary metric: revenue or
  orders per visitor. Guardrails: latency, returns, share of new products shown. Fix the sample size in
  advance from the smallest effect worth shipping.
- **Session models** (GRU4Rec, SASRec) to use the order of clicks.
- **Exploration** for new products, with logged probabilities so that later offline evaluation is unbiased.
- Scheduled retraining from `/feedback`, with drift monitoring on trends.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the Amazon Reviews 2023 data, including the
extract in `app/demo_bundle`, or the product images and titles in the screenshots, which belong to their owners.
