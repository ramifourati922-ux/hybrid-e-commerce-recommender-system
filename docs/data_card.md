# Data card

Numbers come from `reports/data_card.json`, written by `tasks.py prepare`.

| | |
|---|---|
| Source | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), category *Video Games*, McAuley Lab (UCSD), via Hugging Face |
| Paper | Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024 (arXiv:2403.03952) |
| Licence | **None stated** on the dataset page. Used here for research and education. Check with the authors before any commercial use or redistribution |
| Files used | Ratings (264 MB) and item metadata (437 MB). Review text is not downloaded |
| Raw size | 4,555,500 ratings, 2,766,656 users, 137,249 items, 1998 – 2023 |

## Working set (2016-01-01 → 2023-04-30)

| | |
|---|---|
| Interactions | 3,079,098 (434 dropped: item without metadata) |
| Users / items | 2,049,700 / 112,745 |
| Sparsity | 99.9987% |
| Positive (rating ≥ 4) | 73.8% |
| Users with a single interaction | 76.3% |
| Users with 5 or more | 60,327 (2.9%) |
| Items with fewer than 5 interactions | 57.9% |

**Long tail.** The top 1% of items receive 41.9% of interactions, the top 20% receive 89.2%. Gini = 0.85.

**Item text and attributes**

| Field | Available |
|---|---|
| Title | 100% (required) |
| Features or description | 80.6% |
| Category | 91.1% |
| Image URL | 99.9% |
| Launch date | 93.4% |
| Price | 47.4% |

## Choices

- **Start in 2016.** Older games and consoles say little about 2022 purchases.
- **5-core filtering** is applied to positives of the training period only, and only to fit collaborative models.
  See [evaluation.md](evaluation.md).
- **Crawl-time fields are dropped** (`average_rating`, `rating_number`, best-seller rank): they contain the future.

## Known issues

- A review is a proxy for a purchase. Review dates lag purchases, and most buyers never write one.
- Volume falls sharply in mid-April 2023, when the crawl ends.
- User ids are pseudonymous. The public demo replaces them with `demo-001`, `demo-002`, …
- Stock levels are not available. The out-of-stock rule is implemented and tested but inactive.
- The category mixes games, consoles and accessories, and is in English only.
