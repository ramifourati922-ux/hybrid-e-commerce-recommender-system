# Evaluation protocol

Written before any model was trained. Every model goes through one function,
`recsys.evaluation.metrics.evaluate`, which is unit-tested against values computed by hand.

## 1. Question being answered

> On the cutoff date, using only what was known on that date, does the top-K list contain the items
> the user goes on to buy and like in the following months?

A **positive** is a review with a rating of 4 or 5. Lower ratings still count as purchases: the item is
excluded from the user's recommendations, but it is neither a training signal nor a target.

## 2. Primary split: temporal

| Period | Dates | Use |
|---|---|---|
| Train | 2016-01-01 → 2022-06-30 | Fit models for validation |
| Validation | 2022-07-01 → 2022-11-30 | Hyper-parameters, re-ranker labels, MMR strength |
| Test | 2022-12-01 → 2023-04-30 | Reported once, no tuning |

- One global cutoff for all users. A random split would let a model learn from the future: it would know
  which games are about to become popular.
- For the test, generators are **refitted** on everything before 2022-12-01 with the hyper-parameters
  frozen on validation. The re-ranker is the one trained on validation labels.
- Reviews dry up in mid-April 2023 (end of the crawl), so the test window is effectively 4.5 months.

### Leakage controls

- k-core filtering (users and items with at least 5 positives) is computed on the **training period only**.
  Filtering the whole dataset first, as many benchmarks do, selects users and items using the future.
- k-core only selects the data used to *fit* collaborative models. It does not remove anyone from evaluation.
- `average_rating`, `rating_number` and `Best Sellers Rank` in the item metadata were crawled in 2023 and
  summarise the test period. They are never used. Popularity and mean rating are recomputed before the cutoff.
- `price` was crawled in 2023 too, and is **excluded from the re-ranker**. It was planned as a feature, and
  ranked third in the first version. A check showed why: whether a price is *known* tells the model that
  the item was still on sale at crawl time. At equal recent sales, items with a known price sold 2.1 to 2.6
  times more in the test period than items without one:

  | Sales in the last 90 days | Test sales / recent sales, price known | Price missing |
  |---|---|---|
  | 5–9 | 1.62 | 0.66 |
  | 10–29 | 1.59 | 0.78 |
  | 30–99 | 1.59 | 0.67 |
  | 100+ | 1.41 | 0.54 |

  In production, where the price at request time is known, it would be a legitimate feature.

## 3. Users and segments

Reported separately, never blended into one flattering average. History = interactions before the cutoff.

| Segment | History | Why |
|---|---|---|
| **Warm** (headline) | ≥ 5 | Where personalisation has something to work with |
| **Cold** | 1–4 | Most customers |
| **New** | 0 | No personalisation possible: tests the fallback |

At most 10,000 users per segment, drawn with a fixed seed. Users need at least one target.

**Cold-start items** are items with no interaction before the cutoff. Two views:
1. *End to end*: recall on cold targets when cold items compete with the whole catalogue.
2. *Within the cold pool*: each model ranks only the cold items. This isolates the ability to rank a new item.

## 4. Candidate pool

The full catalogue is ranked (no sampled negatives, which are known to change the order of models).
Items already bought are removed for all models alike. The catalogue includes items launched during the
window, since a shop knows what it sells, but none of their interactions. Collaborative models cannot
reach these items, and the misses count against them.

## 5. Metrics (K = 10 and 20)

| Metric | Definition |
|---|---|
| Recall | hits / number of targets |
| NDCG | DCG / DCG of the best possible top K |
| MAP | sum of precision at each hit / min(targets, K) |
| HitRate | 1 if any hit |
| MRR | 1 / rank of the first hit within the top K |
| Coverage | distinct items recommended / catalogue size |
| Diversity | mean pairwise cosine distance inside a list, on text embeddings |
| Novelty | mean −log2 of item popularity |
| Head share | share of slots given to the top 1% most popular items (popularity bias) |

Main selection metric: **NDCG@10 on warm users**. Differences between the final model and the best single
model come with a paired bootstrap 95% confidence interval over users.

## 6. Secondary check: leave-last-out

For each user with at least 5 interactions, the last positive is held out and the rest is history.
This is common in papers, so it helps comparison, but models see other users' futures. It is a
robustness check on the *ordering* of models, not a basis for conclusions.

## 7. What this protocol cannot show

- Offline hits only reward what users found without us. A good recommendation nobody saw counts as a miss.
- Reviews stand in for purchases: not all buyers write reviews, and review dates lag purchase dates.
- Each user-item pair appears once, so repeat purchases of consumables cannot be evaluated.

## 8. What changed after the protocol was written

The protocol promised one look at the test set. There were two complete runs, and this is why.

1. **First run.** The re-ranker was trained on one cutoff (the validation period). On the test it did not beat
   recent popularity: NDCG@10 0.0158 against 0.0182 for warm users, 0.0069 against 0.0294 for new users.
   The numbers are kept in `reports/results_temporal_v1_single_snapshot.json`.
2. **Cause.** Within one cutoff, item age and popularity identify individual products. The ranker could
   memorise them, and early stopping on other users of the same cutoff could not reveal it.
3. **Fix, chosen on validation only** (`reports/ranker.json`): train on five rolling cutoffs from 2021 to
   early 2022 and check on the later validation period.

   | Validation NDCG@10 | Warm | Cold | New |
   |---|---|---|---|
   | One cutoff | 0.0191 | 0.0171 | 0.0211 |
   | Rolling cutoffs | 0.0221 | 0.0187 | 0.0195 |
   | Rolling cutoffs + monotone constraints (chosen) | 0.0219 | 0.0181 | 0.0208 |
   | Recent popularity | 0.0088 | 0.0141 | 0.0215 |

   No ranker beat plain trending for new users, so they get the trending order.
4. **Second run.** These are the reported results.

The fix was selected without test data, but the decision to look for one came from a test result. The
reported numbers are therefore slightly less independent than a single run would be.
