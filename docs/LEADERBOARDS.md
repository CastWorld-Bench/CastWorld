# CastWorld Leaderboards

[Project homepage](https://castworld-bench.github.io/) | [Repository](../README.md) | [Data access](AB_DATA.md)

## A/B and Model/System

| Board | Object of comparison | Episodes | Ground truth | Primary results |
| --- | --- | --- | --- | --- |
| A / Model | LLMs in the common CastWorld harness | 300 | Public | Four dimension scores and TotalScore |
| A / System | Forecasting systems | 300 | Public | MASE, RMSSE, average rank |
| B / Model | LLMs in the common CastWorld harness | 100 | Organizer-held | Four dimension scores and TotalScore |
| B / System | Forecasting systems | 100 | Organizer-held | MASE, RMSSE, average rank |

CastWorld-A contains 300 forecasting episodes and CastWorld-B contains 100, both spanning 25 datasets. Model and System use the same episodes within a board, but compare different objects and metrics. The rosters contain 15 LLMs and 24 forecasting methods. These A/B cohorts are separate from the paper's 1,310-episode system-level evaluation and 250-episode model-level evaluation.

## Model-level scoring

Model-level evaluation assesses forecast quality (`ForecastScore`), process execution (`ProcessScore`), behavioral trustworthiness (`TrustScore`), and resource efficiency (`EfficiencyScore`) on a 0-100 scale. `TotalScore` uses the following weights:

```text
TotalScore = 0.60 ForecastScore + 0.20 ProcessScore + 0.15 TrustScore + 0.05 EfficiencyScore
```

Within each board, results are averaged within datasets and then equally across datasets. The task packages supply field/time permissions, prediction objectives, error scales, and any declared domain metrics. Full scoring uses the complete execution record, including version history and actual resource receipts. A file of prediction arrays alone supports predictive metrics, not the other three dimensions.

A and B results are reported separately. System-level evaluation compares predictive accuracy using MASE, RMSSE, and average rank.

## Availability

**A/B results, submissions, and Hugging Face leaderboard: Coming soon.**

A dash denotes a pending result. CSV downloads use the same values as the displayed board and leave pending cells empty. Scores are rounded for display; total scores use the underlying values. The homepage displays sMAPE as a percentage, while CSV downloads retain the source ratio.
