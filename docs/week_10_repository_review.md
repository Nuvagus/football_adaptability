# Week 10 repository review

The starting commit was `89f5dd6`. Before implementation, the review covered the
repository tree, Weeks 6/8/9 documentation, preprocessing and feature definitions,
position taxonomy, model inputs, splitting/evaluation code, tests, CI and available
local datasets and model artifacts. No separate Week 7 stage or AGENTS.md exists.
The original test suite passed: **99 tests**. Seven pre-existing modified generic
reports are unrelated to this work and must remain outside its commit.

The cleaned event table has 3,785 player-matches (1,995 StatsBomb, 1,790 Wyscout).
The verified Week 9 cohort is 1,359 StatsBomb World Cup 2022 appearances from 540
players in 64 matches. It has 30 reviewed predictors and seven outfield labels:
CB, FB_WB, DM, CM, AM, WINGER and FORWARD. One pass-completion value is missing.
There are 1,087 training and 272 test appearances, separated by player.

Week 9 saved actual imputation/scaling/classifier Pipelines for a dummy model,
Logistic Regression and Random Forest. Test accuracy/macro F1 were respectively
0.2206/0.0516, 0.7500/0.6512 and 0.7904/0.6227. The held-out observations were
already examined in Week 9; retaining that split allows comparison, but it is not
a newly untouched external validation set.

Names, provider IDs, match dates, teams, opponents and exposure metadata already
exist in the cleaned appearances. The source-qualified identity registry contains
54,581 entries. Registry joins use source/player IDs, never names. Missing names
will use an explicitly identified provider-ID fallback. The dashboard will run
inference on an individually selected eligible match, not on season aggregates.

Reuse `week9.load_inputs`, `build_dataset`, `verify_observed_labels`, `make_splits`,
`make_models`, `calculate_metrics` and the existing feature allowlist. Reference
distributions must be computed using training appearances only. Preserve all raw,
upstream processed and Week 9 artifacts. Save new artifacts under Week 10 paths.

Wyscout lacks reliable exact minutes and fine-grained observed match roles.
Transfermarkt's 143,562 cleaned appearances and 13,956 season summaries lack
observed interval labels and a compatible event feature matrix. Tracking/360
samples are separate. PFF/Kaggle inputs are unavailable. These sources cannot be
pooled into the demonstration. No progressive passes, duels won, off-ball ability,
adaptation-success target or future transfer outcome is available.

Streamlit and Plotly were initially missing and are added as dependencies.
The checkout has no configured Git remote; the destination has been requested.
Raw data, row-level predictions and fitted binaries remain local under the
existing repository policy; offline regeneration is provided.
