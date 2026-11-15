# Week 9 university progress report

During Week 9, I developed and evaluated an initial machine learning workflow for
predicting observed football positions from player performance. I reviewed the
existing repository, cleaned datasets, preprocessing functions and Week 8 outputs
before selecting the training data. The usable sample contained 1,359 StatsBomb
player-match observations from 540 players in the 2022 men's World Cup. Seven
outfield positional classes were retained. Other providers were excluded because
their available minutes, labels or performance measurements did not meet the
requirements of this experiment.

I selected 30 existing indicators covering passing, shooting, dribbling, defensive
actions and recorded event locations. Identifiers, position labels and eligibility
metadata were excluded from the predictors. Only one selected-feature value was
missing. Median imputation and logistic-regression scaling were fitted exclusively
within training partitions, leaving the original measurements unchanged.

The implementation compares a majority-class DummyClassifier, logistic regression
and random forest. A reproducible split allocated 1,087 observations to training
and 272 to testing, with no player appearing in both partitions. Five-fold grouped
cross-validation was also performed within the training partition.

On the held-out players, dummy accuracy was 22.1%, logistic-regression accuracy
was 75.0%, and random-forest accuracy was 79.0%. However, logistic regression
achieved the highest macro F1-score, 0.651, compared with 0.623 for random forest
and 0.052 for the baseline. The forest failed to identify any central-midfielder
test observations, demonstrating why overall accuracy alone is insufficient.

The workflow exports trained models, evaluation tables, four figures, feature
inventories and configuration records. All 99 automated tests passed, including
30 new modeling tests. Lint and formatting checks passed, and an independent
repeat produced 29 byte-identical artifacts.

These results concern observed-position classification, not validated positional
adaptability. Shared matches, unequal class sizes and tournament-specific context
limit generalization. Week 10 will prioritize grouped tuning, feature comparisons,
minority-class performance and stronger external validation before interpreting
probabilities as compatibility indicators.
