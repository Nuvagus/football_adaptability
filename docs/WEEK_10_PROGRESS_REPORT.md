# Week 10 university progress report

During Week 10, I extended my football positional adaptability research into a
working interactive prototype. I first reviewed the existing preprocessing,
feature engineering, identity mapping and Week 9 models. The usable cohort
contained 1,359 StatsBomb player-match observations from 540 players in the 2022
World Cup, covering seven outfield position categories.

I tuned Logistic Regression with grid search and Random Forest with randomized
search. Both searches used player-grouped cross-validation and macro F1, while
preserving the existing 272-observation holdout. Imputation and scaling remained
inside the training pipelines. Tuned raw Logistic Regression achieved 76.10%
accuracy and 0.6562 macro F1. Tuned raw Random Forest achieved 80.15% accuracy and
0.6869 macro F1. I also compared sigmoid calibration using training-only grouped
predictions. This selected raw Logistic Regression and calibrated Random Forest
for the application, while documenting calibration's mixed effect on test metrics.

I built a Streamlit dashboard with interactive Plotly charts, searchable real
player names, match selection and model switching. The application displays
recorded positions, coverage information, ranked compatibility scores and
alternative positions. A dedicated explanation panel compares observed statistics
with training-position reference distributions. Logistic Regression explanations
use transformed feature values and coefficient differences to distinguish
supporting and weakening contributions. Random Forest importance is explicitly
labeled as global evidence. An optional comparison view supports two players.

I added tests for identity mappings, input validation, preprocessing, probabilities,
reference statistics, numerical explanations, artifact loading and application
interactions. I prepared reproducible verification commands, a technical report,
an evaluation figure and a five-minute demonstration guide using actual player
results. Models are trained offline and loaded from saved artifacts.

The prototype estimates statistical association with observed playing positions.
It does not establish successful positional adaptation. Limited tournament
coverage, imbalanced categories, shared match context and the reused Week 9
holdout remain important limitations requiring further research.
