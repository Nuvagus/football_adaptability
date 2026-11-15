# Five-minute university demonstration

## Prepare before presenting

From the repository in PowerShell, using the existing real local dataset:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps
# Only needed when models are absent or deliberately rebuilt:
.venv\Scripts\python.exe scripts/tune_models.py
.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. Keep **Show held-out players only** enabled. If
artifacts are missing, complete the README data-preparation steps first. A fresh
Git clone excludes provider data and fitted binaries. Train before the talk,
not during it. Once prepared, the app runs without an external football API.

The examples below were selected after examining actual saved model outputs:
one clear match to its observed role, one informative model disagreement with
the observed label, and one difference between algorithms. All three players
are held out and each has five eligible cached appearances. The values below
refer only to the specified match and current saved artifacts.

## 0:00–0:35 — Explain the question

“The model learns associations between match statistics and the position actually
played. Its scores are exploratory compatibility indicators, not proven chances
of succeeding after a position change.” Show the real player selector and match
selector. Mention that training and inference both use one player-match.

## 0:35–1:15 — A clear recorded-role example

Search **Declan Rice**, ID `statsbomb:3943`. Select **England vs United States,
25 November 2022**, match `3857272`. Recorded position: DM.

The app's Random Forest gives DM **91.35%**; Logistic Regression gives DM
**96.75%**. The forest's highest alternative, CM, is only **2.17%**. Use this to
explain that the app always ranks alternatives, even when the evidence for them
is weak. It is not obliged to recommend a move. The selected appearance has
95.98 observed minutes including added time.

## 1:15–3:05 — Explain a more interesting result

Search **Enzo Fernandez**, ID `statsbomb:38718`. Select **Argentina vs Croatia,
13 December 2022**, match `3869519`. Recorded position: DM. Both algorithms rank
CM first: **81.34% Logistic Regression**, **79.79% calibrated Random Forest**.
Explicitly say that this is a classification disagreement with the recorded role,
not proof that he should change position.

Choose CM in **Why does this player fit this position?** The training CM reference
contains **73 appearances from 40 other players**:

- Passes per 90: **42.62**, versus CM median **45.60**; within its middle 50%.
- Tackles per 90: **3.63**, versus median **1.76**; above the middle 50%.
- Mean event x: **50.42**, versus median **53.98**; within the middle 50%.

These comparisons describe similarities and differences; higher does not mean
better. Switch to Logistic Regression and compare CM against DM. Long-pass rate
contributes **+0.587** to the raw CM-minus-DM score, while crosses contribute
**−0.469**. These use actual standardized values and coefficient differences.
All features plus the intercept yield **1.904**, the raw log probability ratio.
Show the positive/negative chart and the full contribution table briefly.

## 3:05–3:35 — Optional second player/model contrast

Search **Denzel Dumfries**, ID `statsbomb:8125`. Select **Netherlands vs Ecuador,
25 November 2022**, match `3857274`. Recorded position: FB_WB. WINGER probability
is **49.61% Logistic Regression** and **79.84% calibrated Random Forest**.
Their disagreement illustrates model uncertainty. A wide-midfielder is included
in WINGER under this taxonomy. Alternatively, enable **Compare with another
player** to display two independently selected match profiles together.

## 3:35–4:35 — Research evaluation

Open **Model Performance**. Show baseline versus tuned macro F1. Raw tuned
Random Forest improves from **0.6227 to 0.6869** on 272 held-out appearances;
the app's training-selected calibrated forest scores **0.6551**. Explain that
calibration improves some reliability measures while reducing classification F1.
Show one confusion matrix, the small AM/CM supports, and a reliability curve.
Macro F1 weights each position equally, helping reveal poor rare-class results.
Global forest importance is not an explanation of a specific player.

## 4:35–5:00 — State limits honestly

The sample is one tournament, roles are simplified, and only eligible observed
matches are shown. Players are separated across training/test, but matches and
teams overlap. The holdout was already used in Week 9. Multi-position exposure
exists, but adaptation success was not measured. Broader temporal/external data
and outcomes after real position changes are needed for validation.
