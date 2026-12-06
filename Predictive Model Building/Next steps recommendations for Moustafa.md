# Next steps recommendations for Moustafa

> **Want to go straight to what you have to do?** Jump to [Deliverables](#deliverables) (line 56).
>
> **Don't use `HousevsElsewhere_Model.ipynb`.** It predicts a different target (house vs elsewhere), so its scores and ROC curves don't apply here. Everything for this step is in `TimeBand_Model.ipynb`.

This is the handoff from predictive model building (MJ) to model scoring and evaluation. The models are in `Predictive Model Building/TimeBand_Model.ipynb`, sections 1–8.

**The test rows have not been used for anything yet.** No model was scored on them, and no setting was picked with them. Scoring them is the first step of your part.

## What the model building step did

**Label.** `time_band` comes from `OCC_HOUR`: Night 0–5, Morning 6–11, Afternoon 12–17, Evening 18–23. Evening is 44.0% of rows, Night 21.4%, Afternoon 20.8%, Morning 13.9%.

**Data rules.** These are Peter's 4 December rules (`Data Modeling Report/Change_Log.md`).
- Six features: `LOCATION_TYPE`, `PREMISES_TYPE`, `NEIGHBOURHOOD_158`, `DIVISION`, `OCC_DOW`, `OCC_YEAR`.
- `NSA`, blanks, and the six sentinel dates count as missing. Their rows are kept.
- The gaps are filled inside each pipeline, from the training rows only.
- Split: 80/20, stratified, `random_state=42`. That gives 66,196 training rows and 16,550 test rows.
- **2,495 of the 16,550 test rows share an `EVENT_UNIQUE_ID` with a training row.** One case can have several stolen cars, with the same place and the same time.

**Models (section 7).** Logistic regression, decision tree, random forest.

**Tuning (section 8).**
- `GridSearchCV` with 5-fold cross-validation on the **training rows only**.
- The folds keep each case ID together (`StratifiedGroupKFold`). With plain folds, an unlimited tree remembered repeated case rows and looked much better than it was: macro F1 0.358 with plain folds against 0.306 with grouped folds.
- **Rule for "best":** the setting's accuracy has to be at least 0.440 (always guessing Evening). Among those settings, the highest macro F1 wins.

| Model | Best settings | 5-fold macro F1 | 5-fold accuracy |
|---|---|---:|---:|
| Logistic Regression | `C=10` | 0.259 | 0.454 |
| Decision Tree | no depth limit, `min_samples_leaf=50` | 0.304 | 0.446 |
| Random Forest | no depth limit, `min_samples_leaf=5` | 0.293 | 0.456 |

These are training-row scores. They are not the final result. The comparison on the test rows is yours.

## What you get

| Name in the notebook | What it is |
|---|---|
| `tuned_models` | Dictionary with the three tuned pipelines, trained on all the training rows. **These are the models to score.** |
| `models` | The same three models with their starting settings, if you want a before/after comparison |
| `X_test`, `y_test` | The 16,550 test rows |
| `X_train`, `y_train`, `groups_train` | The training rows and their case IDs |
| `idx_train`, `idx_test` | The row numbers of the split, for finding `EVENT_UNIQUE_ID` |
| `BAND_ORDER` | `["Night", "Morning", "Afternoon", "Evening"]` |

To use them, make a notebook in the `Predictive Model Building` folder whose first cell is:

```python
%run TimeBand_Model.ipynb
```

It reruns sections 1–8, and the tuning takes about 12 minutes. The data path in the notebook is relative (`../datasets/...`), so your notebook must be in the same folder.

## Deliverables

1. **An `.ipynb` file** that scores the three tuned models on the test rows (accuracy, macro F1, ROC-AUC, confusion matrices, ROC curves), compares them with a model that always says Evening, and ends with **your conclusion on which model is best**.
2. **The best model's name and settings, sent to Kiana**, so she can pickle it for the API.

## Things not to do

- Don't change the settings or refit the models using the test rows. The settings are already fixed.
- If you add cross-validation, keep each case ID in one fold (`StratifiedGroupKFold` with `groups=EVENT_UNIQUE_ID`). Plain folds let repeated case rows inflate the scores.
- Don't pick the best model by accuracy alone. Always guessing Evening already gets 0.440.
- Don't draw ROC curves straight from `predict_proba`. Its columns are in alphabetical order (Afternoon, Evening, Morning, Night), so reorder them to `BAND_ORDER` first.
- Don't build on `HousevsElsewhere_Model.ipynb` or its ROC section. That is the earlier target, not this model.
- Ignore `time_band_model.pkl` in this folder. It is an old, untuned random forest. Kiana makes the final one from your choice.

## Check value

The **starting** logistic regression (`models["Logistic Regression"]`) on the test rows should land on Peter's reference: accuracy 0.451, macro F1 0.252, Evening recall about 0.92. If you get these, the notebook loaded correctly.

