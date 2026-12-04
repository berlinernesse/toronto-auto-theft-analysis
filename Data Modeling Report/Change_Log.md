# Modeling change log

This file records decisions that change the data-modeling path, why they were made, and which results they replace. Newest entry first.

## 2026-12-04 — Backtrack on missing values and feature pruning

**Status:** Confirmed and fit. The reported model uses the fill that ignores the label. The class-mode fill was scored beside it and did not change the test result.

### What the previous path did

The notes in `Data_Modeling.md` and `Data_Modeling.ipynb` treated the published file as already dense.

- The label is a six-hour occurrence band built from `OCC_HOUR` (Night 0–5, Morning 6–11, Afternoon 12–17, Evening 18–23).
- Six rows with blank occurrence year, month, and weekday were dropped. Those occurrence dates are 1969, 1978, 1990, and 1996.
- `NSA` was kept as its own category. Coordinate 0 was left unused. The 18 blank `LOCATION_TYPE` values never entered the model, because location type was not a feature.
- Candidate features were premises type, division, occurrence weekday, season, and occurrence year.
- Information gain was `mutual_info_classif`, fit on the training rows only. Season scored 0.0004 and was pruned. Premises type scored 0.0444. Division, year, and weekday scored between 0.0024 and 0.0059.
- Logistic regression accuracy was 0.442. A dummy that always predicts Evening scored 0.440. Class weights were not used in the reported model, because Morning is 13.9% of rows. A balanced-weight check scored 0.292.

### Why this is being reopened

The modeling section is being revisited because the extract is being treated as noisy, with empty cells that look missing at random conditional on observed fields (MAR). The previous path mostly dropped or ignored those cells instead of imputing them or marking them.

### What is actually empty

These are the counts from the exploration profile. They are the baseline for whatever rule is confirmed next.

| Pattern | Rows | How the previous path treated it |
|---|---:|---|
| Blank `OCC_YEAR`, `OCC_MONTH`, `OCC_DAY`, `OCC_DOY`, `OCC_DOW` | 6 | Dropped. `OCC_DATE` is filled with a pre-2000 sentinel, and `OCC_HOUR` is filled. |
| Blank `LOCATION_TYPE` | 18 | Ignored, because the column was not a feature. |
| `NSA` on neighbourhood / division | 931 / 414 | Kept as a real category meaning “not assigned.” |
| Latitude and longitude of 0 | 891 | Treated as an unknown point and left out of the model. |
| `OCC_HOUR` | 0 blank | Source of the label. There is nothing to impute on the target. |

Pandas nulls are 24 cells at most. The larger gaps are coded placeholders, not NaN.

### Methods under consideration

1. **Imputation and missingness indicators.** Feasible. An indicator column records that the original value was absent, and a fill (mode for a category, median for a number) is fit on the training rows only. This matches a MAR working assumption when the blank can be related to fields that are observed, such as premises type or division. The six sentinel dates look more like a publishing rule than MAR: the date exists and the year parts were left blank.
2. **Mode inside the same target class.** Feasible only as a training-fold statistic. Filling a feature with the most common value among rows that share the label uses the label to build the feature. Fit on the full file, that leaks into the test score and into information gain. Fit on the training rows only, it still makes the feature look more related to the label than a fill that ignores the label. With 24 true blanks the numerical effect is small. If `NSA` and coordinate 0 are recoded as missing first, the effect is large.
3. **Information gain.** Feasible, and already used once. `mutual_info_classif` is the information-gain score for this label. The next run has to happen after the confirmed fill, on the training rows only. A high score on a column that was filled from the target class would be an artifact of that fill.

### Still in force until a new result replaces it

- The label is not a future theft. It is the occurrence band of a report that already happened.
- Report hour stays out of a model whose label comes from occurrence hour. Their correlation is 0.13.
- Identifiers and the four constant offence columns do not separate rows.
- Encoder, scaler, imputer, and information gain are fit on the training rows only.
- 2026 stops on 30 September and stays out of full-season totals.

### What was confirmed

- **What counts as missing.** True blanks, `NSA`, coordinate 0, and the six sentinel occurrence dates all count as missing. The six sentinel rows stay in the model. Their year, month, weekday, and season are missing. `OCC_HOUR` is still complete, so the label is not imputed.
- **Fill.** Both rules were fit on the training rows of the same 80/20 stratified split (`random_state=42`). The reported fill ignores the label: training mode for each category, training median for `OCC_YEAR`, plus a missingness indicator. The comparison fill uses the most common training value inside the same time band. Test rows in that comparison use the training-wide mode, because the test label is unknown.
- **Information gain.** `mutual_info_classif` was rerun after the fill, on the training rows. Location type and the 158-area neighbourhood name were reopened. Coordinates stayed out. The neighbourhood code was left out because it is the same place as the name. The 140-area map stayed out because it is a second geography. A score under 0.001 is pruned.

### What the new run found

Missing rows after the confirmed rule: 6 calendar rows, 414 divisions, 18 location types, 931 neighbourhoods, 891 coordinate placeholders. The coordinate placeholders are counted and then left out of the feature matrix.

The training mode is Outside, division D23, Thursday, Autumn, parking lots, West Humber-Clairville (1), and year 2022. Inside a time band, the mode changes for premises (Night is House), division (Morning is D32), weekday, season, and location type (Night and Evening are single homes). Neighbourhood and year do not change by band. Neighbourhood is the largest imputed column, so most filled cells are the same under both rules.

Information gain on the training rows, after the fill that ignores the label:

| Feature | Score | Training levels |
|---|---:|---:|
| Location type | 0.0538 | 41 |
| Premises type | 0.0443 | 7 |
| Neighbourhood, 158-area name | 0.0282 | 158 |
| Division | 0.0057 | 17 |
| Occurrence year | 0.0029 | 22 |
| Weekday | 0.0024 | 7 |
| Season | 0.0004 | 4 |
| Division was missing | 0.0003 | 2 |
| Neighbourhood was missing | 0.0002 | 2 |
| Calendar was missing | 0.0001 | 2 |
| Location type was missing | 0.0000 | 2 |

Season and all four indicators are pruned. The class-mode scores sit within 0.0003 of these. Filling from the label did not inflate information gain here, because the two biggest imputed columns have the same fill in every band.

Test rows: 16,550. A dummy that always predicts Evening scores 0.440. Logistic regression on the six kept columns scores 0.451 after the reported fill and 0.451 after the class-mode fill. The gap over the dummy is 0.012, compared with 0.002 on the previous five-column model. Evening recall is still about 0.92. Macro F1 rises from the dummy’s 0.153 to about 0.252. Morning is 13.9% of training rows, so class weights stay off. Of the test rows, 2,495 share an occurrence id with the training set.

### What this replaces

The reported feature list is now location type, premises type, neighbourhood name, division, occurrence year, and weekday. Season is out. `NSA` is no longer a modeled category. The six sentinel rows are in the model, with their calendar fields filled from the training fold. The previous accuracy of 0.442 against a dummy of 0.440 is the result this run replaces.
