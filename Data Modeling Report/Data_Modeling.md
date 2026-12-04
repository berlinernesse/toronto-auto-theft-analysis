# Data Modeling

Predict the **six-hour occurrence band** of a reported auto theft. The label is built from `OCC_HOUR`. After the 4 December 2026 pass, the kept features are location type, premises type, the 158-area neighbourhood name, police division, occurrence weekday, and occurrence year.

The change log in `Change_Log.md` records the path this section replaces and the missing-data rules that produced the current scores.

This extract has no outcome such as recovery, arrest, or loss. Every row is already “Theft Of Motor Vehicle,” so the modeling target has to be one attribute of the report. Time of day is that attribute: `OCC_HOUR` is filled on every row, and four bands stay easy to explain. Place is reported beside the model as a count of premises type within each band. A place classifier would have a heavy majority class (Outside is 45,439 of 82,746 rows) and, for neighbourhood, 158 classes.

Season is a frequency table, not a second model. Month, day-of-year, and the raw occurrence date would rebuild season exactly, so those columns stay out of the feature matrix.

The working notes and calculations are in `Data_Modeling.ipynb`.

## Time bands

| Band | Hours (`OCC_HOUR`) |
|---|---|
| Night | 0–5 |
| Morning | 6–11 |
| Afternoon | 12–17 |
| Evening | 18–23 |

Occurrence hour already peaks at 22 (7,288 rows). Evening is the band that contains that peak. The median hour is 16 and the standard deviation is 7.61, so the bands are broad on purpose.

## Features

| Column | Role |
|---|---|
| `LOCATION_TYPE` | Feature. Kept after information gain (score 0.0538). Blank values are filled from the training mode. |
| `PREMISES_TYPE` | Feature. Seven place groups. Score 0.0443. |
| `NEIGHBOURHOOD_158` | Feature. Current neighbourhood name. `NSA` is filled from the training mode. Score 0.0282. |
| `DIVISION` | Feature. `NSA` is filled from the training mode. Score 0.0057. |
| `OCC_DOW` | Feature. Weekday of the occurrence, with the padding spaces removed. Score 0.0024. |
| `OCC_YEAR` | Feature. Standardized because the classifier is logistic regression. Score 0.0029. |
| `season` | Mapped from `OCC_MONTH` for the season count. Pruned from the classifier (score 0.0004). |
| `time_band` | Label, mapped from `OCC_HOUR`. |

| Left out | Reason |
|---|---|
| `OBJECTID` | Row identifier. |
| `EVENT_UNIQUE_ID` | Police occurrence identifier. It repeats, so it is not the modeling unit. |
| `UCR_CODE`, `UCR_EXT`, `OFFENCE`, `CSI_CATEGORY` | Constant on every row. |
| `OCC_HOUR` | Source of the label. |
| `OCC_MONTH`, `OCC_DOY`, `OCC_DATE` | Finer copies of season. Season itself was pruned. |
| `REPORT_HOUR` | Hour the report was taken. Correlation with occurrence hour is 0.13. |
| Report date and its parts | Timing of the report, not the occurrence band. |
| `HOOD_158` | The same place as `NEIGHBOURHOOD_158`. |
| `HOOD_140`, `NEIGHBOURHOOD_140` | Older geography of the same place. |
| `LONG_WGS84`, `LAT_WGS84`, `x`, `y` | Coordinate 0 is treated as missing, and the coordinates stay out of the model. |
| Missingness indicators | All four scored under 0.001 and were pruned. |

## Process

1. **Transformations.** Treat true blanks, `NSA`, coordinate 0, and the six sentinel occurrence dates as missing. Keep those six rows. Strip weekday padding. Map the hour to a band and the month to a season. After the split, fill each category with its training mode and `OCC_YEAR` with its training median, and record whether division, location type, neighbourhood, or the calendar fields were missing. A second fill, the training mode inside the same time band, is scored only as a comparison. Test rows in that comparison use the training-wide mode. One-hot encode the categories. Standardize `OCC_YEAR` because the classifier is logistic regression.
2. **Feature selection.** Pandas drops identifiers, constants, columns that copy the label, both coordinate pairs, the neighbourhood code, and the 140-area map. Scikit-learn ranks the remaining columns with `mutual_info_classif` on the training rows, after the fill. A score under 0.001 is pruned.
3. **Split.** NumPy index array, then `train_test_split` with an 80/20 stratified split on the time band (`random_state=42`). The fill, the encoder, the scaler, and the mutual-information scores are fit on the training rows.
4. **Imbalanced classes.** Compare training-band shares before choosing a remedy. A band is treated as rare only when it is under 5 percent of the training rows. Morning is the smallest band, at 13.9 percent, so the reported model leaves the weights alone. Resampling is not used: the features are categories, and a synthetic row would mix divisions and weekdays.

## Assumptions

1. The supervised question is: for a reported auto theft, which six-hour occurrence band does it fall in?
2. The unit of the model is the offence row, identified by `OBJECTID`. `EVENT_UNIQUE_ID` repeats on 7,432 occurrences, and one occurrence contributes as many as 20 rows.
3. Candidate features are location type, premises type, the 158-area neighbourhood name, police division, occurrence weekday, season, and occurrence year, plus a missingness indicator for each field that was recoded as missing. Information gain decides which of those stay. The label comes only from `OCC_HOUR`.
4. Report hour stays out. It records when the report was taken, and its correlation with occurrence hour is 0.13.
5. Season is a frequency table. It was also a candidate feature and was pruned, because its information gain was 0.0004. Month, day-of-year, and the raw occurrence date stay out so the model cannot rebuild season from a finer copy of the same date.
6. `NSA`, coordinate 0, a blank location type, and a sentinel occurrence date all count as missing. Coordinates are not used as features. The neighbourhood code and the 140-area map are not used, because each would enter the same place a second time.
7. A stratified 80/20 split estimates how well the pattern holds on other reports in this same extract. It does not estimate a future year.
8. The fill, the encoder, the scaler, and feature selection are fit on the training rows only. A fill that uses the time band is not applied to a test row.
9. Class weights or resampling are used only if the training bands show a rare class. The expectation is that all four bands are large enough to leave as they are.
10. Counts are counts of reports. They are not rates per person or per vehicle.
11. The 2023 peak and the later decline describe reported volume. The file cannot separate a change in theft from a change in reporting.

## Constraints

- The extract contains one offence only: UCR 2135 / 210, “Theft Of Motor Vehicle,” from 1 January 2014 through 30 September 2026.
- 2026 has 5,699 rows and stops at 30 September. It is out of full-year and full-season comparisons.
- Six rows have blank occurrence year, month, and weekday. Their occurrence dates are 1969, 1978, 1990, and 1996. Those calendar fields are missing. The rows stay in the classifier and stay out of the season table.
- Weekday names are padded with spaces to 10 characters.
- The clock time on `REPORT_DATE` and `OCC_DATE` is midnight Eastern stored in UTC. The real hours are `REPORT_HOUR` and `OCC_HOUR`.
- Published coordinates are moved to the nearest intersection. 891 rows are the placeholder 0. 931 neighbourhood rows and 414 division rows are `NSA`. 18 location types are blank.
- Neighbourhood code and neighbourhood name are the same place. The 158-area map and the 140-area map are different geographies.
- Outside, House, Commercial, and Apartment rise and fall together across 2014–2025 (correlations 0.78 to 0.95). The yearly spike is citywide.
- Twelve complete years are enough to see the volume trend. They are a thin sample for forecasting the next year’s total. This model does not make that forecast.

## Key findings

**This extract is not fit for training a model that predicts a future theft.** Every row is already a completed auto-theft report. There is no recovery, arrest, or loss column, so “returned or not” cannot be learned from this file. The supervised label is the occurrence band of a report that already happened. Place, neighbourhood, division, weekday, and year do not separate that band beyond the base rate.

**The useful results are counts, not predictions.** Evening holds 44 percent of records, and hour 22 is the peak inside it. Autumn is the busiest season in 2014–2025, with the four seasons only spanning 23.2 to 27.2 percent. Outside dominates morning, afternoon, and evening. House leads at night.

**The required classifier still has to be built, scored, and served.** A reread of the assignment sets logistic regression and decision trees as the minimum. The logistic model already scores **0.451** on the holdout and **0.454** on five-fold cross-validation. A dummy that always predicts Evening scores **0.440**. That gap is about one percentage point, and Evening recall is **0.918**. The API should expose this classifier and say that the probabilities sit too close to the Evening base rate to guide a decision.

These figures come from the exploration already saved in `results/`.

- Volume on complete report years averages about 6,421 records. It stays near 3,500–3,800 through 2017, peaks at **12,652 in 2023**, then falls to 9,693 in 2024 and 7,427 in 2025.
- Thefts are recorded most often at **hour 22**. Reports are taken most often at **hour 7**.
- Outside accounts for 45,439 rows. Parking lots are the largest location type (30,164), then single homes (24,896) and streets (15,064).
- D23 has the most division rows (11,105). West Humber-Clairville has the most neighbourhood rows (6,279). Both are raw totals.
- September has the most occurrence and report rows. February has the fewest report rows. Thursday has the most report rows and Sunday the fewest.

These figures are calculated in `Data_Modeling.ipynb`.

**Season, occurrence years 2014–2025.** Autumn has the most records, and the four seasons sit close together.

| Season | Records | Share |
|---|---:|---:|
| Winter | 17,846 | 23.2% |
| Spring | 18,767 | 24.4% |
| Summer | 19,494 | 25.3% |
| Autumn | 20,953 | 27.2% |

**Time band, all modeling rows.** Evening is the largest band. Morning is the smallest and still has 11,473 rows.

| Band | Records | Share |
|---|---:|---:|
| Night (0–5) | 17,673 | 21.4% |
| Morning (6–11) | 11,473 | 13.9% |
| Afternoon (12–17) | 17,225 | 20.8% |
| Evening (18–23) | 36,369 | 44.0% |

**Premises mix inside each band.** Outside is the largest share in the morning (63.5%), afternoon (68.9%), and evening (53.2%). House is the largest share at night (44.5%) and rises again in the evening (35.2%). That is the place pattern: daytime reports concentrate outside, and night reports shift toward houses.

**Feature scores, training rows only, after the 4 December fill.** Mutual information with the time band. The fill is the training mode, which ignores the label. A score under 0.001 is pruned.

| Feature | Score |
|---|---:|
| Location type | 0.0538 |
| Premises type | 0.0443 |
| Neighbourhood, 158-area name | 0.0282 |
| Division | 0.0057 |
| Occurrence year | 0.0029 |
| Weekday | 0.0024 |
| Season | 0.0004 |

Season is left out. The four missingness indicators also score under 0.001 and are left out. Location type and premises type both stay. Location type is the detail underneath premises type, so the two columns share place information. The class-mode fill, computed inside each training time band, changes these scores by less than 0.0003.

**Test result.** Logistic regression on the six kept columns scores **0.451**. A dummy that always predicts Evening scores **0.440**. The gap is 0.012. The same classifier after the class-mode fill also scores 0.451, so the reported model uses the fill that ignores the label. Evening recall is 0.918. Macro F1 is 0.252, against 0.153 for the dummy. Morning is 13.9 percent of the training rows, so the reported model does not use class weights. Of 16,550 test rows, 2,495 share an occurrence id with the training set.

The wider place columns move the score off the dummy by more than the earlier premises-and-division model did. They still do not pin down the hour. The useful time result remains the band count itself: Evening holds 44 percent of the records, and the peak hour inside it is 22.

### What the API should do

Serve the chosen pipeline with Flask, and persist it with pickle. The pipeline has to include the training-fold fill, the one-hot encoder, the year scaler used by logistic regression, and the classifier. A tree does not use the scaler.

The client sends `LOCATION_TYPE`, `PREMISES_TYPE`, `NEIGHBOURHOOD_158`, `DIVISION`, `OCC_DOW`, and `OCC_YEAR`. The response returns the predicted band and the probability of each of the four bands. The page and the API response should state that these probabilities stay close to the Evening base rate of 44 percent, and that the service does not estimate the chance of a future theft.

Score the deployed model on held-out rows that were not used to train it. Postman is the minimum client. Recommend the model with the higher macro F1 once logistic regression and a decision tree have both been scored. If both remain within about a point of the Evening dummy, deploy the required classifier and keep the written conclusion: this file does not support operational prediction.

## Technologies

| Technology | Use in this section |
|---|---|
| Python | Notebook for the modeling steps. |
| Pandas | Cleaning, the season and time-band columns, and the season and premises-by-band counts. |
| NumPy | Index array for the split, and the numeric summaries already produced in exploration. |
| scikit-learn | `train_test_split`, `OneHotEncoder`, `StandardScaler`, `mutual_info_classif`, logistic regression, and `DummyClassifier`. |
| Matplotlib and Seaborn | Season counts, the premises-by-band chart, and the confusion matrix. |
