# Next steps recommendations for MJ

This is the handoff for the model, the scores, and the API. The working numbers are in `Data_Modeling.md`, `Change_Log.md`, and the last section of `Data_Modeling.ipynb`.

The cells above that last notebook section are the earlier path. They drop the six sentinel rows and keep `NSA` as a category. Use the 4 December rules below instead.

The requirements were read again before this note. **Logistic regression and decision trees are the minimum.** Both have to be fit, scored, and compared. The assignment also asks for confusion matrices, ROC curves, a chosen model, a Flask API, pickle, and a client tested on held-out rows. Postman is the minimum client.

## What to build

Predict the six-hour occurrence band of a reported auto theft.

| Band | Hours (`OCC_HOUR`) |
|---|---|
| Night | 0–5 |
| Morning | 6–11 |
| Afternoon | 12–17 |
| Evening | 18–23 |

`OCC_HOUR` is complete. Do not impute the label.

## Missing values

Treat these as missing, and keep the rows:

- True blanks
- `NSA` on division and on `NEIGHBOURHOOD_158`
- Coordinate 0
- The six sentinel occurrence dates (1969, 1978, 1990, 1996), whose year, month, and weekday are blank

Coordinates are counted and then left out of the model. There are 891 placeholder points, 931 neighbourhood `NSA` rows, 414 division `NSA` rows, 18 blank location types, and 6 calendar rows.

Fill **after** the split, on the training rows only:

- Category: most common training value
- `OCC_YEAR`: training median (2022 on the current split)

Do not fill a cell with the most common value inside its time band. That fill was compared and scored the same, and it uses the label. Do not add the missingness flags back. All four scored under 0.001.

## Features

Keep:

- `LOCATION_TYPE`
- `PREMISES_TYPE`
- `NEIGHBOURHOOD_158`
- `DIVISION`
- `OCC_DOW` (strip the padding spaces)
- `OCC_YEAR` (scale it for logistic regression only)

Leave out: season, missingness indicators, both coordinate pairs, `HOOD_158`, both 140-area columns, `OCC_HOUR`, `OCC_MONTH`, `OCC_DOY`, `OCC_DATE`, report hour, the report calendar, identifiers, and `UCR_CODE`, `UCR_EXT`, `OFFENCE`, `CSI_CATEGORY`.

One-hot encode the categories with `handle_unknown="ignore"`. Put the imputer, the encoder, and the scaler inside the pipeline so a later fit cannot leak the test fold.

## Split and class balance

- NumPy index, then `train_test_split`
- 80/20, `random_state=42`, stratified on `time_band`
- Morning is 13.9 percent of training rows
- Use class weights only if a training band is under 5 percent
- Do not use SMOTE

Of 16,550 test rows, 2,495 share an `EVENT_UNIQUE_ID` with the training set. Report that overlap beside the accuracy. The required split stays the random stratified split.

## Scores already on the logistic model

Use these as a check. A new logistic fit on the same rules should land close to them.

| Check | Score |
|---|---:|
| Holdout accuracy | 0.451 |
| Five-fold cross-validation accuracy | 0.454 |
| Dummy, always Evening | 0.440 |
| Evening recall | 0.918 |
| Macro F1 | 0.252 |
| Dummy macro F1 | 0.153 |

Information gain on the training rows, after the training-mode fill: location type 0.0538, premises type 0.0443, neighbourhood 0.0282, division 0.0057, occurrence year 0.0029, weekday 0.0024, season 0.0004. Season is pruned.

## How to choose the model

Fit logistic regression and a decision tree on the same matrix. For each one, report accuracy, macro F1, a confusion matrix, and a one-vs-rest ROC. Keep the Evening dummy in the same table.

Choose the model with the higher macro F1. Accuracy alone hides a model that almost always says Evening. If both models stay within about a point of the dummy, deploy the required classifier and state in the report that it is not accurate enough to predict when a theft happens.

## What the API should do

- Flask service
- Pickle the whole pipeline, then load that file in the API
- Accept the six kept features
- Return the predicted band and the probability of Night, Morning, Afternoon, and Evening
- Say in the response that the probabilities sit close to the Evening base rate of 44 percent
- Say that the service does not estimate the chance of a future theft
- Test it with held-out rows, using Postman at minimum

## Findings to leave as counts

These stay in the report even when the classifier is weak.

- Autumn is the busiest season in occurrence years 2014–2025: Winter 23.2%, Spring 24.4%, Summer 25.3%, Autumn 27.2%. The 2026 rows stop on 30 September and stay out of that table.
- Evening is 44.0% of bands, Afternoon 20.8%, Night 21.4%, Morning 13.9%.
- Outside is the largest share in the morning (63.5%), afternoon (68.9%), and evening (53.2%). House is the largest share at night (44.5%).
- Report year and occurrence year correlate at 0.998. Report hour and occurrence hour correlate at 0.13, which is why report hour stays out.
- Annual premises totals move together (0.78 to 0.95). The yearly spike is citywide.
- Counts are report counts, not rates per person or per vehicle.
