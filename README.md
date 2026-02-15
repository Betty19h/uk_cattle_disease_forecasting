# Predicting UK Cattle Disease Patterns from Climate and Population Data Using Explainable AI

Forecasting monthly **cattle disease diagnosis rates** in the UK using:
- **VIDA** surveillance diagnoses (2002–2024)
- UK **cattle population** series (aligned and interpolated to monthly)
- Met Office **HadUK-Grid** monthly climate variables

Models include:
- Seasonal Naïve baseline
- Random Forest Regressor
- Gradient Boosting Regressor
- LSTM (deep learning)
- SHAP explainability + rolling-origin evaluation + feature ablations

---

## Project structure (expected)

This repo assumes a structure broadly like:
cattle_disease_forcasting/
│
├── data/
│ ├── raw/ # Raw inputs (VIDA yearly CSVs, livestock raw, NetCDFs)
│ └── processed/ # Final processed CSVs (optional if you store outputs here)
│
├── Analysis/
│ ├── master_df.csv # Output of full merge (VIDA + population + climate)
│ ├── monthly_syndrome_df.csv # Output of EDA aggregation/feature creation
│ └── Images_Graphs/ # Saved EDA + results figures
│
├── Models/
│ ├── <SyndromeName>/ # Model outputs per syndrome (plots + SHAP)
│ ├── Model_Results_.csv
│ ├── SHAP_Importance_.csv
│ ├── RollingOrigin_.csv
│ └── LSTM_.keras / LSTM_predictions_*.csv
│
├── notebooks_or_scripts/
│ ├── Data_Processing_FINAL.ipynb (.md)
│ ├── EDA_FINAL.ipynb (.md)
│ └── Modelling_FINAL.ipynb (.md)
│
├── requirements.txt
└── README.md

If your actual folders differ (e.g. `Raw_Data/` instead of `data/raw/`), that’s fine — just keep the relative paths consistent with the notebooks/scripts.


---

## Data sources

### 1) VIDA (2002–2024)
- Multiple yearly CSV exports are read and concatenated.
- Diagnosis column is detected/standardised across years.
- Data is reshaped from month-wide format into a tidy long format:
  - `date`, `year`, `month`, `code`, `diagnosis`, `count`
- Cleaning includes:
  - removing APHA non-diagnostic codes (e.g. 980/991)
  - removing admin/screening entries
  - mapping diagnoses into long syndrome categories (`synd_long`) and short modelling categories (`syndrome`)
  - mapping broad aetiology classes (bacterial/viral/parasitic/etc.)

**Key output**
- `VIDA_2002_2024_Final.csv`

### 2) Livestock population (1992–2025 → trimmed to 2002–2024)
- Two sources are processed (1992–2006 and 2005–2025) then merged.
- Historical under-1 slaughter calves are split into male/female using learned month-specific ratios from later sexed data.
- Monthly interpolation fills internal missing months.
- Final dataset is trimmed to **Jan 2002–Dec 2024** to match VIDA.

**Key output**
- `Livestock_Population_2002_2024_Final.csv`

### 3) Climate (HadUK-Grid monthly)
From NetCDF files, monthly UK values are extracted for:
- `tas` (mean temp)
- `tasmax` (max temp)
- `tasmin` (min temp)
- `rainfall`
- `sfcWind` (wind)
- `sun` (sun hours)

**Key output**
- `merged_climate_data.csv`


---

## Environment setup

### Create and activate a virtual environment

**Windows (PowerShell)**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS/Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
## Pipeline overview

### Step 1 - Data processing (VIDA + population + climate)

Run the data processing notebook/script:
- Reads VIDA yearly files → merges → reshapes → cleans → syndrome + aetiology mapping

- Processes livestock data → merges old/new → interpolates → trims to 2002–2024

- Extracts HadUK-Grid monthly climate variables and merges into one CSV

- Performs final merge into a modelling dataset

**Main output**
- Analysis/master_df.csv

## Step 2 - EDA + monthly aggregation

EDA converts the master dataset into a modelling-friendly monthly table per syndrome:

- Aggregates to: Date × syndrome (monthly)

- Creates target:
    - diagnosis_rate_per_1000 = (count / cattle_total) * 1000

- Creates predictors:
    - beef_to_dairy_ratio
    - calendar month indicator for seasonality

**Main output**
- Analysis/monthly_syndrome_df.csv

**Figures saved**
- target time series, rolling mean, seasonal decomposition

- climate/population time series

- monthly seasonality boxplot

- ACF/PACF

- correlations + scatterplots

- climate anomalies correlation

- yearly trends

- PCA explained variance

## Step 3 - Feature engineering for modelling

Creates lag features (per syndrome) and exports one file per syndrome:
- Lags created: 1, 3, 6, 12 months for:

- target: diagnosis_rate_per_1000

- climate: tas, rainfall, sun_hours, wind

- population: cattle_total, beef_to_dairy_ratio

Final selected feature set used downstream includes:

- population: cattle_total, beef_to_dairy_ratio

- climate: tas, rainfall, sun_hours, wind

- target lags: lag_1, lag_3

- climate lags: lag_1, lag_3

- seasonality: month, winter_housing (Nov–Mar)

**Outputs**
- Analysis/master_df_modelling.csv

- Analysis/Final_Features_<syndrome>.csv (one per syndrome)

## Step 4 - Modelling (Naïve, RF, GBM)

For each syndrome file (Final_Features_*.csv):

- Fixed time splits:
    - Train: 2002–2020

    - Validation: 2021–2022

    - Test: 2023–2024

- Models:
    - Seasonal Naïve (sktime)

    - Random Forest (optionally tuned with RandomizedSearchCV + TimeSeriesSplit)

    - Gradient Boosting (optionally tuned similarly)

- Evaluation metrics:
    - MAE, RMSE, sMAPE, MASE, R²

**Outputs**
- Models/Model_Results_Long_All_Syndromes.csv

- Models/Model_Results_All_Syndromes.csv

- Models/SeasonalNaive_Results.csv

- Models/Best_Params_latest.csv (+ timestamped version)

- Predicted vs Observed plot per syndrome:
    - Models/<syndrome>/<syndrome>_Predicted_vs_Observed.png

## Step 5 - Explainability (SHAP)
For RF and GBM (per syndrome):
- SHAP bar importance plot

- SHAP beeswarm plot

- SHAP values per sample (CSV)

- Mean absolute SHAP importance table (CSV)

**Outputs**
- Models/SHAP_Importance_All_Syndromes.csv

- Models/SHAP_Top5_by_Syndrome_and_Model_*.csv

- Models/SHAP_Top5_AveragedAcrossModels_*.csv

- Models/SHAP_Heatmap_TopFeatures_meanAbsSHAP.csv

- Models/SHAP_Heatmap_TopFeatures_meanAbsSHAP.png

## Step 6 - Rolling-origin evaluation (forecast horizons)
Rolling-origin evaluation is run for RF + GBM across horizons:
- 1, 3, 6 months ahead

- expanding training window starting from an initial end date (e.g. 2016-12-31)

- step size equals the horizon (so origins move forward consistently)

**Output**
- Models/RollingOrigin_RF_GBM_AllSyndromes.csv

- Figure:
    - Analysis/Images_Graphs/Figure4_RollingOrigin_MAE_by_Horizon.png

## Step 7 - Ablation studies (feature subsets)
Ablation tests how performance changes when restricting features to:
- AutoOnly (target lags only)

- ClimateOnly

- AutoClimate

- FullModel (auto + climate + population + seasonality)

Run for both RF and GBM and for horizons 1, 3, 6.

**Outputs**
- Models/RollingOrigin_Ablation_RF.csv

- Models/RollingOrigin_Ablation_GBM.csv

- Figures:
    - Analysis/Images_Graphs/Figure5_Ablation_MAE_h{h}.png

## Step 8 - LSTM (deep learning)
For each syndrome:
- MinMax scaling of features and target

- Sequence length: 12 months

- Train/Val/Test splits as above

- Hyperparameter tuning using GridSearchCV (Scikeras wrapper)

- Early stopping + learning rate reduction

- Outputs predictions + saved model

**Outputs**
- Models/LSTM_<syndrome>.keras

- Models/LSTM_best_params_<syndrome>.json

- Models/LSTM_predictions_<syndrome>.csv

- Models/LSTM_summary_results.csv

- Figures:
    - Analysis/Images_Graphs/Figure3_LSTM_ActualVsPred_<syndrome>.png

## Tips / common issues
- Paths: notebooks use Windows-style relative paths like ..\..\Analysis\....
Run notebooks from the same working directory level they were authored for.

- Date frequency: modelling normalises to monthly period end (asfreq("ME")).

- Missing targets: missing diagnosis_rate_per_1000 is treated as 0 (no recorded diagnoses).

- Tuning runtime: RandomizedSearchCV and LSTM grid search can take a while.
Turn off tuning by setting TUNE = False for faster runs.

- TensorFlow: if installation fails, you can skip the LSTM section and still keep a complete multi-model approach (Naïve/RF/GBM + SHAP + rolling-origin).