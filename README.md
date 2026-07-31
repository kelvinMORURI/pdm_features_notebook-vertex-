# Predictive Maintenance (PdM) Visualizations

This README explains the charts generated across the Jupyter notebooks (`pdm_lab_notebook.ipynb` and `pdm_features_notebook.ipynb`) in direct context with the two underlying CSV datasets included in the workspace:
* **`pdm_synthetic_sensor_data.csv`** (2,640 rows × 16 columns) — Raw telemetry data captured across assets, depots, and shifts.
* **`pdm_synthetic_features.csv`** (2,640 rows × 20 columns) — Preprocessed telemetry extended with 6-window rolling transformations (`vibration_roll_mean_6`, `vibration_rms_6`, `vibration_peak_to_peak_6`, `temp_roll_mean_6`).

---

## 1. Datasets at a Glance

| Dataset | File Path | Key Columns Used in Charts | Purpose |
| :--- | :--- | :--- | :--- |
| **Raw Telemetry** | `data/pdm_synthetic_sensor_data.csv` | `shift`, `depot`, `vibration_g`, `pressure_psi`, `timestamp`, `asset_id` | Initial data validation, hypothesis testing ($t$-test & ANOVA), and baseline raw time-series visualization. |
| **Engineered Features** | `data/pdm_synthetic_features.csv` | `vibration_rms_6`, `vibration_peak_to_peak_6`, `temp_roll_mean_6`, `vibration_roll_mean_6`, `health_status`, `fault_type` | Multi-variable correlation analysis, health state separation, signal smoothing, and fault mode characterization. |

---

## 2. Notebook 1: `pdm_lab_notebook.ipynb` (Statistical Foundations & PdM Lab)

### Chart 1: Vibration Distribution by Shift
* **Data Source:** `pdm_synthetic_sensor_data.csv`
* **Columns Evaluated:** `shift` (`Day` vs. `Night`), `vibration_g`
* **Visual Type:** Side-by-side boxplot with Welch’s two-sample $t$-test annotation.
* **CSV Data Context:**
  * Filters the 2,640 records into two subsets based on the `shift` categorical variable.
  * Measures the spread and median of instant raw telemetry (`vibration_g`).
* **Interpretation & Insights:**
  * Tests if operational conditions vary significantly between day and night operations.
  * A high $p$-value ($p > 0.05$) confirms that baseline vibration levels remain consistent across shifts, validating that shift timing does not introduce external bias into failure models.

---

### Chart 2: Pressure Distribution by Depot
* **Data Source:** `pdm_synthetic_sensor_data.csv`
* **Columns Evaluated:** `depot` (`North`, `South`, `East`, `West`), `pressure_psi`
* **Visual Type:** Grouped boxplot with One-Way ANOVA $F$-test annotation.
* **CSV Data Context:**
  * Groups rows by facility location (`depot`) and evaluates the `pressure_psi` distribution across all 2,640 entries.
* **Interpretation & Insights:**
  * Checks whether different facility environments or operating loads cause systemic pressure offsets.
  * If the ANOVA test yields $p < 0.05$, pressure dynamics differ significantly by location, indicating that predictive maintenance thresholds should be calibrated per depot rather than using a single global boundary.

---

### Chart 3: PUMP-001 Vibration Degradation Signal
* **Data Source:** `pdm_synthetic_sensor_data.csv` merged with rolling calculation steps (replicated in `pdm_synthetic_features.csv`).
* **Columns Evaluated:** `timestamp`, `asset_id` (filtered to `'PUMP-001'`), `vibration_g`, `vibration_rms_6`
* **Visual Type:** Time-series overlay line chart.
* **CSV Data Context:**
  * Tracks a single asset (`PUMP-001`) chronologically across 6-hour interval readings.
  * Compares raw point-in-time readings (`vibration_g`) against a 6-reading (36-hour) rolling Root Mean Square (`vibration_rms_6`).
* **Interpretation & Insights:**
  * Raw sensor values show prominent transient spikes and high-frequency noise.
  * The 6-window RMS transformation smooths out noise spikes, revealing a clear upward trend as mechanical degradation progresses toward failure.

---

### Chart 4: Feature Importance — 7-Day Failure Risk
* **Data Source:** Derived from `pdm_synthetic_features.csv`
* **Columns Evaluated:** `asset_age_months`, `vibration_g`, `temperature_c`, `pressure_psi`, `acoustic_db`, `motor_current_a`, `error_events`, `vibration_roll_mean_6`, `vibration_rms_6`, `vibration_peak_to_peak_6`, target: `failure_within_7_days`
* **Visual Type:** Horizontal bar chart.
* **CSV Data Context:**
  * Evaluates feature contributions within a `BaggingClassifier` predicting binary 7-day failure risk (`failure_within_7_days`: `0` or `1`).
* **Interpretation & Insights:**
  * Highlights the diagnostic power of engineered features vs. raw telemetry.
  * Calculated metrics like `vibration_rms_6` and `vibration_roll_mean_6` rank significantly higher in predictive importance than raw sensor outputs (`vibration_g`, `temperature_c`), proving that temporal aggregation enhances model performance.

---

## 3. Notebook 2: `pdm_features_notebook.ipynb` (Engineered Feature Analysis)

### Chart 1: Raw Sensor vs. Engineered Feature Correlation
* **Data Source:** `pdm_synthetic_features.csv`
* **Columns Evaluated:** Full feature matrix (`vibration_g`, `temperature_c`, `pressure_psi`, `acoustic_db`, `motor_current_a`, `vibration_roll_mean_6`, `vibration_rms_6`, `vibration_peak_to_peak_6`, `temp_roll_mean_6`).
* **Visual Type:** Annotated Correlation Heatmap ($r$-values from $-1.00$ to $+1.00$).
* **CSV Data Context:**
  * Computes pairwise Pearson correlation coefficients across numeric columns in the 2,640-row dataset.
* **Interpretation & Insights:**
  * Identifies strong collinearity between raw signals and their respective rolling transformations (e.g., $r > 0.90$ between `vibration_g` and `vibration_rms_6`).
  * Maps cross-sensor interactions (e.g., correlation between vibration trends and motor current/temperature increases), guiding feature selection and dimensionality reduction.

---

### Chart 2: Vibration RMS vs. Peak-to-Peak by Health Status
* **Data Source:** `pdm_synthetic_features.csv`
* **Columns Evaluated:** `vibration_rms_6`, `vibration_peak_to_peak_6`, `health_status` (`Healthy`, `Warning`, `Critical`)
* **Visual Type:** Color-coded 2D Scatter Plot.
* **CSV Data Context:**
  * Maps every sensor observation onto a 2D feature space using two engineered columns (`vibration_rms_6` vs. `vibration_peak_to_peak_6`), segmented by the target state column (`health_status`).
* **Interpretation & Insights:**
  * Demonstrates spatial separation between operational states:
    * **Healthy (Green):** Clustered near lower values ($\text{RMS} < 2.0\,g$, $\text{Peak-to-Peak} < 1.5\,g$).
    * **Warning (Yellow):** Mid-range transitions.
    * **Critical (Red):** Spread across elevated values ($\text{RMS} > 3.5\,g$).
  * Confirms that these two engineered metrics provide clear boundaries for multi-class health classification.

---

### Chart 3: PUMP-001 Temperature Signal Smoothing
* **Data Source:** `pdm_synthetic_features.csv`
* **Columns Evaluated:** `timestamp`, `asset_id` (`PUMP-001`), `temperature_c`, `temp_roll_mean_6`
* **Visual Type:** Time-series overlay line chart.
* **CSV Data Context:**
  * Extracts thermal readings for asset `PUMP-001` ordered by `timestamp`.
  * Overlays raw temperature data (`temperature_c`) with the 6-period window mean (`temp_roll_mean_6`).
* **Interpretation & Insights:**
  * Raw temperature readings fluctuate due to ambient environment changes and measurement noise.
  * The 6-window rolling average isolates sustained thermal buildup resulting from mechanical friction, bearing wear, or cooling failures.

---

### Chart 4: Rolling-Mean Vibration by Fault Type
* **Data Source:** `pdm_synthetic_features.csv`
* **Columns Evaluated:** `fault_type` (`Normal`, `Bearing Wear`, `Impeller Damage`, `Misalignment`, etc.), `vibration_roll_mean_6`
* **Visual Type:** Grouped boxplot.
* **CSV Data Context:**
  * Groups the 2,640 rows by root cause categories in `fault_type` and measures the variation in `vibration_roll_mean_6`.
* **Interpretation & Insights:**
  * Demonstrates that specific mechanical failures exhibit distinct vibration intensity ranges.
  * Severe issues (e.g., bearing degradation or misalignment) display higher median rolling vibration than baseline `Normal` operation, proving `vibration_roll_mean_6` is an effective feature for root-cause fault classification.
