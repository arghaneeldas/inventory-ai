# PROJECT SPEC — AI-Driven Supply Chain & Inventory Management System

> This file is the single source of truth for GitHub Copilot.
> Put it in the project root. Copilot: read this whole file before writing any code,
> and build ONLY the step you are asked for. Do not skip ahead.

---

## 0. Context

College integrated project (CSE), assessed under two courses:
- **AI Concepts & Practice (BAINB501)** — needs AI algorithms, knowledge representation & reasoning, integration, testing.
- **Intelligent Data Analytics (IDA)** — needs data preparation, EDA, clustering, evaluation.

Final review (Review 3) on **Dec 18, 2026**: testing, evaluation, final dashboard demo.

**Pipeline:** data → cleaning → features → demand forecast → stock-out risk (ML + knowledge base + fuzzy logic) → reorder optimization (classical formulas vs genetic algorithm) → Streamlit dashboard.

**Research question:** Does a genetic-algorithm-optimized reorder policy beat classical ROP + EOQ on total cost and fill rate in simulation?

---

## 1. Rules for Copilot (follow always)

1. Python 3.11. Plain, readable code with docstrings and type hints. Students must be able to explain every line in a viva.
2. All paths, sample choice, cost assumptions and random seeds live in `config.yaml`. No hard-coded magic numbers in modules.
3. `random_state = 42` / `np.random.seed(42)` everywhere.
4. **Never shuffle time series. Never use future data in features (leakage).** All lag/rolling features must be shifted so day t only uses data up to t-1.
5. Use `float32` / `int16` / `category` dtypes and save intermediate data as `.parquet`.
6. Each `src/` module must be runnable on its own (`python -m src.<module>`) and must save its outputs to `outputs/`.
7. **Never invent or hard-code results.** All numbers in tables, plots and the report must come from running the code.
8. Log progress with `logging`, not `print`.
9. Keep functions small; put reusable metric functions in `src/metrics.py`.

---

## 2. Datasets

### 2.1 M5 Forecasting – Accuracy (Walmart sales)
- Link: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
- Must click **"Join Competition" / accept rules** on Kaggle before downloading.
- CLI: `kaggle competitions download -c m5-forecasting-accuracy`
- Files used:
  - `sales_train_validation.csv` — columns `id, item_id, dept_id, cat_id, store_id, state_id, d_1 … d_1913` (wide format, daily unit sales)
  - `calendar.csv` — `date, wm_yr_wk, weekday, wday, month, year, d, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI`
  - `sell_prices.csv` — `store_id, item_id, wm_yr_wk, sell_price` (weekly price)
- Not used: `sample_submission.csv`, `sales_train_evaluation.csv` (optional).

### 2.2 DataCo Smart Supply Chain for Big Data Analysis
- Kaggle: https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
- Mirror (Mendeley, CC BY 4.0): https://data.mendeley.com/datasets/8gx2fvg2k6/5
- CLI: `kaggle datasets download -d shashwatwork/dataco-smart-supply-chain-for-big-data-analysis`
- File used: `DataCoSupplyChainDataset.csv` — **read with `encoding="latin-1"`**.
- Columns used (verify exact names after download and fix in `config.yaml` if different):
  `Days for shipping (real)`, `Days for shipment (scheduled)`, `Late_delivery_risk`, `Shipping Mode`, `order date (DateOrders)`, `Order Region`, `Category Name`, `Order Id`, `Product Name`, `Order Item Quantity`.
- Also read `DescriptionDataCoSupplyChain.csv` for column meanings.

### 2.3 Placement
```
data/raw/m5/            calendar.csv, sales_train_validation.csv, sell_prices.csv
data/raw/dataco/        DataCoSupplyChainDataset.csv, DescriptionDataCoSupplyChain.csv
```
`data/` is in `.gitignore`.

### 2.4 Sample (laptop-friendly)
Full M5 long format ≈ 58M rows → too big. Default sample:
- `store_id = CA_1`, `dept_id = FOODS_3` (~800 items × 1,913 days ≈ 1.5M rows).
- Configurable in `config.yaml` (`sample.stores`, `sample.depts`).

---

## 3. Folder structure

```
inventory-ai/
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── data/raw/ …            (not committed)
├── data/processed/        (parquet outputs)
├── outputs/
│   ├── figures/
│   ├── models/
│   └── tables/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py          load config.yaml
│   ├── metrics.py         wape, rmse, fill_rate, holding_cost, etc.
│   ├── data_prep.py
│   ├── eda.py             (functions used by the notebook)
│   ├── features.py
│   ├── baselines.py
│   ├── forecaster.py
│   ├── lead_time.py       DataCo lead-time + supplier risk
│   ├── classical_policy.py
│   ├── simulator.py
│   ├── risk_model.py      stock-out classifier
│   ├── segmentation.py    ABC-XYZ + K-means + PCA
│   ├── knowledge_base.py
│   ├── fuzzy_risk.py
│   ├── ga_optimizer.py
│   └── evaluate.py        runs the final comparison, writes tables + figures
├── app/
│   └── dashboard.py       Streamlit
└── tests/
    ├── test_metrics.py
    ├── test_features_no_leakage.py
    ├── test_classical_policy.py
    ├── test_knowledge_base.py
    ├── test_fuzzy_risk.py
    └── test_simulator.py
```

---

## 4. requirements.txt

```
pandas>=2.0
numpy>=1.26
pyarrow
pyyaml
scikit-learn>=1.3
lightgbm>=4.0
statsmodels
scikit-fuzzy
pygad>=3.0
shap
streamlit
plotly
matplotlib
seaborn
joblib
pytest
jupyter
```

---

## 5. config.yaml (starting values — assumptions, state them in the report)

```yaml
paths:
  raw_m5: data/raw/m5
  raw_dataco: data/raw/dataco
  processed: data/processed
  outputs: outputs
seed: 42
sample:
  stores: [CA_1]
  depts: [FOODS_3]
  state_snap_col: snap_CA
split:                     # M5 day indices
  train_end: 1829          # train: d_1 .. d_1829
  valid_end: 1857          # valid: d_1830 .. d_1857  (28 days, early stopping)
  test_end: 1885           # test:  d_1858 .. d_1885  (28 days, forecast metrics)
  # simulation windows (policy tuning vs policy evaluation must NOT overlap)
  ga_tune: [1520, 1703]
  policy_eval: [1704, 1913]
forecast:
  horizon: 28
  quantiles: [0.1, 0.5, 0.9]
inventory:
  holding_rate_annual: 0.25      # holding cost = 25% of price per year
  order_cost: 50.0               # fixed cost per order (S)
  stockout_penalty_margin: 0.30  # lost profit per unit = 30% of price
  target_service_level: 0.95
  review_period_days: 1
risk:
  stockout_window_days: 7        # label = 1 if simulated stock hits 0 in next 7 days
  alert_threshold: 70            # fuzzy risk 0-100
ga:
  generations: 60
  population: 30
  parents_mating: 10
  mutation_percent_genes: 20
  z_range: [0.0, 3.0]
  q_multiplier_range: [0.5, 3.0]
  fill_rate_penalty: 10000
segmentation:
  abc_cuts: [0.80, 0.95]
  xyz_cuts: [0.5, 1.0]
  k_range: [3, 6]
```

---

## 6. Module specifications

### 6.1 `data_prep.py`
- Load the 3 M5 files, filter to the sample, melt wide → long (`id, item_id, dept_id, cat_id, store_id, state_id, d, sales`).
- Merge `calendar.csv` on `d`, then `sell_prices.csv` on `(store_id, item_id, wm_yr_wk)`.
- **Fake zeros:** rows with no `sell_price` = product not launched yet → drop them (do not treat as zero demand).
- Add `d_num` (int from `d_`), `date` as datetime.
- Downcast dtypes. Save `data/processed/m5_sample.parquet`.
- Log rows before/after, memory used, number of items, % zero-sales days.

### 6.2 `eda.py` + `notebooks/01_eda.ipynb`
Save every figure to `outputs/figures/`. Include:
- Total daily sales over time; weekly and monthly seasonality (mean by `wday`, `month`).
- Effect of events (`event_type_1`) and SNAP days on sales (bar + % uplift).
- Price vs demand (scatter / binned) for a few items.
- Distribution of % zero-sales days per item (intermittency).
- Seasonal decomposition (`statsmodels.tsa.seasonal.seasonal_decompose`, period=7) of total sales.
- ACF / PACF plots (to justify lags 7, 14, 28).
- Anomaly detection: z-score > 4 or IsolationForest on daily totals; list flagged dates.
- DataCo: distribution of real shipping days, late-delivery rate by `Shipping Mode`.
- End with a markdown cell "Key findings → design decisions".

### 6.3 `features.py`
For each item (grouped by `id`, sorted by date), all shifted by at least 1 day (for 28-day direct forecasting use shift ≥ 28 for lags, OR use recursive — **default: shift 28 so the whole horizon is leakage-free**):
- Lags: 28, 35, 42, 56 (and document why).
- Rolling mean / std over 7, 28, 56 days (computed on the shifted series).
- Price: `sell_price`, price change vs last week, price / category mean price, price / item max price.
- Calendar: `wday`, `month`, `year`, day of month, week of year, `is_weekend`, event flags, SNAP flag, SNAP × FOODS.
- Days to next event / days since last event.
- Zero-sales streak length (shifted).
- Target encoding: item mean sales and store mean sales **computed on train period only**.
- Save `data/processed/features.parquet`.

### 6.4 `baselines.py`
- Naive: forecast = sales on last train day (repeated for horizon).
- Seasonal naive: forecast for day t = sales at t-7 (last observed week repeated).
- Moving average 28 days.
- Score each on the test window with WAPE and RMSE → `outputs/tables/baselines.csv`.

### 6.5 `forecaster.py`
- LightGBM regressor (`objective="tweedie"`, good for zero-heavy sales) trained on train, early stopping on valid.
- Also LightGBM quantile models for `forecast.quantiles` (prediction intervals).
- Predict test window. Metrics WAPE, RMSE vs baselines → `outputs/tables/forecast_metrics.csv`.
- Feature importance plot + SHAP summary plot (on a sample of rows) → `outputs/figures/`.
- Save models with joblib to `outputs/models/`; save predictions to `data/processed/forecasts.parquet` (columns: `id, d_num, date, y_true, y_pred, q10, q50, q90`).
- Optional stretch: Croston/TSB for items with >70% zero days; compare WAPE.

### 6.6 `lead_time.py`
- From DataCo: empirical distribution of `Days for shipping (real)` (overall and by `Shipping Mode`), mean, std.
- Supplier delay risk per shipping mode = mean `Late_delivery_risk`.
- Function `sample_lead_time(rng, mode=None) -> int` (min 1 day).
- **Assumption (state in report):** M5 and DataCo are different companies; DataCo's lead-time distribution is borrowed. Each M5 item gets a shipping mode assigned deterministically (hash of item_id) from DataCo's mode frequencies.
- Save `outputs/tables/lead_time_stats.csv`.

### 6.7 `classical_policy.py`
Per item, from training-period demand:
- `d_bar` = mean daily demand, `sigma_d` = std of daily demand (or of forecast error if available).
- Safety stock `SS = z * sigma_d * sqrt(L)`, z from target service level (`scipy.stats.norm.ppf`, 0.95 → 1.645).
- Reorder point `ROP = d_bar * L + SS`.
- EOQ `= sqrt(2 * D * S / H)`, D = annual demand (d_bar*365), S = order_cost, H = holding_rate_annual * mean price. Minimum 1 unit; round up.
- Return a DataFrame `id, d_bar, sigma_d, L, SS, ROP, EOQ`.
- Unit test with the worked example: d_bar=20, L=5, SS=30 → ROP=130.

### 6.8 `simulator.py`
Discrete daily inventory simulation, continuous review (s, Q):
- State per item: on-hand, pipeline orders (arrival day, qty).
- Each day: receive arriving orders → demand = actual M5 sales that day → serve `min(on_hand, demand)`, record lost sales → if inventory position (on-hand + pipeline) ≤ s, place order Q, lead time sampled from `lead_time.py`.
- Initial on-hand = s + Q.
- Outputs per item and total: fill rate (served/demand), number of stock-out days, average on-hand, holding cost, ordering cost, stock-out penalty cost, total cost.
- Function `simulate(policy_df, demand_df, window, rng) -> (daily_log, summary)`.
- Also produce `days_of_cover = on_hand / forecast_mean` per day (used by risk models).
- Optional "what-if" parameters: lead-time multiplier, demand spike %, extra supplier delay days (used by dashboard).

### 6.9 `risk_model.py` (stock-out classifier — supervised ML)
- Run the simulator with the classical policy over the train window to create history.
- Label: `stockout_next_k = 1` if simulated on-hand hits 0 within next `risk.stockout_window_days`.
- Features: on-hand, days of cover, forecast for next 7 days, rolling demand std, lead time, supplier risk, price, event/SNAP in next 7 days.
- Model: LightGBM classifier with `is_unbalance=True` (or class weights). Time-based split.
- Metrics on test: precision, recall, F1, PR-AUC (`average_precision_score`), confusion matrix → `outputs/tables/risk_metrics.csv` + PR curve figure.
- Compare with a simple rule baseline: "alert if on-hand < forecast demand over lead time".

### 6.10 `segmentation.py` (IDA)
- **ABC:** items sorted by revenue (sales × price); cumulative share ≤ 0.80 → A, ≤ 0.95 → B, else C.
- **XYZ:** coefficient of variation of weekly demand; < 0.5 X, < 1.0 Y, else Z.
- **K-means:** features per item = mean demand, CV, % zero days, average inter-demand interval (ADI), trend slope, price. StandardScaler. Choose k in `k_range` by silhouette score; save elbow + silhouette plots.
- **PCA** to 2D for the dashboard scatter.
- Cross-tab ABC-XYZ vs K-means clusters.
- Save `data/processed/segments.parquet` (`id, abc, xyz, cluster, pc1, pc2`).

### 6.11 `knowledge_base.py` (Knowledge Representation & Reasoning — graded on its own)
Write a small forward-chaining inference engine in pure Python (no external rule library):
- `Fact` = dict of attributes per item (stock, ROP, pending_order, abc, xyz, risk_level, supplier_risk, …).
- `Rule` = name, list of conditions (callables or simple tuples), conclusion (sets a new fact), human-readable text.
- `infer(facts) -> (new_facts, trace)` — repeat firing rules until no new facts (forward chaining). `trace` = list of fired rules in order, for the dashboard "Why?" panel.
- Rules to include (write each also as first-order logic in a docstring):
  1. `Stock(p) < ROP(p) ∧ ¬PendingOrder(p) → Reorder(p)`
  2. `Class(p, A) → ServiceLevel(p, 0.98)`; `Class(p, B) → 0.95`; `Class(p, C) → 0.90`
  3. `Class(p, Z) → UseIntermittentMethod(p)`
  4. `SupplierRisk(p) > 0.5 → IncreaseSafetyStock(p, 20%)`
  5. `RiskLevel(p, CRITICAL) ∧ Class(p, A) → ExpediteOrder(p)`
  6. `RiskLevel(p, CRITICAL) ∨ RiskLevel(p, HIGH) → Alert(p)`
  7. `Stock(p) > 3 × EOQ(p) ∧ Class(p, C) → FlagOverstock(p)`
- Unit tests for each rule and for chaining (rule 5 must fire only after the fuzzy engine sets risk level).

### 6.12 `fuzzy_risk.py` (Fuzzy logic — Mamdani, scikit-fuzzy)
- Inputs (antecedents):
  - `days_of_cover` 0–30 → LOW / MEDIUM / HIGH
  - `demand_trend` = forecast next 7 days / last 28-day avg, 0–3 → FALLING / STABLE / RISING
  - `supplier_delay` = supplier risk 0–1 → UNLIKELY / POSSIBLE / LIKELY
- Output (consequent): `risk` 0–100 → LOW / MEDIUM / HIGH / CRITICAL
- Triangular/trapezoidal membership functions; centroid defuzzification.
- At least 9 rules, e.g. `IF days_of_cover LOW AND demand_trend RISING AND supplier_delay LIKELY THEN risk CRITICAL`; `IF days_of_cover HIGH AND demand_trend FALLING THEN risk LOW`.
- Function `score(days_of_cover, demand_trend, supplier_delay) -> (risk_value, risk_label)`; vectorised wrapper for a DataFrame.
- Save membership function plots to `outputs/figures/`.
- Tests: extreme inputs give expected labels; output always in 0–100.

### 6.13 `ga_optimizer.py` (Search / optimization — genetic algorithm, pygad)
- Optimise policy **per K-means cluster** (keeps genes small): genes per cluster = `[z, q_mult]`, where s = d_bar·L + z·σ·√L and Q = q_mult × EOQ.
- `gene_space` from `ga.z_range` and `ga.q_multiplier_range`.
- Fitness (pygad ≥3 signature `fitness_func(ga_instance, solution, solution_idx)`): run simulator on **`split.ga_tune` window** → `-(total_cost + fill_rate_penalty × max(0, target_service_level − fill_rate))`.
- Log best fitness per generation; save convergence plot.
- Save best genes → `outputs/tables/ga_best_policy.csv`.
- **Evaluate on `split.policy_eval` window only** (out-of-sample) — never tune and evaluate on the same days.
- Stretch (only if time): `q_learning.py` with state = (days-of-cover bucket, forecast bucket), actions = order {0, 0.5, 1, 2}×EOQ, reward = −daily cost.

### 6.14 `evaluate.py` (Review 3 results)
Runs everything end-to-end from saved artifacts and writes:
1. `forecast_metrics.csv`: naive, seasonal naive, MA28, LightGBM — WAPE, RMSE (overall and by ABC class).
2. `risk_metrics.csv`: rule baseline vs classifier — precision, recall, F1, PR-AUC.
3. `policy_comparison.csv` on `policy_eval` window: classical ROP+EOQ vs GA policy (vs GA + KB adjustments) — fill rate, stock-out days, avg inventory, holding cost, ordering cost, penalty cost, total cost; also per cluster.
4. Figures: forecast vs actual for 3 sample items with quantile band; cost breakdown bar chart; fill rate vs holding cost scatter.
5. `outputs/tables/limitations.md`: simulated stock, sampled data, borrowed lead times, assumed costs.

### 6.15 `app/dashboard.py` (Streamlit + Plotly)
Reads only saved artifacts (fast). Sidebar: store, item search, cluster filter. Pages (use `st.tabs` or multipage):
1. **Overview** — KPI tiles: forecast WAPE, fill rate, total cost (classical vs GA), # critical alerts.
2. **Forecast** — actual vs forecast with q10–q90 band for selected item; SHAP explanation ("+12 units: SNAP day").
3. **Risk & Alerts** — table of items with fuzzy risk score + label, classifier probability; colour by level; click item → **"Why?" panel showing the knowledge-base inference trace**.
4. **Reorder recommendations** — item, current stock, ROP, recommended qty, reason; **Download CSV** button (purchase order export).
5. **What-if simulator** — sliders: lead-time multiplier, service level, demand spike %, supplier delay days → rerun simulator for selected item/cluster and show stock-outs + cost live.
6. **Policy comparison** — classical vs GA table + charts.
7. **Segments** — PCA scatter coloured by cluster; ABC-XYZ matrix heatmap.
8. **EDA** — key EDA figures.
Run with `streamlit run app/dashboard.py`.

### 6.16 Tests (`pytest`)
- `test_metrics.py`: WAPE/RMSE on hand-computed arrays.
- `test_features_no_leakage.py`: changing sales on day t must not change features on day ≤ t (for the shifted features).
- `test_classical_policy.py`: ROP worked example = 130; EOQ formula.
- `test_simulator.py`: zero demand → no stock-outs; infinite stock → fill rate 1.0.
- `test_knowledge_base.py`, `test_fuzzy_risk.py` as above.

### 6.17 README.md
Setup (venv + `pip install -r requirements.txt`), how to download data, run order, how to launch dashboard, results summary table (filled from `outputs/tables`), assumptions & limitations.

---

## 7. Run order (`Makefile` or `run_all.py`)
```
python -m src.data_prep
python -m src.features
python -m src.baselines
python -m src.forecaster
python -m src.lead_time
python -m src.segmentation
python -m src.classical_policy
python -m src.risk_model
python -m src.ga_optimizer
python -m src.evaluate
pytest -q
streamlit run app/dashboard.py
```

---

## 8. Step prompts (paste ONE at a time into Copilot Chat, Agent mode)

**Step 1 — Scaffold**
> Read PROJECT_SPEC.md fully. Create the folder structure in section 3, requirements.txt (section 4), config.yaml (section 5), .gitignore (ignore data/, outputs/models/, .venv/), src/config.py and src/metrics.py (WAPE, RMSE, fill_rate). Add tests/test_metrics.py. Do not create other modules yet.

**Step 2 — Data prep**
> Following PROJECT_SPEC.md section 6.1, implement src/data_prep.py. Then run it and show me the logged row counts and memory usage.

**Step 3 — EDA**
> Following section 6.2, implement src/eda.py and notebooks/01_eda.ipynb. Run the notebook and summarise the key findings.

**Step 4 — Features + baselines**
> Implement src/features.py (6.3) and src/baselines.py (6.4) plus tests/test_features_no_leakage.py. Run them and show the baseline metrics table.

**Step 5 — Forecaster**
> Implement src/forecaster.py (6.5). Run it and compare LightGBM WAPE/RMSE with the baselines.

**Step 6 — Lead time + classical policy + simulator**
> Implement src/lead_time.py (6.6), src/classical_policy.py (6.7), src/simulator.py (6.8) and their tests. Run the classical policy through the simulator on the policy_eval window and show the summary.

**Step 7 — Stock-out classifier**
> Implement src/risk_model.py (6.9). Show precision, recall, F1, PR-AUC vs the rule baseline.

**Step 8 — Segmentation**
> Implement src/segmentation.py (6.10). Show the chosen k, silhouette score and ABC-XYZ vs cluster cross-tab.

**Step 9 — Knowledge base + fuzzy engine**
> Implement src/knowledge_base.py (6.11) and src/fuzzy_risk.py (6.12) with tests. Show an example inference trace for one high-risk item.

**Step 10 — Genetic algorithm**
> Implement src/ga_optimizer.py (6.13). Tune on ga_tune window, evaluate on policy_eval window, and show the convergence plot path and comparison with classical policy.

**Step 11 — Evaluation**
> Implement src/evaluate.py (6.14) and run it end to end. List every table and figure produced.

**Step 12 — Dashboard**
> Implement app/dashboard.py (6.15). It must only read saved artifacts, except the what-if tab which calls the simulator.

**Step 13 — README + cleanup**
> Write README.md (6.17) using the real numbers from outputs/tables. Run pytest and fix any failing tests.

---

## 9. Viva notes (for the students, Copilot can ignore)
- AI framing (PEAS): Performance = fill rate, holding cost, stock-outs; Environment = store with uncertain demand/lead time; Actuators = reorder decisions; Sensors = sales, stock, calendar, prices, shipments. Environment is partially observable, stochastic, sequential, dynamic.
- AI concepts used: supervised learning (forecast + classifier), knowledge representation & reasoning (forward chaining), fuzzy logic (Mamdani), search/optimization (GA), explainable AI (SHAP).
- IDA concepts used: preprocessing, EDA, time series decomposition, ACF/PACF, anomaly detection, K-means, PCA, ABC-XYZ.
