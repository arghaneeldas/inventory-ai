# Supply chain management

Follow orders from receipt to delivery. Choose a region or view all regions.

1. **Orders** — See how many were received, cancelled and shipped.
2. **Products** — Identify the five categories with the most units shipped.
3. **Delivery** — Compare on-time and late orders. Expand the details to review delays.

## Run the dashboard

From the repository root with Python 3.11 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "streamlit>=1.40" "pandas>=2"
python -m streamlit run app/dashboard.py
```

Use the original [DataCo dataset](https://data.mendeley.com/datasets/8gx2fvg2k6/5).
Upload DataCoSupplyChainDataset.csv in the sidebar or save it under
`data/raw/dataco/` for automatic loading. Keep the raw data out of Git.
This dashboard runs without M5, model training or saved results.

## How to explain the numbers

An order with three products counts as one order. For product demand, we add up
the quantity of each product. We treat non-cancelled shipments as shipped.
If shipping took five days and the plan was three, the order was two days late.

The suggested shipping mode has the most delays by count. High volume can contribute
to that count. These historical records do not show current warehouse stock.

<details>
<summary>Optional advanced project — M5 inventory forecasting and simulation</summary>

# Inventory AI: Forecasting, Risk, and Replenishment

This project combines M5 retail sales forecasting, simulated stock-out risk
analysis, fuzzy and rule-based recommendations, item segmentation, and
genetic-algorithm inventory optimization. It compares a classical reorder
policy with optimized policies on a separate policy-evaluation window and
provides a Streamlit dashboard for exploring saved results.

The default sample is the `CA_1` / `FOODS_3` subset of M5. Inventory positions
are simulated: the source M5 data contains sales and prices, not observed stock
levels.

## Setup

Use Python 3.11 and create a virtual environment from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Kaggle downloads, install and configure the Kaggle CLI separately:

```bash
pip install kaggle
```

Accept the M5 competition rules on Kaggle and configure Kaggle API credentials
for your account before downloading.

## Download the data

- **M5 Forecasting – Accuracy:** [Kaggle competition data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). Join the competition and accept its rules first.
- **DataCo Smart Supply Chain:** [Kaggle dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) or [Mendeley mirror (CC BY 4.0)](https://data.mendeley.com/datasets/8gx2fvg2k6/5).

Download and unpack the M5 files:

```bash
mkdir -p data/raw/m5 data/raw/dataco
kaggle competitions download -c m5-forecasting-accuracy -p data/raw/m5
unzip data/raw/m5/m5-forecasting-accuracy.zip -d data/raw/m5
```

Download DataCo:

```bash
kaggle datasets download \
  -d shashwatwork/dataco-smart-supply-chain-for-big-data-analysis \
  -p data/raw/dataco
unzip data/raw/dataco/dataco-smart-supply-chain-for-big-data-analysis.zip \
  -d data/raw/dataco
```

Place the files in these locations:

```text
data/raw/m5/
  calendar.csv
  sales_train_validation.csv
  sell_prices.csv
data/raw/dataco/
  DataCoSupplyChainDataset.csv
  DescriptionDataCoSupplyChain.csv
```

`data/` is excluded from version control. The DataCo CSV is read as Latin-1 by
the project.

## Run the pipeline

Run all stages in dependency order:

```bash
python run_all.py
```

`run_all.py` skips a stage when all of that stage's declared output files
already exist. Use `--force` to rerun every stage:

```bash
python run_all.py --force
```

The forced run includes the genetic-algorithm search and may take several
minutes. The stages are:

1. Prepare M5 data and run EDA.
2. Engineer features, score baselines, and fit the forecast models.
3. Analyze DataCo lead times and segment items.
4. Calculate classical policies and simulate the policy-evaluation window.
5. Train the stock-out risk model, score fuzzy risk, and generate knowledge-base
   recommendations.
6. Tune and evaluate inventory policies with the genetic algorithm.
7. Build the final report and figures.

The equivalent manual command order is:

```bash
python -m src.data_prep
python -m src.eda
python -m src.features
python -m src.baselines
python -m src.forecaster
python -m src.lead_time
python -m src.segmentation
python -m src.classical_policy
python -m src.simulator
python -m src.risk_model
python -m src.fuzzy_risk
python -m src.knowledge_base
python -m src.ga_optimizer
python -m src.evaluate
```

To run a stage by itself, use its module, for example `python -m src.features`.
The EDA notebook is available at `notebooks/01_eda.ipynb` and can be opened
with `jupyter notebook notebooks/01_eda.ipynb`.

Run tests with:

```bash
pytest -q
```

## Launch the dashboard

After generating the saved artifacts, run:

```bash
streamlit run app/advanced.py
```

The dashboard reads saved tables, figures, and processed Parquet files. Its
What-if tab reruns the simulator for the selected item cluster; it does not
retrain a model.

## Results summary

The following is copied from `outputs/tables/final_results.md`.

# Final results

## Forecasting

| Model | Mean daily WAPE | Mean RMSE | Mean weekly-total WAPE | Mean bias ratio | Q10–Q90 coverage | Origin daily WAPE range |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.645 | 3.022 | 0.371 | 0.947 | 87.74% | 0.621–0.675 |
| MA28 | 0.671 | 3.356 | 0.373 | 0.964 | — | 0.625–0.733 |
| Naive | 0.962 | 4.606 | 0.811 | 1.323 | — | 0.882–1.036 |
| Seasonal naive | 0.774 | 3.801 | 0.398 | 0.952 | — | 0.718–0.850 |

> Interpretation: LightGBM had the lowest mean daily WAPE (0.645) across 4 origins, ranging from 0.621 to 0.675; the best baseline was MA28 (0.671).

## Stock-out risk

| Model | Positive rate | Alert rate | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Rule baseline | 5.46% | 14.91% | 0.244 | 0.666 | 0.357 | 0.181 |
| LightGBM | 5.46% | 4.25% | 0.691 | 0.538 | 0.605 | 0.654 |
| Fuzzy engine | 5.46% | 7.72% | 0.297 | 0.420 | 0.348 | 0.324 |
| Hybrid fuzzy | 5.46% | 4.39% | 0.621 | 0.500 | 0.554 | 0.565 |

> Interpretation: LightGBM had the highest PR-AUC (0.654) with F1 0.605 at an alert rate of 4.25%.

## Inventory policy

| Policy | Fill rate | Stock-out days | Average inventory | Holding cost | Ordering cost | Penalty cost | Total cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classical | 95.74% ± 0.05% | 3,540.20 ± 8.29 | 43.87 ± 0.05 | 12,702.56 ± 10.39 | 33,351.00 ± 72.58 | 17,055.37 ± 389.38 | 63,108.93 ± 334.63 |
| Classical + KB | 95.96% ± 0.05% | 3,438.00 ± 15.65 | 45.77 ± 0.05 | 13,343.47 ± 22.09 | 33,469.00 ± 78.29 | 16,207.83 ± 382.41 | 63,020.30 ± 318.36 |
| GA | 96.21% ± 0.05% | 3,273.20 ± 26.33 | 70.73 ± 0.02 | 20,474.49 ± 14.53 | 22,094.00 ± 75.12 | 15,323.86 ± 328.95 | 57,892.35 ± 259.09 |
| GA + KB | 96.27% ± 0.05% | 3,215.40 ± 23.77 | 71.40 ± 0.03 | 20,678.84 ± 14.40 | 22,118.00 ± 74.46 | 15,179.69 ± 324.45 | 57,976.53 ± 252.83 |

> Interpretation: GA had the lowest overall mean total cost (57,892.354), 8.27% below Classical; Classical was lowest-cost in 3 of 7 reported clusters. Saved GA genes: Regular sellers: z=1.25, q_days=55.62; Declining / erratic: z=0.33, q_days=13.44; Slow movers: z=2.93, q_days=55.03; Premium mid-sellers: z=2.13, q_days=35.70; Top sellers: z=2.85, q_days=15.69; Rare sellers: z=1.38, q_days=45.26.

## Assumptions and limitations

- Inventory stock is simulated rather than observed.
- The data covers one sampled store (`CA_1`) and department (`FOODS_3`).
- Lead-time distributions are borrowed from DataCo shipment records because M5
  and DataCo represent different companies. M5 items receive a deterministic
  shipping-mode assignment based on DataCo mode frequencies.
- Costs are assumptions from `config.yaml`: holding at 25% per year, $5 per
  item line in a consolidated order, and a 30% stock-out margin penalty.
- The order quantity is capped at 28 days of supply.
- GA tuning uses a separate window from policy evaluation; policy evaluation
  covers a single 210-day window.
- Results reflect one sample configuration and should not be treated as
  observed operational performance.

See [outputs/tables/limitations.md](outputs/tables/limitations.md) for the
generated limitations summary.
# inventory-ai


</details>
