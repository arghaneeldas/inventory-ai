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
