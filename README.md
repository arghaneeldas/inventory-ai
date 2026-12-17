# Shop supply

See which products shipped most, review delayed orders and work out how many units to buy.

## Run locally

From the project folder on Ubuntu:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

Upload [DataCoSupplyChainDataset.csv](https://data.mendeley.com/datasets/8gx2fvg2k6/5) or keep it in `data/raw/dataco/`.

## Try it

Select a product. Enter 10 in stock and 30 as your target. The shop needs 20 more units.
The calculator uses your counts, saves no inventory records and places no orders.

Historical totals exclude cancelled shipments. Each order counts once, even if it contains several products.
Product quantities include every line item. A shipment is late when actual shipping days exceed scheduled days.
