"""Order and shipping performance from the DataCo export."""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data/raw/dataco/DataCoSupplyChainDataset.csv"
COLUMNS = {
    "Order Id": "Order",
    "Order Region": "Region",
    "Shipping Mode": "Mode",
    "Delivery Status": "Status",
    "Days for shipping (real)": "Actual",
    "Days for shipment (scheduled)": "Planned",
    "Order Item Quantity": "Units",
    "Order Item Total": "Sales",
}


@st.cache_data
def load_orders(source, modified):
    items = pd.read_csv(source, encoding="latin1", usecols=list(COLUMNS)).rename(columns=COLUMNS)
    # Shipping details repeat for each product in the same order.
    orders = items.groupby("Order", as_index=False).agg(
        Region=("Region", "first"), Mode=("Mode", "first"), Status=("Status", "first"),
        Actual=("Actual", "first"), Planned=("Planned", "first"),
        Units=("Units", "sum"), Sales=("Sales", "sum"),
    )
    orders["Days late"] = (orders.Actual - orders.Planned).clip(lower=0)
    return orders


st.set_page_config(page_title="Supply chain", layout="wide")
st.title("Orders & deliveries")
st.caption("DataCo · Shipping performance by region and shipping mode")
upload = st.sidebar.file_uploader("Use another DataCo export", type="csv")
if upload is None and not DATA.exists():
    st.info("Upload DataCoSupplyChainDataset.csv in the sidebar to begin.")
    st.stop()

try:
    orders = load_orders(upload, None) if upload else load_orders(DATA, DATA.stat().st_mtime)
except (ValueError, TypeError, OSError):
    st.error("Could not read the file. Use the original DataCo CSV with its column headings.")
    st.stop()

for field in ["Region", "Mode"]:
    choice = st.sidebar.selectbox(field, ["All"] + sorted(orders[field].dropna().unique()))
    if choice != "All":
        orders = orders[orders[field] == choice]

cancelled = orders.Status == "Shipping canceled"
st.caption(f"Excluded {cancelled.sum():,} cancelled orders from this selection.")
orders = orders[~cancelled]
if orders.empty:
    st.info("No orders match these filters. Choose another region or mode.")
    st.stop()

late = orders[orders["Days late"] > 0].sort_values("Days late", ascending=False)
a, b, c, d = st.columns(4)
a.metric("Orders", f"{len(orders):,}")
b.metric("Units", f"{orders.Units.sum():,}")
c.metric("Net sales", f"${orders.Sales.sum():,.2f}")
d.metric("Late orders", f"{len(late):,} ({len(late)/len(orders):.1%})")

st.subheader("Which shipping modes miss their target?")
st.caption("An order is late when actual shipping days exceed scheduled days.")
summary = orders.assign(Late=orders["Days late"] > 0).groupby("Mode").agg(
    Orders=("Order", "size"), Late=("Late", "sum"),
    Planned=("Planned", "mean"), Actual=("Actual", "mean"),
)
summary["Late %"] = 100 * summary.Late / summary.Orders
summary = summary.sort_values("Late", ascending=False)
st.bar_chart(summary["Late %"], color="#2563eb", height=230)
st.caption("Planned and actual times are averages in days.")
st.dataframe(summary.round(2))

st.subheader("Late orders for review")
if late.empty:
    st.success("All selected orders met their shipping target.")
else:
    st.write(f"{summary.index[0]} accounts for {summary.Late.iloc[0]:,} of the "
             f"{len(late):,} late orders. The longest delays appear first.")
    report = late[["Order", "Region", "Mode", "Planned", "Actual", "Days late", "Units"]]
    st.dataframe(report, hide_index=True, height=320)
    st.download_button("Download late orders", report.to_csv(index=False),
                       "late_orders.csv", "text/csv")
