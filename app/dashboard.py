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
    "Category Name": "Category",
}


@st.cache_data
def read_items(source, modified):
    return pd.read_csv(source, encoding="latin1", usecols=list(COLUMNS)).rename(columns=COLUMNS)


st.set_page_config(page_title="Supply chain management")
st.title("Supply chain management")
st.caption("DataCo · Historical orders and deliveries")
if DATA.exists():
    items = read_items(DATA, DATA.stat().st_mtime)
else:
    upload = st.file_uploader("Upload DataCoSupplyChainDataset.csv", type="csv")
    if not upload:
        st.stop()
    try:
        items = read_items(upload, None)
    except ValueError:
        st.error("Choose the original DataCo CSV with all column headings.")
        st.stop()

region = st.selectbox("Region", ["All regions"] + sorted(items.Region.dropna().unique()))
if region != "All regions":
    items = items[items.Region == region]

# One order can contain several products. Count it once for delivery reporting.
orders = items.drop_duplicates("Order")
cancelled = orders.Status == "Shipping canceled"
shipped = orders[~cancelled].copy()
shipped["Days late"] = shipped.Actual - shipped.Planned
late = shipped[shipped["Days late"] > 0]

st.subheader("1. What happened to the orders?")
a, b, c = st.columns(3)
a.metric("Received", f"{len(orders):,}")
b.metric("Cancelled", f"{cancelled.sum():,}")
c.metric("Shipped", f"{len(shipped):,}")
if shipped.empty:
    st.stop()

st.subheader("2. What did we ship most?")
products = items[items.Status != "Shipping canceled"]
units = products.groupby("Category").Units.sum().nlargest(5)
st.caption("Top five product categories by units shipped")
st.dataframe(units.to_frame("Units shipped"))

st.subheader("3. Did deliveries arrive on time?")
a, b = st.columns(2)
a.metric("On time or early", f"{len(shipped) - len(late):,}")
b.metric("Late", f"{len(late):,}")
st.caption("An order is late if shipping took longer than planned.")
if not late.empty:
    counts = late.Mode.value_counts()
    st.info(f"Review {counts.index[0]} first. It had the most late orders ({counts.iloc[0]:,}).")
    with st.expander("See delayed orders"):
        report = late.sort_values("Days late", ascending=False)[
            ["Order", "Region", "Mode", "Planned", "Actual", "Days late"]
        ]
        st.caption("Planned and actual shipping times are in days.")
        st.dataframe(report, hide_index=True)
        st.download_button("Download CSV", report.to_csv(index=False), "delays.csv")
