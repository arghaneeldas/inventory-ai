from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data/raw/dataco/DataCoSupplyChainDataset.csv"
FIELDS = ["Order Id", "Product Name", "Order Item Quantity", "Delivery Status",
          "Days for shipping (real)", "Days for shipment (scheduled)"]


@st.cache_data
def load_sales(source, modified):
    return pd.read_csv(source, encoding="latin1", usecols=FIELDS)


st.set_page_config(page_title="Shop supply", page_icon="📦")
st.title("Shop supply")
st.caption("Order history from DataCo")
with st.expander("Choose a DataCo CSV", expanded=not DATA.exists()):
    upload = st.file_uploader("DataCoSupplyChainDataset.csv", type="csv")
if not upload and not DATA.exists():
    st.stop()
try:
    data = load_sales(upload, None) if upload else load_sales(DATA, DATA.stat().st_mtime)
except ValueError:
    st.error("Use the original DataCo CSV with its column headings.")
    st.stop()

items = data[data["Delivery Status"] != "Shipping canceled"]
if items.empty:
    st.info("No non-cancelled orders found.")
    st.stop()

# Count each order once, even when it contains several products.
orders = items.drop_duplicates("Order Id")
delay = orders["Days for shipping (real)"] - orders["Days for shipment (scheduled)"]
units = items.groupby("Product Name")["Order Item Quantity"].sum().sort_values(ascending=False)

a, b, c = st.columns(3)
a.metric("Orders", f"{len(orders):,}")
b.metric("Units shipped", f"{units.sum():,}")
c.metric("Late orders", f"{(delay > 0).sum():,}")
st.caption("Cancelled orders are excluded. Late orders took longer than scheduled.")
with st.expander("Review late orders"):
    late = orders[["Order Id"]].assign(**{"Days late": delay})
    st.dataframe(late[delay > 0].sort_values("Days late", ascending=False), hide_index=True)

st.subheader("Most shipped products")
st.dataframe(units.head(5).to_frame("Units shipped").rename_axis("Product"))

st.subheader("How much should I order?")
st.caption("Enter your own stock counts. The dataset has no live stock levels.")
product = st.selectbox("Product", units.index)
st.write(f"{units[product]:,} units shipped in the dataset.")
left, right = st.columns(2)
stock = left.number_input("In stock", min_value=0, value=None, step=1, key="stock-" + product)
target = right.number_input("Stock you want", min_value=0, value=None, step=1, key="target-" + product)
if stock is not None and target is not None:
    if target > stock:
        st.success(f"Order {target - stock:,} more units of {product}.")
    else:
        st.success("You have enough stock.")
