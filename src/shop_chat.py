"""Local retrieval chatbot. Match a question, then compute the answer from the dashboard data."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer

EXAMPLES = {
    "orders": "total orders|how many orders were shipped|order summary|units sold|cancelled orders|sales overview",
    "late": "how many deliveries were late|delayed orders|late shipments|shipping delays|on time delivery|delay rate",
    "products": "top five products|best selling items|what sold the most|most shipped products|popular products|highest demand",
    "alerts": "stock alerts|which items are at risk|critical items|low stock|what should i reorder|stockouts|running out of stock",
    "plans": "compare plans|lowest cost|cheapest ordering plan|best fill rate|inventory cost",
    "model": "how does linear regression work|how is risk calculated|stock prediction model|explain risk score",
    "restock": "how much should i buy|restock|reorder quantity|target stock|how many to order",
}
SAMPLES = [(key, phrase) for key, phrases in EXAMPLES.items() for phrase in phrases.split("|")]
VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
INDEX = VECTORIZER.fit_transform([phrase for _, phrase in SAMPLES])


def intent(question):
    scores = (VECTORIZER.transform([question]) @ INDEX.T).toarray()[0]
    return SAMPLES[scores.argmax()][0] if scores.max() >= .32 else None


def answer(question, sales, table, previous=None):
    q = question.lower().strip()
    topic = intent(q)
    if q in ("hi", "hello", "hey"):
        return "Hi! Ask about deliveries, top products, stock alerts or how much to reorder."
    if re.search(r"\b(late|delays?|delayed|on time)\b", q):
        topic = "late"
    if re.search(r"\b(target|need|want|restock)\b", q) or (previous == "restock" and topic in (None, "restock")):
        qty = re.findall(r"(?<![\w.-])\d+(?![\w.])", q.replace(",", ""))
        if len(qty) == 2:
            stock, target = map(int, qty)
            if re.search(r"(target|need|want)\D*$", q.split(qty[0], 1)[0]):
                stock, target = target, stock
            return f"Order {max(0, target-stock):,} units. Current stock is {stock:,} and your target is {target:,}. No order was placed."
    if topic == "restock":
        return "Enter current stock and target in that order. For example, ‘I have 10 and need 30’."
    if topic == "model":
        metrics = table("risk_metrics.csv")
        result = metrics[metrics.model == "Linear regression"].iloc[0]
        return ("The linear regression model uses recent demand, stock and supplier data to score "
                "the risk of a stock-out within seven days. The 0–100 score is not a probability. "
                f"On simulated test data it caught {result.recall:.0%} of stock-outs, with {result.precision:.0%} precision.")
    if topic == "plans":
        plans = table("policy_comparison.csv")
        cheap = plans.loc[plans.total_cost_mean.idxmin()]
        best = plans.loc[plans.fill_rate_mean.idxmax()]
        return (f"Simulation · {cheap.policy} had the lowest cost (USD {cheap.total_cost_mean:,.2f}). "
                f"{best.policy} met the largest share of demand ({best.fill_rate_mean:.1%}).")
    item = re.search(r"foods_3_\d+(?:_ca_1_validation)?", q)
    if topic == "alerts" or item:
        risk = table("kb_recommendations.csv").sort_values("risk_score", ascending=False)
        if item:
            risk = risk[risk.id.str.lower().str.removesuffix("_ca_1_validation") == item[0].removesuffix("_ca_1_validation")]
            if risk.empty:
                return "That item is missing from the M5 simulation."
        rows = [f"{r.id} · {r.risk_label} ({r.risk_score:.1f}/100) · {r.actions}"
                for r in risk.head(5).itertuples()]
        return "M5 simulation · Seven-day stock-out risk\n" + "\n".join(rows)
    if topic in ("orders", "late", "products"):
        data = sales()
        if data is None:
            return "Choose a valid DataCo CSV in Shop Supply first."
        items = data[data["Delivery Status"] != "Shipping canceled"]
        orders = items.drop_duplicates("Order Id")
        if orders.empty:
            return "There are no non-cancelled orders in this file."
        if topic == "late":
            late = (orders["Days for shipping (real)"] > orders["Days for shipment (scheduled)"]).sum()
            return (f"DataCo · {late:,} of {len(orders):,} orders were late ({late/len(orders):.1%}). "
                    f"{len(orders)-late:,} arrived early or on time.")
        if topic == "products":
            units = items.groupby("Product Name")["Order Item Quantity"].sum().nlargest(5)
            return "DataCo · Top products by units shipped\n" + "\n".join(
                f"{i}. {name} — {count:,}" for i, (name, count) in enumerate(units.items(), 1))
        total = data["Order Id"].nunique()
        return (f"DataCo · {total:,} orders received, {total-len(orders):,} cancelled and "
                f"{len(orders):,} shipped. Units shipped: {items['Order Item Quantity'].sum():,}.")
    return "I can check orders, delays, top products, stock alerts, plan costs and restocking. Try ‘Show stock alerts’."


def render_chat(sales, table):
    import streamlit as st

    history = st.session_state.setdefault("shop_messages", [])
    st.caption("Local assistant · DataCo order history and simulated M5 inventory are separate.")
    cols = st.columns(4)
    prompt = None
    for col, label in zip(cols, ["Top products", "Late deliveries", "Stock alerts", "Restock"]):
        if col.button(label, width="stretch"):
            prompt = label
    if history and st.button("Clear chat"):
        history.clear()
        st.rerun()
    question = st.chat_input("Ask about orders or type ‘I have 10 and need 30’", max_chars=400) or prompt
    if question:
        previous = intent(history[-1][0]) if history else None
        history.append((question, answer(question, sales, table, previous)))
        del history[:-20]
    for query, reply in history:
        st.chat_message("user").text(query)
        st.chat_message("assistant").text(reply)
