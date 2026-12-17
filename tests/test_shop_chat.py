import pandas as pd
from src.shop_chat import answer


def test_shop_totals():
    rows = pd.DataFrame({
        "Order Id": [1, 1, 2], "Order Item Quantity": [2, 3, 9],
        "Delivery Status": ["Late", "Late", "Shipping canceled"],
        "Days for shipping (real)": [2, 2, 4], "Days for shipment (scheduled)": [1, 1, 1],
    })
    assert "Units shipped: 5" in answer("total orders", lambda: rows, None)
    assert "1 of 1" in answer("late deliveries", lambda: rows, None)


def test_restock_followup():
    assert "Order 20 units" in answer("10 30", None, None, "restock")
    assert "Order 0 units" in answer("I have 50 and need 30", None, None)
