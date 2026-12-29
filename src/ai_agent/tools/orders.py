def get_order(order_id: str) -> str:
    """Dummy data until there is a real API."""
    orders = {"A42": "blocked: payment pending"}
    return orders.get(order_id, "order not found")
