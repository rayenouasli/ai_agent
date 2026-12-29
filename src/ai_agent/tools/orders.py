from ai_agent.harness.tool import Tool


def get_order(order_id: str) -> str:
    """Dummy data until there is a real API."""
    orders = {"A42": "blocked: payment pending"}
    return orders.get(order_id, "order not found")


GET_ORDER = Tool(
    name="get_order",
    description="Get the current status of an order. Use it when asked about an order.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order ID, e.g. A42"},
        },
        "required": ["order_id"],
        "additionalProperties": False,
    },
    run=get_order,
)
