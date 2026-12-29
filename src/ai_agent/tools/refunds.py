from ai_agent.harness.tool import Tool


def get_refund_policy() -> str:
    """Dummy policy until there is a real document to read."""
    return (
        "Paid orders can be refunded within 30 days of delivery. "
        "Orders whose payment is still pending have not been charged: "
        "they can be cancelled, but there is nothing to refund."
    )


GET_REFUND_POLICY = Tool(
    name="get_refund_policy",
    description="Get the full refund policy.",
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    run=get_refund_policy,
)
