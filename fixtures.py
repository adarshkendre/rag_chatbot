from datetime import date


FIXED_TODAY = date(2026, 12, 5)

ORDERS = {
    "1042": {
        "status": "delivered",
        "delivery_date": date(2026, 11, 27),
        "eta": None,
    },
    "1043": {
        "status": "in transit",
        "delivery_date": None,
        "eta": None,
    },
    "1044": {
        "status": "delivered",
        "delivery_date": date(2026, 12, 2),
        "eta": None,
    },
}

POLICIES = (
    {
        "id": "RET-01",
        "text": "Standard returns are allowed within 7 days of delivery.",
    },
    {
        "id": "SHIP-01",
        "text": "Only state an ETA if it exists in the order record.",
    },
)
