from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
SALES_CSV = DATA_DIR / "sales_data.csv"
REVIEWS_CSV = DATA_DIR / "customer_reviews.csv"

START_MONTH = date(2024, 1, 1)
MONTH_COUNT = 18
RANDOM_SEED = 42


@dataclass(frozen=True)
class Product:
    product_id: str
    name: str
    category: str
    base_price: float


PRODUCTS = [
    Product("E1001", "Wireless Noise-Canceling Headphones", "Electronics", 179.99),
    Product("E1002", "Smart Fitness Watch", "Electronics", 129.99),
    Product("E1003", "Bluetooth Speaker", "Electronics", 74.99),
    Product("E1004", "USB-C Docking Station", "Electronics", 99.99),
    Product("A2001", "Organic Cotton Hoodie", "Apparel", 54.99),
    Product("A2002", "Performance Running Shoes", "Apparel", 89.99),
    Product("A2003", "Classic Denim Jacket", "Apparel", 79.99),
    Product("A2004", "Athletic Jogger Pants", "Apparel", 44.99),
    Product("H3001", "Ceramic Dinnerware Set", "Home", 64.99),
    Product("H3002", "Memory Foam Pillow", "Home", 39.99),
    Product("H3003", "Air Purifying Desk Plant", "Home", 24.99),
    Product("H3004", "Smart LED Floor Lamp", "Home", 119.99),
]

CATEGORY_PRODUCTS = {
    category: [product for product in PRODUCTS if product.category == category]
    for category in sorted({product.category for product in PRODUCTS})
}

CATEGORY_ORDER_BASE = {
    "Electronics": 220,
    "Apparel": 260,
    "Home": 190,
}

SEASONAL_MULTIPLIERS = {
    "Electronics": [0.86, 0.82, 0.9, 0.94, 0.98, 1.0, 1.04, 1.05, 1.08, 1.12, 1.35, 1.55, 0.92, 0.88, 0.95, 0.98, 1.0, 1.02],
    "Apparel": [0.8, 0.92, 1.05, 1.12, 1.08, 0.95, 0.9, 1.18, 1.25, 1.02, 1.15, 1.32, 0.84, 0.98, 1.1, 1.14, 1.02, 0.92],
    "Home": [1.08, 1.02, 1.0, 1.12, 1.22, 1.16, 0.96, 0.9, 0.88, 1.0, 1.14, 1.28, 1.1, 1.04, 1.02, 1.16, 1.24, 1.18],
}

REGIONS = ["Northeast", "Midwest", "South", "West"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "Digital Wallet", "Buy Now Pay Later"]
CUSTOMER_IDS = [f"C{number:05d}" for number in range(1, 1501)]

POSITIVE_REVIEW_SNIPPETS = [
    "Fast delivery and the quality matched the listing.",
    "Exceeded expectations and works great for everyday use.",
    "Good value for the price. I would buy this again.",
    "Packaging was neat and setup was easy.",
]

NEUTRAL_REVIEW_SNIPPETS = [
    "Decent purchase, though there is room for improvement.",
    "Product is fine, but shipping took a little longer than expected.",
    "Matches the description, but it did not feel especially premium.",
]

NEGATIVE_REVIEW_SNIPPETS = [
    "Arrived later than promised and felt less durable than expected.",
    "The product worked, but the finish was not as good as pictured.",
    "Customer support resolved the issue, but the first experience was frustrating.",
]


def month_start(month_offset: int) -> date:
    month = START_MONTH.month + month_offset
    year = START_MONTH.year + (month - 1) // 12
    month = ((month - 1) % 12) + 1
    return date(year, month, 1)


def next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def random_day_in_month(day: date) -> date:
    days_in_month = (next_month(day) - day).days
    return day + timedelta(days=random.randrange(days_in_month))


def category_order_count(category: str, month_index: int) -> int:
    base = CATEGORY_ORDER_BASE[category]
    multiplier = SEASONAL_MULTIPLIERS[category][month_index]
    noise = random.uniform(0.92, 1.08)
    return round(base * multiplier * noise)


def price_for(product: Product) -> float:
    price_noise = random.uniform(0.92, 1.08)
    return round(product.base_price * price_noise, 2)


def quantity_for(category: str) -> int:
    if category == "Electronics":
        return random.choices([1, 2, 3], weights=[82, 15, 3], k=1)[0]
    if category == "Apparel":
        return random.choices([1, 2, 3, 4], weights=[55, 28, 12, 5], k=1)[0]
    return random.choices([1, 2, 3], weights=[62, 28, 10], k=1)[0]


def discount_for(order_day: date) -> float:
    if order_day.month in {11, 12}:
        return random.choice([0.0, 0.05, 0.1, 0.15, 0.2])
    return random.choice([0.0, 0.0, 0.05, 0.1, 0.15])


def review_rating_for(category: str) -> int:
    category_weights = {
        "Electronics": [4, 8, 16, 36, 36],
        "Apparel": [5, 9, 18, 34, 34],
        "Home": [3, 7, 17, 38, 35],
    }
    return random.choices([1, 2, 3, 4, 5], weights=category_weights[category], k=1)[0]


def review_text_for(rating: int) -> str:
    if rating >= 4:
        return random.choice(POSITIVE_REVIEW_SNIPPETS)
    if rating == 3:
        return random.choice(NEUTRAL_REVIEW_SNIPPETS)
    return random.choice(NEGATIVE_REVIEW_SNIPPETS)


def build_sales_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    order_number = 1

    for month_index in range(MONTH_COUNT):
        month = month_start(month_index)
        for category in CATEGORY_PRODUCTS:
            order_count = category_order_count(category, month_index)
            for _ in range(order_count):
                product = random.choice(CATEGORY_PRODUCTS[category])
                order_day = random_day_in_month(month)
                quantity = quantity_for(category)
                unit_price = price_for(product)
                discount_pct = discount_for(order_day)
                gross_sales = quantity * unit_price
                revenue = round(gross_sales * (1 - discount_pct), 2)

                rows.append(
                    {
                        "order_id": f"O{order_number:07d}",
                        "order_date": order_day.isoformat(),
                        "customer_id": random.choice(CUSTOMER_IDS),
                        "product_id": product.product_id,
                        "product_name": product.name,
                        "category": category,
                        "quantity": quantity,
                        "unit_price": unit_price,
                        "discount_pct": discount_pct,
                        "revenue": revenue,
                        "region": random.choice(REGIONS),
                        "payment_method": random.choice(PAYMENT_METHODS),
                    }
                )
                order_number += 1

    rows.sort(key=lambda row: (row["order_date"], row["order_id"]))
    return rows


def build_review_rows(sales_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    review_rows: list[dict[str, object]] = []
    reviewed_orders = random.sample(sales_rows, k=round(len(sales_rows) * 0.38))

    for index, sale in enumerate(reviewed_orders, start=1):
        order_day = date.fromisoformat(str(sale["order_date"]))
        review_day = order_day + timedelta(days=random.randint(2, 24))
        rating = review_rating_for(str(sale["category"]))

        review_rows.append(
            {
                "review_id": f"R{index:07d}",
                "order_id": sale["order_id"],
                "customer_id": sale["customer_id"],
                "product_id": sale["product_id"],
                "product_name": sale["product_name"],
                "category": sale["category"],
                "review_date": review_day.isoformat(),
                "rating": rating,
                "review_text": review_text_for(rating),
                "verified_purchase": True,
            }
        )

    review_rows.sort(key=lambda row: (row["review_date"], row["review_id"]))
    return review_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path.name}")

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    random.seed(RANDOM_SEED)
    sales_rows = build_sales_rows()
    review_rows = build_review_rows(sales_rows)

    write_csv(SALES_CSV, sales_rows)
    write_csv(REVIEWS_CSV, review_rows)

    print(f"Wrote {len(sales_rows):,} sales rows to {SALES_CSV.name}")
    print(f"Wrote {len(review_rows):,} review rows to {REVIEWS_CSV.name}")


if __name__ == "__main__":
    main()
