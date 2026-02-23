import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

n_records = 5000
start_date = datetime(2022, 1, 1)
end_date = datetime(2024, 12, 31)

categories = {
    "Electronics":    {"products": ["Laptop","Smartphone","Tablet","Headphones","Smartwatch"], "base_price": (300,1500)},
    "Clothing":       {"products": ["T-Shirt","Jeans","Jacket","Dress","Sneakers"],             "base_price": (20,200)},
    "Home & Kitchen": {"products": ["Blender","Coffee Maker","Vacuum","Air Fryer","Cookware"],  "base_price": (50,400)},
    "Books":          {"products": ["Fiction","Non-Fiction","Textbook","Comics","Biography"],    "base_price": (10,60)},
    "Sports":         {"products": ["Yoga Mat","Dumbbells","Bicycle","Tennis Racket","Running Shoes"], "base_price": (30,600)},
}

regions = ["North", "South", "East", "West", "Central"]
channels = ["Online", "In-Store", "Partner", "Wholesale"]
customer_segments = ["Retail", "Corporate", "SMB", "Government"]
salesperson_names = [
    "Alice Johnson","Bob Martinez","Carol White","David Lee","Emma Brown",
    "Frank Wilson","Grace Kim","Henry Davis","Isabel Garcia","James Taylor"
]

records = []
for i in range(n_records):
    days_range = (end_date - start_date).days
    day_offset = int(np.random.beta(1.5, 1) * days_range)
    order_date = start_date + timedelta(days=day_offset)

    cat = random.choice(list(categories.keys()))
    product = random.choice(categories[cat]["products"])
    lo, hi = categories[cat]["base_price"]
    unit_price = round(np.random.uniform(lo, hi), 2)
    quantity = np.random.randint(1, 15)
    discount_pct = random.choice([0, 0, 0, 5, 10, 15, 20, 25])
    discount_amt = round(unit_price * quantity * discount_pct / 100, 2)
    revenue = round(unit_price * quantity - discount_amt, 2)
    cost = round(revenue * np.random.uniform(0.40, 0.70), 2)
    profit = round(revenue - cost, 2)

    records.append({
        "order_id": f"ORD-{i+1:05d}",
        "order_date": order_date.strftime("%Y-%m-%d"),
        "customer_id": f"CUST-{np.random.randint(1000, 4000):04d}",
        "salesperson": random.choice(salesperson_names),
        "region": random.choice(regions),
        "channel": random.choice(channels),
        "customer_segment": random.choice(customer_segments),
        "category": cat,
        "product": product,
        "quantity": quantity,
        "unit_price": unit_price,
        "discount_pct": discount_pct,
        "discount_amount": discount_amt,
        "revenue": revenue,
        "cost": cost,
        "profit": profit,
    })

df = pd.DataFrame(records)
df.to_csv("/home/claude/sales_analytics/data/sales_data.csv", index=False)
print(f"Generated {len(df)} records. Saved to sales_data.csv")
