# generate_ecommerce_data.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_ecommerce_data(num_rows=1_000_000, output_file="ecommerce_data.csv"):
    np.random.seed(42)
    random.seed(42)

    # Sample data pools
    countries = ["USA", "UK", "Germany", "France", "India", "Canada", "Australia", "Brazil", "Japan", "South Africa"]
    categories = ["Electronics", "Clothing", "Books", "Home", "Toys", "Sports", "Beauty", "Automotive"]
    start_date = datetime(2020, 1, 1)

    # Generate synthetic data
    data = {
        "order_id": np.arange(1, num_rows + 1),
        "customer_id": np.random.randint(1, num_rows // 10, size=num_rows),
        "product_id": np.random.randint(1000, 9999, size=num_rows),
        "category": np.random.choice(categories, size=num_rows),
        "price": np.round(np.random.uniform(5.0, 500.0, size=num_rows), 2),
        "quantity": np.random.randint(1, 5, size=num_rows),
        "order_date": [start_date + timedelta(days=random.randint(0, 1095)) for _ in range(num_rows)],
        "country": np.random.choice(countries, size=num_rows)
    }

    df = pd.DataFrame(data)

    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"✅ Generated {num_rows:,} rows and saved to {output_file}")

if __name__ == "__main__":
    # Example: Generate 10 million rows
    generate_ecommerce_data(num_rows=10_000_000, output_file="ecommerce_data.csv")
#using the below anyone to demonstrate the scalability
#python pyspark_ecommerce.py
#python dask_ecommerce.py
