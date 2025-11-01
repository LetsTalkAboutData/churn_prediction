import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()
Faker.seed(0)
np.random.seed(0)
random.seed(0)

print("Generating synthetic churn data...")

## Configure parameters
num_customers = 1000
churn_rate = 0.2  # 20% churn rate
customer_id_start = 1001

## Generate Base Features
data = {
    'customer_id': range(customer_id_start, customer_id_start + num_customers),
    'subscription_length_months': np.random.randint(1, 48, num_customers),
    'support_tickets_count': np.random.randint(0, 10, num_customers),
    'avg_order_value': np.round(np.random.uniform(20.0, 200.0, num_customers), 2),
    'total_transactions': np.random.randint(1, 100, num_customers),
    'months_since_last_active': np.random.randint(0, 12, num_customers)
}

df = pd.DataFrame(data)

## Engineer Churn Label
churn_probabilities = np.zeros(num_customers)

# high recency low churn
churn_probabilities -= df['months_since_last_active'] * 0.1

# high support tickets increase churn
churn_probabilities += df['support_tickets_count'] * 0.15

# low subscription length increase churn
churn_probabilities += (48 - df['subscription_length_months']) * 0.05

# low frequency increase churn
churn_probabilities += (100 - df['total_transactions']) * 0.02

# Normalize probabilities to 0-1
prob_scaled = np.clip(churn_probabilities, 0, 1)

# Assign churn based on probabilities
churn_threshold = np.quantile(prob_scaled, 1 - churn_rate)
df['churned'] = (prob_scaled >= churn_threshold).astype(int)

# Save to CSV
df.to_csv('churn_data.csv', index=False)
print("Churn data generated and saved to churn_data.csv")