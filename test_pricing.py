import utils_prescriptivo as utils
import pandas as pd

print("Loading data...")
data = utils.load_data()
if isinstance(data, tuple):
    print(f"Error loading data: {data[1]}")
    exit()

print("\n--- Testing Store Transfers (Relaxed) ---")
demand_stats = utils.calculate_daily_demand(data['ventas'])
transfers = utils.calculate_store_transfers(data['inventario'], demand_stats)

if not transfers.empty:
    print(f"Found {len(transfers)} transfer opportunities.")
    print(transfers.head())
else:
    print("No transfer opportunities found even with relaxed thresholds.")

print("\n--- Testing Dynamic Pricing ---")
elasticity_df = utils.calculate_price_elasticity(data['ventas'], data['productos'])

if not elasticity_df.empty:
    print(f"Calculated elasticity for {len(elasticity_df)} SKUs.")
    print(elasticity_df.head())
else:
    print("No elasticity results found (insufficient price variation).")
