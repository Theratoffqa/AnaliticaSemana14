import utils_prescriptivo as utils
import pandas as pd
import numpy as np

print("Loading data...")
data = utils.load_data()
if isinstance(data, tuple):
    print(f"Error loading data: {data[1]}")
    exit()

print("\n--- Testing Store Transfers ---")
demand_stats = utils.calculate_daily_demand(data['ventas'])
transfers = utils.calculate_store_transfers(data['inventario'], demand_stats)

if not transfers.empty:
    print(f"Found {len(transfers)} transfer opportunities.")
    print(transfers.head())
else:
    print("No transfer opportunities found (this might be expected depending on data).")

print("\n--- Testing Multi-Period Optimization ---")
# Mock data for optimization
demand_forecast = [100, 120, 110, 130, 150, 140] # 6 periods
initial_stock = 50
costs = {
    'unit_cost': 10,
    'holding_cost_rate': 0.02, # 2% per period
    'order_cost': 0 # Assumed variable only for LP
}

result = utils.optimize_multi_period(demand_forecast, initial_stock, costs)
if result['status'] == 'Optimal':
    print("Optimization Successful!")
    print(f"Total Cost: {result['total_cost']:.2f}")
    print(f"Orders: {result['orders']}")
    print(f"Inventory: {result['inventory']}")
else:
    print(f"Optimization Failed: {result['message']}")
