import utils_prescriptivo as utils
import pandas as pd

data = utils.load_data()
ventas = data['ventas']
inventario = data['inventario']

print("--- DATA DEBUG ---")

# 1. Analyze Inventory Levels
demand_stats = utils.calculate_daily_demand(ventas)
df = pd.merge(inventario, demand_stats, on=['tienda', 'sku'], how='inner')
df['days_of_supply'] = df['stock_actual'] / df['demanda_promedio_diaria'].replace(0, 0.001)

print("\nDays of Supply Stats:")
print(df['days_of_supply'].describe())

print("\nPotential Excess (> 30 days):", len(df[df['days_of_supply'] > 30]))
print("Potential Shortage (< 15 days):", len(df[df['days_of_supply'] < 15]))

# Check if there is any overlap in SKUs
excess_skus = set(df[df['days_of_supply'] > 30]['sku'])
shortage_skus = set(df[df['days_of_supply'] < 15]['sku'])
common_skus = excess_skus.intersection(shortage_skus)
print(f"SKUs with BOTH Excess (somewhere) and Shortage (somewhere else): {len(common_skus)}")

# 2. Analyze Price Variation
print("\nPrice Variation Stats:")
price_counts = ventas.groupby('sku')['precio_venta_unitario'].nunique()
print(price_counts.value_counts().sort_index())

print("\nExample SKUs with >1 price:")
print(price_counts[price_counts > 1].head())
