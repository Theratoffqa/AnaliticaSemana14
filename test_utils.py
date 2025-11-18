import utils_prescriptivo as utils
import pandas as pd

print("Loading data...")
data = utils.load_data()
if isinstance(data, tuple):
    print(f"Error loading data: {data[1]}")
else:
    print("Data loaded successfully.")
    print(f"Inventario shape: {data['inventario'].shape}")
    print(f"Ventas shape: {data['ventas'].shape}")
    
    print("\nGenerating recommendations...")
    recommendations = utils.generate_inventory_recommendations(data)
    
    print("\nTop 5 Recommendations:")
    print(recommendations[['tienda', 'sku', 'stock_actual', 'demanda_promedio_diaria', 'Q_optimo', 'Punto_Reorden_s', 'Reordenar']].head())
    
    print("\nSummary of Reorder needed:")
    print(recommendations['Reordenar'].value_counts())
