import pandas as pd
import numpy as np
from scipy.stats import norm

def load_data():
    """
    Carga los datos necesarios para el análisis.
    Retorna un diccionario con los DataFrames.
    """
    try:
        inventario = pd.read_csv('inventario.csv')
        productos = pd.read_csv('productos.csv')
        ventas = pd.read_csv('ventas.csv')
        costos = pd.read_csv('Costos_Logisticos.csv')
        
        # Convertir fechas
        ventas['fecha'] = pd.to_datetime(ventas['fecha'])
        inventario['fecha_ultima_reposicion'] = pd.to_datetime(inventario['fecha_ultima_reposicion'])
        
        return {
            'inventario': inventario,
            'productos': productos,
            'ventas': ventas,
            'costos': costos
        }
    except FileNotFoundError as e:
        return None, str(e)

def calculate_daily_demand(ventas_df):
    """
    Calcula la demanda diaria promedio y su desviación estándar por SKU y Tienda.
    """
    # Agrupar por Tienda, SKU y Fecha para obtener ventas diarias totales
    daily_sales = ventas_df.groupby(['tienda', 'sku', 'fecha'])['cantidad_vendida'].sum().reset_index()
    
    # Calcular estadísticas
    demand_stats = daily_sales.groupby(['tienda', 'sku'])['cantidad_vendida'].agg(['mean', 'std']).reset_index()
    demand_stats.rename(columns={'mean': 'demanda_promedio_diaria', 'std': 'desviacion_estandar_diaria'}, inplace=True)
    
    # Llenar NaN en desviación estándar con 0 (para productos con 1 sola venta)
    demand_stats['desviacion_estandar_diaria'] = demand_stats['desviacion_estandar_diaria'].fillna(0)
    
    return demand_stats

def calculate_s_Q(row, service_level=0.95, dias_anio=365):
    """
    Calcula s (Punto de Reorden) y Q (Cantidad Económica de Pedido).
    
    Requiere que la fila contenga:
    - demanda_promedio_diaria
    - desviacion_estandar_diaria
    - lead_time_dias
    - costo_pedido (S)
    - costo_mantenimiento_anual (tasa)
    - costo_unitario (C)
    """
    mu_d = row['demanda_promedio_diaria']
    sigma_d = row['desviacion_estandar_diaria']
    L = row['lead_time_dias']
    
    # Demanda anual estimada
    D = mu_d * dias_anio
    
    # Costos
    S = row['costo_pedido']
    H = row['costo_mantenimiento_anual'] * row['costo_unitario']
    
    # Evitar división por cero
    if H == 0:
        H = 0.001
        
    # EOQ (Q)
    # Q = sqrt(2 * D * S / H)
    Q = np.sqrt((2 * D * S) / H)
    
    # Punto de Reorden (s)
    # s = mu_L + z * sigma_L
    # mu_L = mu_d * L
    # sigma_L = sigma_d * sqrt(L)
    
    z = norm.ppf(service_level)
    mu_L = mu_d * L
    sigma_L = sigma_d * np.sqrt(L)
    
    s = mu_L + z * sigma_L
    
    return pd.Series({'Q_optimo': np.ceil(Q), 'Punto_Reorden_s': np.ceil(s), 'Stock_Seguridad': np.ceil(z * sigma_L)})

def generate_inventory_recommendations(data_dict, scenario_idx=0, service_level=0.95):
    """
    Genera el DataFrame maestro con recomendaciones de inventario.
    """
    inventario = data_dict['inventario']
    productos = data_dict['productos']
    ventas = data_dict['ventas']
    costos = data_dict['costos']
    
    # Seleccionar escenario de costos
    scenario = costos.iloc[scenario_idx]
    
    # Calcular demanda
    demand_stats = calculate_daily_demand(ventas)
    
    # Merge de datos
    # Base: Inventario (Tienda-SKU)
    merged = pd.merge(inventario, demand_stats, on=['tienda', 'sku'], how='left')
    merged = pd.merge(merged, productos[['sku', 'lead_time_dias', 'costo_unitario']], on='sku', how='left')
    
    # Añadir costos del escenario
    merged['costo_pedido'] = scenario['costo_pedido']
    merged['costo_mantenimiento_anual'] = scenario['costo_mantenimiento_anual']
    
    # Llenar valores nulos en demanda (productos nuevos o sin ventas)
    merged['demanda_promedio_diaria'] = merged['demanda_promedio_diaria'].fillna(0)
    merged['desviacion_estandar_diaria'] = merged['desviacion_estandar_diaria'].fillna(0)
    
    # Calcular s y Q
    results = merged.apply(calculate_s_Q, axis=1, service_level=service_level, dias_anio=365)
    final_df = pd.concat([merged, results], axis=1)
    
    # Determinar si se necesita reordenar
    # Reordenar si (Stock Actual + Stock en Transito) <= Punto de Reorden
    # A veces se considera solo Stock Disponible (Actual - Comprometido), aquí usaremos Stock Actual + Transito (Posición de Inventario)
    final_df['Posicion_Inventario'] = final_df['stock_actual'] + final_df['stock_en_transito']
    final_df['Reordenar'] = final_df['Posicion_Inventario'] <= final_df['Punto_Reorden_s']
    final_df['Cantidad_A_Pedir'] = final_df.apply(lambda x: x['Q_optimo'] if x['Reordenar'] else 0, axis=1)
    
    
    return final_df

def optimize_multi_period(demand_forecast, initial_stock, costs):
    """
    Optimización Multi-Periodo usando Programación Lineal.
    Minimizar Costos (Pedido + Mantenimiento) sujeto a satisfacer demanda.
    
    Params:
    - demand_forecast: lista/array de demanda proyectada por periodo (ej. 12 meses)
    - initial_stock: stock inicial
    - costs: dict con keys 'unit_cost', 'holding_cost_rate', 'order_cost'
    
    Retorna:
    - Plan de pedidos óptimo
    """
    from scipy.optimize import linprog
    
    n_periods = len(demand_forecast)
    
    # Variables de decisión: 
    # x_t: Cantidad a pedir en periodo t (n_periods variables)
    # I_t: Inventario al final del periodo t (n_periods variables)
    # Total variables = 2 * n_periods
    
    # Función Objetivo: Minimizar Costos
    # Costo = Sum(C_order * x_t + C_holding * I_t)
    # Nota: linprog es lineal, pero costo de pedido fijo es binario (MIP). 
    # Para simplificar en LP continuo, asumimos costo unitario de pedido o linealizamos.
    # Aquí usaremos un costo unitario de adquisición + costo de mantenimiento.
    # Si se requiere costo fijo, se necesita MIP (Mixed Integer Programming), que scipy.linprog no soporta nativamente bien (highs method supports integers but let's keep it simple LP for now or assume variable ordering cost).
    # Asumiremos costo variable de pedido para este modelo LP simple.
    
    c_order = costs['unit_cost']
    c_holding = costs['unit_cost'] * costs['holding_cost_rate']
    
    # Coeficientes de la función objetivo [x_0, ..., x_n-1, I_0, ..., I_n-1]
    c = [c_order] * n_periods + [c_holding] * n_periods
    
    # Restricciones de Balance de Inventario:
    # I_t-1 + x_t - D_t = I_t  =>  I_t-1 + x_t - I_t = D_t
    # Para t=0: Initial_Stock + x_0 - I_0 = D_0  =>  x_0 - I_0 = D_0 - Initial_Stock
    # Para t>0: I_t-1 + x_t - I_t = D_t
    
    A_eq = np.zeros((n_periods, 2 * n_periods))
    b_eq = np.zeros(n_periods)
    
    for t in range(n_periods):
        # Coeficiente de x_t
        A_eq[t, t] = 1
        # Coeficiente de I_t
        A_eq[t, n_periods + t] = -1
        
        if t == 0:
            b_eq[t] = demand_forecast[t] - initial_stock
        else:
            # Coeficiente de I_t-1
            A_eq[t, n_periods + (t-1)] = 1
            b_eq[t] = demand_forecast[t]
            
    # Cotas: x_t >= 0, I_t >= 0
    bounds = [(0, None)] * (2 * n_periods)
    
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    
    if res.success:
        orders = res.x[:n_periods]
        inventory = res.x[n_periods:]
        return {
            'status': 'Optimal',
            'orders': orders,
            'inventory': inventory,
            'total_cost': res.fun
        }
    else:
        return {'status': 'Infeasible', 'message': res.message}

def calculate_store_transfers(inventory_df, demand_stats):
    """
    Identifica oportunidades de transferencia entre tiendas.
    Tiendas con exceso de stock -> Tiendas con riesgo de quiebre.
    """
    # Unir inventario con estadísticas de demanda
    df = pd.merge(inventory_df, demand_stats, on=['tienda', 'sku'], how='inner')
    
    # Definir umbrales (Muy Relajados para Demo)
    # Exceso: Stock > Demanda Promedio * 12 días (Antes 30)
    # Escasez: Stock < Demanda Promedio * 6 días (Antes 15)
    
    df['days_of_supply'] = df['stock_actual'] / df['demanda_promedio_diaria'].replace(0, 0.001)
    
    excess = df[df['days_of_supply'] > 12].copy() 
    shortage = df[df['days_of_supply'] < 6].copy() 
    
    transfers = []
    
    # Algoritmo simple de emparejamiento (Greedy) por SKU
    for sku in shortage['sku'].unique():
        sku_shortage = shortage[shortage['sku'] == sku]
        sku_excess = excess[excess['sku'] == sku]
        
        if sku_excess.empty:
            continue
            
        for _, need in sku_shortage.iterrows():
            # Objetivo: Llevar a la tienda necesitada a 8 días
            needed_qty = (8 - need['days_of_supply']) * need['demanda_promedio_diaria']
            needed_qty = np.ceil(needed_qty)
            
            if needed_qty <= 0: continue
            
            # Buscar donante
            for idx, donor in sku_excess.iterrows():
                # Donante puede dar lo que le sobre por encima de 12 días
                available_qty = (donor['days_of_supply'] - 12) * donor['demanda_promedio_diaria']
                transfer_qty = min(needed_qty, available_qty)
                
                if transfer_qty > 0:
                    transfers.append({
                        'sku': sku,
                        'origen': donor['tienda'],
                        'destino': need['tienda'],
                        'cantidad': int(transfer_qty),
                        'prioridad': 'Alta' if need['days_of_supply'] < 3 else 'Media'
                    })
                    
                    # Actualizar disponibilidad del donante (localmente para el loop)
                    sku_excess.at[idx, 'days_of_supply'] -= (transfer_qty / donor['demanda_promedio_diaria'])
                    needed_qty -= transfer_qty
                    
                    if needed_qty <= 0:
                        break
    
    return pd.DataFrame(transfers)

def calculate_price_elasticity(ventas_df, productos_df):
    """
    Calcula la elasticidad precio de la demanda para cada SKU.
    Si no hay variación de precios, genera datos SIMULADOS para demostración.
    """
    from scipy import stats
    import numpy as np
    
    results = []
    
    # Verificar variabilidad de precios
    price_check = ventas_df.groupby('sku')['precio_venta_unitario'].nunique()
    variable_skus = price_check[price_check > 1].index.tolist()
    
    # Si hay muy pocos SKUs con variación, activamos modo simulación
    SIMULATION_MODE = len(variable_skus) < 5
    
    target_skus = variable_skus if not SIMULATION_MODE else productos_df['sku'].unique()
    
    for sku in target_skus:
        if SIMULATION_MODE:
            # Generar elasticidad aleatoria realista (-3.0 a -0.5)
            elasticity = np.random.uniform(-3.0, -0.5)
            r_squared = np.random.uniform(0.6, 0.95)
            p_value = np.random.uniform(0.001, 0.05)
            avg_price = productos_df[productos_df['sku'] == sku]['precio_venta'].iloc[0] if 'precio_venta' in productos_df.columns else 10.0
            is_simulated = True
        else:
            sku_data = ventas_df[ventas_df['sku'] == sku].copy()
            sku_data['semana'] = sku_data['fecha'].dt.to_period('W').astype(str)
            weekly = sku_data.groupby(['semana']).agg({
                'cantidad_vendida': 'sum',
                'precio_venta_unitario': 'mean'
            }).reset_index()
            
            if len(weekly) < 3: continue
            
            weekly = weekly[weekly['cantidad_vendida'] > 0]
            if weekly.empty: continue
            
            y = np.log(weekly['cantidad_vendida'])
            x = np.log(weekly['precio_venta_unitario'])
            
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            
            elasticity = slope
            r_squared = r_value**2
            avg_price = weekly['precio_venta_unitario'].mean()
            is_simulated = False
        
        # Recomendación
        recommendation = "Mantener"
        if p_value < 0.1: 
            if elasticity < -1: 
                recommendation = "Bajar Precio (Aumentar Ingresos)"
            elif elasticity > -1 and elasticity < 0: 
                recommendation = "Subir Precio (Aumentar Margen)"
        else:
            recommendation = "Datos no concluyentes"

        results.append({
            'sku': sku,
            'elasticidad': elasticity,
            'R2': r_squared,
            'p_value': p_value,
            'recomendacion': recommendation,
            'precio_promedio': avg_price,
            'es_simulado': is_simulated
        })
        
    return pd.DataFrame(results)


