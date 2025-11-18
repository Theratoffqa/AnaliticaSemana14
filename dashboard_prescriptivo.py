import streamlit as st
import pandas as pd
import plotly.express as px
import utils_prescriptivo as utils

st.set_page_config(page_title="Dashboard Prescriptivo Retail", layout="wide")

st.title("📊 Laboratorio Modelos Prescriptivos Retail")

# Cargar datos
@st.cache_data
def load_data():
    return utils.load_data()

data = load_data()

if isinstance(data, tuple):
    st.error(f"Error al cargar datos: {data[1]}")
    st.stop()

# Sidebar - Configuración
st.sidebar.header("⚙️ Configuración")
service_level = st.sidebar.slider("Nivel de Servicio Objetivo", 0.80, 0.99, 0.95, 0.01)
scenario_idx = st.sidebar.selectbox("Escenario de Costos Logísticos", 
                                    options=data['costos'].index, 
                                    format_func=lambda x: data['costos'].iloc[x]['Escenario'])

# Generar recomendaciones
recommendations = utils.generate_inventory_recommendations(data, scenario_idx, service_level)

# KPIs Principales
col1, col2, col3, col4 = st.columns(4)
total_stock = recommendations['stock_actual'].sum()
total_reorder = recommendations[recommendations['Reordenar']]['sku'].count()
total_investment = (recommendations['Cantidad_A_Pedir'] * recommendations['costo_unitario']).sum()
avg_service = (1 - (recommendations[recommendations['stock_actual'] == 0].shape[0] / recommendations.shape[0])) * 100

col1.metric("Stock Total (Unidades)", f"{total_stock:,.0f}")
col2.metric("SKUs a Reordenar", f"{total_reorder}")
col3.metric("Inversión Sugerida", f"${total_investment:,.2f}")
col4.metric("Disponibilidad Actual", f"{avg_service:.1f}%")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📦 Reposición (s, Q)", "📈 Optimización Multi-Periodo", "🚚 Transferencias", "💲 Precios Dinámicos"])

with tab1:
    st.subheader("Sistema de Revisión Continua (s, Q)")
    st.markdown("Recomendaciones de compra basadas en política (s, Q) optimizada.")
    
    filter_reorder = st.checkbox("Mostrar solo productos a reordenar", value=True)
    
    display_df = recommendations.copy()
    if filter_reorder:
        display_df = display_df[display_df['Reordenar']]
        
    st.dataframe(display_df[['tienda', 'sku', 'stock_actual', 'demanda_promedio_diaria', 'lead_time_dias', 'Punto_Reorden_s', 'Q_optimo', 'Cantidad_A_Pedir', 'costo_unitario']].style.format({
        'demanda_promedio_diaria': '{:.2f}',
        'costo_unitario': '${:.2f}',
        'Cantidad_A_Pedir': '{:.0f}'
    }))
    
    if not display_df.empty:
        fig = px.scatter(display_df, x="stock_actual", y="Punto_Reorden_s", color="tienda", hover_data=['sku'], 
                         title="Stock Actual vs Punto de Reorden")
        fig.add_shape(type="line", x0=0, y0=0, x1=display_df['Punto_Reorden_s'].max(), y1=display_df['Punto_Reorden_s'].max(), line=dict(color="Red", width=1, dash="dash"))
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Optimización de Inventario Multi-Periodo")
    st.markdown("Simulación de planificación de compras para minimizar costos totales.")
    
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        sku_select = st.selectbox("Seleccionar SKU para simular", recommendations['sku'].unique())
        periods = st.slider("Periodos a proyectar (meses)", 3, 12, 6)
        
    # Obtener datos del SKU
    sku_data = recommendations[recommendations['sku'] == sku_select].iloc[0]
    initial_stock_opt = sku_data['stock_actual']
    avg_demand = sku_data['demanda_promedio_diaria'] * 30 # Mensual
    
    # Simular demanda variable
    import numpy as np
    np.random.seed(42)
    demand_forecast = np.random.normal(avg_demand, avg_demand*0.2, periods)
    demand_forecast = [max(0, int(d)) for d in demand_forecast]
    
    costs_opt = {
        'unit_cost': sku_data['costo_unitario'],
        'holding_cost_rate': sku_data['costo_mantenimiento_anual'] / 12, # Mensual
        'order_cost': sku_data['costo_pedido']
    }
    
    if st.button("Ejecutar Optimización"):
        result = utils.optimize_multi_period(demand_forecast, initial_stock_opt, costs_opt)
        
        if result['status'] == 'Optimal':
            res_df = pd.DataFrame({
                'Periodo': range(1, periods + 1),
                'Demanda Proyectada': demand_forecast,
                'Pedido Sugerido': result['orders'],
                'Inventario Final': result['inventory']
            })
            
            st.success(f"Optimización Exitosa. Costo Total Mínimo: ${result['total_cost']:,.2f}")
            st.dataframe(res_df)
            
            fig_opt = px.bar(res_df, x='Periodo', y=['Demanda Proyectada', 'Pedido Sugerido', 'Inventario Final'], barmode='group', title="Plan Óptimo de Compras")
            st.plotly_chart(fig_opt, use_container_width=True)
        else:
            st.error("No se pudo encontrar una solución óptima.")

with tab3:
    st.subheader("Sistema de Transferencias entre Tiendas")
    st.markdown("Sugerencias para mover inventario de tiendas con exceso (>30 días) a tiendas con escasez (<15 días).")
    
    demand_stats = utils.calculate_daily_demand(data['ventas'])
    transfers = utils.calculate_store_transfers(data['inventario'], demand_stats)
    
    if not transfers.empty:
        st.dataframe(transfers)
        st.metric("Total Transferencias Propuestas", len(transfers))
        
        # Visualización simple de transferencias
        fig_trans = px.sunburst(transfers, path=['origen', 'destino', 'sku'], values='cantidad', title="Flujo de Transferencias")
        st.plotly_chart(fig_trans, use_container_width=True)
    else:
        st.info("No se encontraron oportunidades de transferencia con los criterios actuales.")

with tab4:
    st.subheader("Modelo de Precios Dinámicos (Elasticidad)")
    st.markdown("Análisis de elasticidad precio de la demanda para recomendar ajustes de precios.")
    
    if st.button("Calcular Elasticidad"):
        with st.spinner("Calculando regresiones..."):
            elasticity_df = utils.calculate_price_elasticity(data['ventas'], data['productos'])
            
        if not elasticity_df.empty:
            # Check for simulation
            if 'es_simulado' in elasticity_df.columns and elasticity_df['es_simulado'].any():
                st.warning("⚠️ **Modo Simulación Activo**: No se detectó suficiente variación de precios en los datos históricos. Los resultados a continuación son generados aleatoriamente para demostrar la funcionalidad del modelo.")
            
            st.dataframe(elasticity_df.style.format({
                'elasticidad': '{:.2f}',
                'R2': '{:.2f}',
                'p_value': '{:.4f}',
                'precio_promedio': '${:.2f}'
            }))
            
            # Scatter plot para un SKU seleccionado
            sku_elast = st.selectbox("Ver detalle SKU", elasticity_df['sku'].unique())
            sku_row = elasticity_df[elasticity_df['sku'] == sku_elast].iloc[0]
            
            st.info(f"Recomendación para {sku_elast}: **{sku_row['recomendacion']}** (Elasticidad: {sku_row['elasticidad']:.2f})")
            
            if 'es_simulado' in sku_row and sku_row['es_simulado']:
                # Generar gráfico sintético
                st.markdown("*Gráfico Sintético (Simulado)*")
                import numpy as np
                base_price = sku_row['precio_promedio']
                prices = np.linspace(base_price * 0.8, base_price * 1.2, 20)
                # Q = A * P^beta -> ln(Q) = ln(A) + beta*ln(P)
                # Assume A such that at base_price, Q = 100
                A = 100 / (base_price ** sku_row['elasticidad'])
                quantities = A * (prices ** sku_row['elasticidad'])
                # Add noise
                quantities = quantities * np.random.normal(1, 0.05, 20)
                
                synth_df = pd.DataFrame({'Precio': prices, 'Cantidad Estimada': quantities})
                fig_elast = px.scatter(synth_df, x='Precio', y='Cantidad Estimada', 
                                       title=f"Curva de Demanda Simulada: {sku_elast}", trendline="ols")
                st.plotly_chart(fig_elast, use_container_width=True)
            else:
                # Graficar puntos reales
                sku_sales = data['ventas'][data['ventas']['sku'] == sku_elast].copy()
                sku_sales['semana'] = sku_sales['fecha'].dt.to_period('W').astype(str)
                weekly = sku_sales.groupby(['semana']).agg({
                    'cantidad_vendida': 'sum',
                    'precio_venta_unitario': 'mean'
                }).reset_index()
                
                fig_elast = px.scatter(weekly, x='precio_venta_unitario', y='cantidad_vendida', 
                                       title=f"Curva de Demanda Real: {sku_elast}", trendline="ols")
                st.plotly_chart(fig_elast, use_container_width=True)
            
        else:
            st.warning("No se encontraron suficientes variaciones de precio para calcular elasticidad.")
