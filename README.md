# Laboratorio de Modelos Prescriptivos Retail

Este proyecto implementa una suite de modelos analíticos prescriptivos para la optimización de inventarios y precios en un entorno de retail. Incluye un dashboard interactivo para la toma de decisiones.

## 🚀 Instrucciones de Ejecución

### 1. Prerrequisitos
Asegúrate de tener Python instalado. Instala las librerías necesarias ejecutando:

```bash
pip install pandas numpy scipy streamlit plotly
```

### 2. Ejecutar el Dashboard
Para iniciar la aplicación, ejecuta el siguiente comando en tu terminal:

```bash
streamlit run dashboard_prescriptivo.py
```

Esto abrirá automáticamente el dashboard en tu navegador predeterminado.

---

## 🧠 Explicación de los Modelos

El sistema incluye 4 modelos prescriptivos diseñados para responder diferentes preguntas de negocio:

### 1. Sistema de Revisión Continua (s, Q)
> **¿Cuándo pedir y cuánto pedir?**

Este es el modelo base para la gestión de inventario.
*   **Punto de Reorden (s)**: Nivel de inventario al cual se debe emitir una nueva orden de compra para evitar quiebres de stock durante el tiempo de entrega (Lead Time).
*   **Cantidad Económica de Pedido (Q)**: La cantidad óptima a pedir que minimiza la suma de los costos de pedido y los costos de mantenimiento de inventario.
*   **Objetivo**: Mantener el Nivel de Servicio deseado (ej. 95%) al menor costo posible.

### 2. Optimización Multi-Periodo (Programación Lineal)
> **¿Cómo planificar mis compras a futuro?**

A diferencia del modelo (s, Q) que reacciona al momento, este modelo es estratégico.
*   Utiliza **Programación Lineal** para planificar las compras de los próximos meses (ej. 6 meses).
*   Considera la demanda proyectada variable y busca minimizar el costo total acumulado en todo el horizonte de tiempo.
*   **Objetivo**: Suavizar las compras y evitar costos excesivos de almacenamiento o pedidos de urgencia.

### 3. Sistema de Transferencias entre Tiendas
> **¿Cómo equilibrar el inventario sin comprar más?**

Este modelo optimiza la distribución del stock existente.
*   Identifica tiendas con **Exceso de Stock** (> 12 días de venta).
*   Identifica tiendas con **Riesgo de Quiebre** (< 6 días de venta).
*   Propone movimientos (transferencias) desde las tiendas con exceso hacia las tiendas con escasez.
*   **Objetivo**: Mejorar la disponibilidad y reducir el inventario inmovilizado sin incurrir en costos de compra a proveedores.

### 4. Modelo de Precios Dinámicos (Elasticidad)
> **¿Cuál es el precio óptimo para maximizar ingresos?**

Este modelo utiliza la elasticidad precio de la demanda ($\beta$) calculada mediante regresión logarítmica ($\ln(Q) = \alpha + \beta \cdot \ln(P)$).
*   **Demanda Elástica ($\beta < -1$)**: Los clientes son muy sensibles al precio. **Recomendación**: Bajar precio para aumentar significativamente el volumen de venta e ingresos.
*   **Demanda Inelástica ($0 > \beta > -1$)**: Los clientes son poco sensibles. **Recomendación**: Subir precio para aumentar el margen de ganancia sin perder muchas ventas.
*   *Nota: Si no hay suficientes datos históricos de variación de precios, el sistema utiliza una simulación para demostrar la funcionalidad.*
