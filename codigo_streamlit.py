import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Dataset/dataset_limpio.csv")

st.set_page_config(
    page_title="Proyecto Machine Learning",
    page_icon="📦",
    layout="wide"
)

# MENÚ LATERAL
menu = st.sidebar.radio(
    "Navegación",
    [
        "Objetivo del proyecto",
        "Dataset",
        "Análisis exploratorio",
        "Machine Learning",
        "Resultados y conclusiones"
    ]
)

# SECCIÓN OBJETIVO
if menu == "Objetivo del proyecto":

    st.title("📦 Machine Learning Aplicado a la Predicción de Retrasos Logísticos")

    st.write("""
        Los retrasos en las entregas representan uno de los principales desafíos dentro de la cadena de suministro, ya que generan costes adicionales, afecta al nivel de servicio y reduce la satisfacción del cliente. 
        
        Por ello, En este proyecto se aplicaron diferentes modelos de Machine Learning sobre datos relacionados con ventas, envíos, mercados y categorías de producto con el objetivo de identificar pedidos con mayor riesgo de retraso.
        """)

    st.header("🎯 Objetivo del proyecto")

    st.write("""
    El objetivo del proyecto es identificar patrones que permitan detectar retrasos en las entregas con antelación.


    Metodología del proyecto:

    - Preparación y limpieza de datos
    - Análisis exploratorio para identificar patrones y tendencias (EDA)
    - Transformación y selección de variables relevantes
    - Entrenamiento y evaluación de diferentes modelos predictivos
    - Comparación de resultados y selección del modelo con mejor rendimiento

    El modelo final busca mejorar la toma de decisiones y optimizar las operaciones dentro de la cadena de suministro. 
    """)

# SECCIÓN DATASET
elif menu == "Dataset":

    st.title("📊 Dataset")

    st.write("""
    El dataset utilizado recoge información histórica de pedidos logísticos, incluyendo datos de ventas, envíos, clientes, productos y mercados.
    
    A partir de esta información, se analizan distintos factores que podrían estar relacionados con los retrasos en las entregas.
    """)

    st.markdown("---")

    st.subheader("🎯 Variable objetivo")

    st.info("""
    La variable objetivo utilizada en este proyecto es Late Delivery Risk, que indica si un pedido presenta riesgo de retraso en la entrega.
    - 0 → Pedido entregado a tiempo
    - 1 → Pedido con riesgo de retraso
    A partir de esta variable, se entrenaron diferentes modelos de clasificación para predecir posibles incidencias en las entregas.
    """)

    st.markdown("---")

    st.subheader("📌 Principales variables del proyecto")

    st.write("""
    Para construir los modelos se utilizaron diferentes tipos de información relacionada con las operaciones logísticas, las ventas y las características de los pedidos.
    """)

    st.markdown("""
    ### 🚚 Información logística
    - Shipping Mode
    - Market
    - Region
    - Order Priority

    ### 📦 Información comercial
    - Sales
    - Profit
    - Quantity
    - Discounts

    ### 👥 Información referente a clientes y productos
    - Customer Segment
    - Category

    ### 📅 Fechas
    - Order Date
    - Shipping Date
    - Delivery Time
    """)

    st.markdown("---")

    st.subheader(" Vista previa del dataset")

    df = pd.read_csv("Dataset/dataset_limpio.csv")

    st.dataframe(df.head())


# SECCIÓN ANÁLISIS EXPLORATORIO
elif menu == "Análisis exploratorio":

    st.title("📈 Análisis exploratorio de datos")

    st.write("""
    En esta sección se analizaron las principales variables del dataset para entender mejor el comportamiento de los pedidos e identificar posibles factores relacionados con los retrasos en laas entregas. 
    """)


    st.subheader("1. Distribución de la variable objetivo")

    st.write("""
    Como punto de partida, analizamos la distribución de la variable objetivo para conocer la proporción de pedidos con y sin riesgo de retraso.
    """)

    df = pd.read_csv("Dataset/dataset_limpio.csv")

    late_counts = df["late_delivery_risk"].value_counts()

    fig, ax = plt.subplots(figsize=(4,5))

    late_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Late Delivery Risk")
    ax.set_ylabel("Número de pedidos")

    st.pyplot(fig, use_container_width=False)

    st.info("""
    La variable objetivo presenta una distribución bastante equilibrada entre pedidos con y sin retraso. Esto permite entrenar los modelos en condiciones adecuadas y, al mismo tiempo, pone de manifiesto que los retrasos forman parte de la operativa habitual y pueden afectar al nivel de servicio ofrecido al cliente.
    """)

    st.markdown("---")


    st.subheader("2. Shipping Mode vs Late Delivery Risk")

    st.write("""
    En este gráfico analizamos cómo se comportan los retrasos según el modo de envío utilizado.
    """)

    fig, ax = plt.subplots(figsize=(4,5))

    sns.countplot(
       data=df,
       x="shipping_mode",
       hue="late_delivery_risk",
       ax=ax
    )

    plt.xticks(rotation=20)

    st.pyplot(fig, use_container_width=False)

    st.info("""
    Standard Class es el modo de envío más utilizado y, por tanto, también concentra un mayor número de retrasos.
    Sin embargo, también es importante observar el comportamiento de First Class, ya que aunque tiene menos volumen, presenta una proporción relevante de pedidos con retraso. 
    """)

    st.markdown("---")


    st.subheader("3. Market vs Late Delivery Risk")

    st.write("""
    Analizamos cómo se distribuyen los pedidos con y sin retraso por los diferentes mercados. 
    """)

    fig, ax = plt.subplots(figsize=(5,4))

    sns.countplot(
       data=df,
       y="market",
       hue="late_delivery_risk",
       ax=ax
       )

    st.pyplot(fig, use_container_width=False)

    st.info("""
    LATAM y Europe concentran el mayor volumen de pedidos y, por tanto, también una parte importante de los retrasos.
    Este análisis ayuda a identificar en qué mercados puede ser más necesario reforzar la planificación logística y el seguimiento de pedidos. 
    """)

    st.markdown("---")


    st.subheader("4. Sales vs Late Delivery Risk")

    st.write("""
    A continuación, analizamos si existe alguna diferencia en el volumen de ventas entre los pedidos retrasados y los entregados a tiempo.
    """)

    fig, ax = plt.subplots(figsize=(4,5))

    sns.boxplot(
        data=df,
        x="late_delivery_risk",
        y="sales",
        ax=ax
        )

    ax.set_xlabel("Late Delivery Risk")
    ax.set_ylabel("Sales")

    st.pyplot(fig, use_container_width=False)

    st.info("""
    Los pedidos con mayor valor de venta no parecen presentar un comportamiento diferente en términos de retrasos.
    Esto indica que el riesgo de retraso probablemente esté más relacionado con factores operativos y logísticos que con el importe de la venta.
    """)

    st.markdown("---")


    st.subheader("5. Correlation Heatmap")

    st.write("""
    En este gráfico, vamos a ver cómo se relacionan entre sí las principales variables numéricas del dataset.
    """)

    fig, ax = plt.subplots(figsize=(4,5))

    sns.heatmap(
        df.corr(numeric_only=True),
        cmap="coolwarm",
        annot=False,
        ax=ax
    )

    ax.set_title("Correlation Heatmap")

    st.pyplot(fig, use_container_width=False)

    st.info("""
    Aunque existen algunas relaciones entre variables como ventas, descuentos o beneficios, no se observa una relación especialmente fuerte con la variable objetivo.
    Esto sugiere que los retrasos no dependen de un único factor, sino de la combinación de múltiples variables, lo que justifica el uso de modelos de Machine Learning para identificar patrones más complejos.
    """)


# SECCIÓN MODELO DE MACHINE LEARNING
elif menu == "Machine Learning":

    st.title("🤖 Modelos de Machine Learning")

    st.write("""
    Una vez explorados y preparados los datos, se entrenaron diferentes modelos de clasificación con el objetivo de predecir el riesgo de retraso en los pedidos.

    El propósito de esta fase fue comparar distintas alternativas y seleccionar la solución con mejor rendimiento predictivo.
    """)

    st.subheader("0. Preparación de los datos")

    st.write("""
    Antes del entrenamiento, fue necesario preparar los datos para que pudieran ser utilizados por los algoritmos de Machine Learning.
    """)

    st.markdown("""
    - División de datos en entrenamiento y prueba
    - Codificación de variables categóricas (One-Hot Encoding)
    - Escalado de variables numéricas
    - Entrenamiento y evaluación de modelos
    """)
    st.markdown("---")

    st.subheader("1. División de los datos")

    col1, col2 = st.columns(2)
    col1.metric("Entrenamiento", "80%")
    col2.metric("Prueba", "20%")

    st.markdown("---")

    st.subheader("2. Modelos evaluados")

    st.write("""
    Se probaron diferentes algoritmos de clasificación para comparar su capacidad de predecir retrasos en las entregas.
    """)


    st.markdown("""
    - K-Nearest Neighbors (KNN)
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - AdaBoost
    - Gradient Boosting
    """)

    st.markdown("---")

    st.subheader("3. Comparación de resultados")

    results = pd.DataFrame({
        "Modelo": [
            "Random Forest",
            "Decision Tree",
            "KNN",
            "Gradient Boosting",
            "Logistic Regression",
            "AdaBoost"
        ],
        "Accuracy": [
            0.762879,
            0.712913,
            0.695519,
            0.694521,
            0.694466,
            0.690561
        ]
    })

    results_display = results.copy()

    results_display["Accuracy"] = (
        results_display["Accuracy"] * 100
    ).round(2)

    results_display["Accuracy"] = (
        results_display["Accuracy"].astype(str) + "%"
    )

    st.table(results_display)

    st.markdown("---")

    fig, ax = plt.subplots(figsize=(4,5))

    sns.barplot(
        data=results,
        x="Accuracy",
        y="Modelo",
        ax=ax
    )

    ax.set_title("Comparación de Accuracy entre modelos")

    st.pyplot(fig, use_container_width=False)

    st.markdown("---")

    st.subheader("4. Modelo seleccionado")

    col1, col2 = st.columns(2)
    col1.metric("Modelo ganador", "Random Forest")
    col2.metric("Accuracy", "76.3%")

    st.info("""
    Random Forest obtuvo el mejor rendimiento entre los modelos evaluados, alcanzando una precisión cercana al 76%.

    Esto indica que la combinación de múltiples árboles de decisión permite capturar mejor los patrones asociados a los retrasos que otros algoritmos más simples.
    """)


# SECCIÓN RESULTADOS Y CONCLUSIONES
elif menu == "Resultados y conclusiones":

    st.title("📈 Resultados y conclusiones")

    st.write("""
    Tras comparar los diferentes modelos de Machine Learning, Random Forest obtuvo el mejor rendimiento y fue seleccionado como modelo final para este proyecto.
    """)

    col1, col2 = st.columns(2)
    col1.metric("Modelo seleccionado", "Random Forest")
    col2.metric("Accuracy", "76.3%")

    st.markdown("---")

    st.subheader("Conclusiones")

    st.markdown("""
    - Los retrasos representan una parte relevante de los pedidos analizados.
    - Standard Class concentra el mayor volumen de pedidos y retrasos.
    - LATAM y Europe presentan una elevada concentración de actividad logística.
    - No existe una única variable capaz de explicar los retrasos por sí sola.
    - El riesgo de retraso depende de la combinación de múltiples factores operativos.
    """)

    st.markdown("---")

    st.subheader("💡 Valor del proyecto")

    st.write("""
    Una solución de este tipo podría utilizarse para identificar pedidos con mayor riesgo de retraso antes de que se produzca la incidencia.

    Disponer de esta información permitiría priorizar recursos, mejorar el seguimiento de envíos y apoyar una planificación logística más eficiente.
    """)

    st.markdown("---")

    st.success("""
    Este proyecto muestra cómo el análisis de datos y el Machine Learning pueden utilizarse para anticipar riesgos logísticos y apoyar una toma de decisiones más informada dentro de la cadena de suministro.
    """)
            