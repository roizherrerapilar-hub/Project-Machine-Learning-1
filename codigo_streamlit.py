import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Proyecto Machine Learning",
    page_icon="📦",
    layout="wide"
)

# Cargamos el dataset una sola vez (antes lo estaba leyendo 3 veces en distintas secciones)
df = pd.read_csv("Dataset/dataset_limpio.csv")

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
    Los retrasos en las entregas son uno de los problemas más comunes dentro de la cadena de suministro. 
    Cuestan dinero, bajan el nivel de servicio y al final el que más lo nota es el cliente. 

    Para este proyecto usé datos de ventas, envíos, mercados y categorías de producto para intentar predecir 
    qué pedidos tienen más riesgo de llegar tarde.
    """)

    st.header("🎯 Objetivo del proyecto")

    st.write("""
    La idea principal es detectar con antelación qué pedidos tienen más probabilidad de retrasarse.

    Para llegar a esto seguí estos pasos:

    - Limpieza y preparación de los datos
    - Análisis exploratorio para ver patrones y tendencias (EDA)
    - Selección de las variables que parecían más relevantes
    - Entrenamiento y evaluación de varios modelos
    - Comparar resultados y quedarme con el que mejor funcionó

    Con esto se busca ayudar a tomar mejores decisiones dentro de la cadena de suministro. 
    """)

# SECCIÓN DATASET
elif menu == "Dataset":

    st.title("📊 Dataset")

    st.write("""
    El dataset tiene información histórica de pedidos logísticos: ventas, envíos, clientes, productos y mercados.

    A partir de esta información analicé qué factores podrían estar relacionados con los retrasos en las entregas.
    """)

    st.markdown("---")

    st.subheader("🎯 Variable objetivo")

    st.info("""
    La variable objetivo es Late Delivery Risk, que indica si un pedido tiene riesgo de retraso:
    - 0 → Pedido entregado a tiempo
    - 1 → Pedido con riesgo de retraso

    Con esta variable entrené los distintos modelos de clasificación.
    """)

    st.markdown("---")

    st.subheader("📌 Principales variables del proyecto")

    st.write("""
    Para construir los modelos usé varios tipos de información relacionada con la parte logística, 
    comercial y de los propios pedidos.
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

    ### 👥 Información de clientes y productos
    - Customer Segment
    - Category

    ### 📅 Fechas
    - Order Date
    - Shipping Date
    - Delivery Time
    """)

    st.markdown("---")

    st.subheader("Vista previa del dataset")

    st.dataframe(df.head())


# SECCIÓN ANÁLISIS EXPLORATORIO
elif menu == "Análisis exploratorio":

    st.title("📈 Análisis exploratorio de datos")

    st.write("""
    Aquí analicé las variables principales del dataset para entender mejor el comportamiento de los pedidos 
    e intentar ver qué factores se relacionan con los retrasos en las entregas.
    """)

    st.subheader("1. Distribución de la variable objetivo")

    st.write("""
    Lo primero que miré fue la proporción de pedidos con y sin riesgo de retraso.
    """)

    late_counts = df["late_delivery_risk"].value_counts()

    fig, ax = plt.subplots(figsize=(4, 5))

    late_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Late Delivery Risk")
    ax.set_ylabel("Número de pedidos")

    st.pyplot(fig, use_container_width=False)

    st.info("""
    La variable objetivo está bastante balanceada entre pedidos con y sin retraso, lo cual es bueno para 
    entrenar los modelos. También muestra que los retrasos no son algo puntual, sino que forman parte del 
    día a día de la operación y pueden afectar al servicio que se le da al cliente.
    """)

    st.markdown("---")


    st.subheader("2. Shipping Mode vs Late Delivery Risk")

    st.write("""
    Aquí veo si el modo de envío tiene algo que ver con el retraso del pedido.
    """)

    fig, ax = plt.subplots(figsize=(4, 5))

    sns.countplot(
       data=df,
       x="shipping_mode",
       hue="late_delivery_risk",
       ax=ax
    )

    plt.xticks(rotation=20)

    st.pyplot(fig, use_container_width=False)

    st.info("""
    Standard Class es el modo de envío más usado, así que también concentra la mayor parte de los retrasos.
    First Class llama la atención porque, aunque tiene menos volumen, igual tiene bastantes pedidos retrasados. 
    Same Day parece el más equilibrado, aunque supongo que es porque tiene mucho menos volumen y probablemente 
    se trata como un servicio premium con más prioridad.
    """)

    st.markdown("---")


    st.subheader("3. Market vs Late Delivery Risk")

    st.write("""
    Ahora veo cómo se reparten los pedidos con y sin retraso según el mercado. 
    """)

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.countplot(
       data=df,
       y="market",
       hue="late_delivery_risk",
       ax=ax
       )

    st.pyplot(fig, use_container_width=False)

    st.info("""
    LATAM y Europe son los mercados con más volumen de pedidos, y por lo tanto también los que más retrasos 
    acumulan. Esto puede servir para saber en qué mercados conviene reforzar más la planificación logística.
    """)

    st.markdown("---")


    st.subheader("4. Sales vs Late Delivery Risk")

    st.write("""
    Aquí quería ver si hay alguna diferencia en las ventas entre pedidos retrasados y los que llegaron a tiempo.
    """)

    fig, ax = plt.subplots(figsize=(4, 5))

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
    No se ve una diferencia clara entre los pedidos con más venta y los retrasos. Esto me hace pensar que el 
    retraso depende más de temas operativos y logísticos que del importe del pedido en sí.
    """)

    st.markdown("---")


    st.subheader("5. Correlation Heatmap")

    st.write("""
    Por último, un heatmap para ver cómo se relacionan entre sí las variables numéricas del dataset.
    """)

    fig, ax = plt.subplots(figsize=(4, 5))

    sns.heatmap(
        df.corr(numeric_only=True),
        cmap="coolwarm",
        annot=False,
        ax=ax
    )

    ax.set_title("Correlation Heatmap")

    st.pyplot(fig, use_container_width=False)

    st.info("""
    Hay alguna relación entre variables como ventas, descuentos o beneficios, pero ninguna se relaciona 
    fuerte con la variable objetivo. Esto tiene sentido: los retrasos no dependen de un solo factor, sino 
    de la combinación de varios, y por eso tiene sentido usar Machine Learning en vez de una regla simple.
    """)


# SECCIÓN MODELO DE MACHINE LEARNING
elif menu == "Machine Learning":

    st.title("🤖 Modelos de Machine Learning")

    st.write("""
    Una vez explorados y preparados los datos, entrené varios modelos de clasificación para predecir 
    el riesgo de retraso en los pedidos.

    La idea era comparar distintas opciones y quedarme con la que mejor funcionara.
    """)

    st.subheader("0. Preparación de los datos")

    st.write("""
    Antes de entrenar nada, tuve que dejar los datos listos para que los algoritmos pudieran usarlos.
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
    Probé varios algoritmos de clasificación para comparar cómo se les daba predecir los retrasos.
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

    fig, ax = plt.subplots(figsize=(4, 5))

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
    Random Forest fue el que mejor resultado dio de todos los modelos que probé, con una accuracy cercana al 76%.

    Tiene sentido, porque al combinar varios árboles de decisión el modelo puede captar mejor los patrones 
    detrás de los retrasos que otros algoritmos más simples.
    """)


# SECCIÓN RESULTADOS Y CONCLUSIONES
elif menu == "Resultados y conclusiones":

    st.title("📈 Resultados y conclusiones")

    st.write("""
    Después de comparar los distintos modelos, Random Forest fue el que mejor rendimiento dio y por eso 
    lo elegí como modelo final del proyecto.
    """)

    col1, col2 = st.columns(2)
    col1.metric("Modelo seleccionado", "Random Forest")
    col2.metric("Accuracy", "76.3%")

    st.markdown("---")

    st.subheader("Conclusiones")

    st.markdown("""
    - Los retrasos son una parte importante de los pedidos analizados.
    - Standard Class concentra el mayor volumen de pedidos y de retrasos.
    - LATAM y Europe son los mercados con más actividad logística.
    - No hay una sola variable que explique los retrasos por sí sola.
    - El riesgo de retraso depende de varios factores operativos combinados.
    """)

    st.markdown("---")

    st.subheader("💡 Valor del proyecto")

    st.write("""
    Un modelo así podría usarse para detectar pedidos con riesgo de retraso antes de que el problema 
    llegue a ocurrir.

    Esto ayudaría a priorizar recursos, hacer mejor seguimiento de los envíos y planificar mejor la 
    parte logística.
    """)

    st.markdown("---")

    st.success("""
    Con este proyecto quise mostrar cómo el análisis de datos y el Machine Learning pueden usarse para 
    anticipar riesgos logísticos y ayudar a tomar mejores decisiones dentro de la cadena de suministro.
    """)
