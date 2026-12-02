import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
# Alexandro Aguilar NC 0007
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Simulamos datos de 12 clientes de una tienda en línea
datos_ecommerce = {
    "Cliente_ID": [f"C-{i:03d}" for i in range(1, 13)],
    "Gasto_Mensual": [150, 180, 200, 1200, 1350, 1500, 500, 550, 600, 1400, 170, 520],
    "Frecuencia_Pedidos": [1, 2, 1, 12, 14, 15, 5, 6, 5, 13, 2, 6],
    "Categoria_Favorita": ["Accesorios", "Hogar", "Accesorios","Laptops", "Smartphones", "Audio Pro","Ropa", "Calzado", "Deportes","Laptops", "Hogar", "Ropa"]
}

df = pd.DataFrame(datos_ecommerce)
df.to_csv("datos/compras_clientes.csv", index=False)
print("--- DATOS ORIGINALES DE CLIENTES 0007 ---")
print(df.head(6))
# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Gasto_Mensual", "Frecuencia_Pedidos"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# Definimos 3 grupos (clusters) de clientes
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada cliente a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CLIENTES AGRUPADOS POR EL MODELO 0007 ---")
print(df[["Cliente_ID", "Gasto_Mensual", "Frecuencia_Pedidos", "Segmento"]])
# Diccionario de recomendaciones estratégicas por segmento detectado
catalogo_recomendaciones = {
    0: "Ofertas Flash y Envíos Gratis en Accesorios Económicos",
    1: "Membresía VIP, Preventa de Smartphones y Laptops de Gama Alta",
    2: "Descuentos 2x1 en Moda, Calzado y Artículos Deportivos"
}

# Mapeamos la recomendación según el segmento asignado
df["Producto_Recomendado"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN ACTIVO 0007 ---")
for _, fila in df.iterrows():
    print(f"Cliente {fila['Cliente_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Producto_Recomendado']}")
    plt.figure(figsize=(9, 6))

plt.close("all")

fig, ax = plt.subplots(figsize=(11, 6))
sns.scatterplot(
    data=df,
    x="Frecuencia_Pedidos",
    y="Gasto_Mensual",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Clientes para Recomendación de Productos 0007", fontsize=12)
plt.xlabel("Frecuencia de Compra (Pedidos al mes)", fontsize=11)
plt.ylabel("Gasto Mensual ($ USD)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Alexandro Aguilar NC 0007")


