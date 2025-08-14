import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
import seaborn as sns
from sklearn.metrics import pairwise_distances

#Данные
data = pd.read_csv('marketing_campaign.csv', sep='\t')
print(data.head())

#наиболее важные параметры
selected_features = [
    'Year_Birth', 'Education', 'Marital_Status', 'Income', 
    'Kidhome', 'Teenhome', 'Recency',
    'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
    'MntSweetProducts', 'MntGoldProds',
    'NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases', 
    'NumStorePurchases', 'NumWebVisitsMonth'
]
X = data[selected_features].copy()

# Проверка на пропуски
print("Пропуски в данных:\n", X.isnull().sum())
# Заполнение пропусков в Income медианным значением
X['Income'] = X['Income'].fillna(X['Income'].median())

# Кодирование категориальных данных
le = LabelEncoder()
X['Education'] = le.fit_transform(X['Education'])
X['Marital_Status'] = le.fit_transform(X['Marital_Status'])

# Проверка после обработки
print("\nПропуски после обработки:\n", X.isnull().sum())

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# Метод локтя
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled_df)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Метод локтя')
plt.xlabel('Количество кластеров')
plt.ylabel('WCSS')
plt.show()

# оптимальное количество кластеров -5!
optimal_clusters = 4
kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42)
kmeans_clusters = kmeans.fit_predict(X_scaled_df)

# Выбираем два параметра для визуализации
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X['Income'], y=X['MntWines'], hue=kmeans_clusters, palette='viridis', s=100)
plt.title('Кластеризация K-means (Income vs MntWines)')
plt.xlabel('Годовой доход')
plt.ylabel('Потрачено на вино')
plt.show()

# Построение дендрограммы
linked = linkage(X_scaled_df[:100], method='ward')  # Ward метод минимизирует дисперсию внутри кластеров, кластеры в итоге одинакового размера 

plt.figure(figsize=(15, 7))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
plt.title('Дендрограмма')
plt.xlabel('Индекс клиента')
plt.ylabel('Расстояние')
plt.show()

# Иерархическая кластеризация с выбранным числом кластеров -4!
agg_clustering = AgglomerativeClustering(n_clusters=4, metric='euclidean', linkage='ward')
agg_clusters = agg_clustering.fit_predict(X_scaled_df)

# Визуализация иерархической кластеризации
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X['Income'], y=X['MntWines'], hue=agg_clusters, palette='viridis', s=100)
plt.title('Иерархическая кластеризация (Income vs MntWines)')
plt.xlabel('Годовой доход')
plt.ylabel('Потрачено на вино')
plt.show()


# Функция для расчета компактности кластеров (внутрикластерное расстояние)
def calculate_compactness(X, labels):
    compactness = 0
    for cluster in np.unique(labels):
        cluster_points = X[labels == cluster]
        if len(cluster_points) > 1:  # Для кластеров с более чем одной точкой
            distances = pairwise_distances(cluster_points)
            compactness += np.sum(distances) / (2 * len(cluster_points))
    return compactness

# Функция для расчета разделимости кластеров (межкластерное расстояние)
def calculate_separation(X, labels):
    separation = 0
    unique_clusters = np.unique(labels)
    n_clusters = len(unique_clusters)
    
    for i in range(n_clusters):
        for j in range(i+1, n_clusters):
            cluster_i = X[labels == unique_clusters[i]]
            cluster_j = X[labels == unique_clusters[j]]
            distances = pairwise_distances(cluster_i, cluster_j)
            separation += np.sum(distances)
    
    # Нормализация по количеству пар кластеров
    n_pairs = n_clusters * (n_clusters - 1) / 2
    return separation / n_pairs if n_pairs > 0 else 0

# Метрики для K-means
kmeans_silhouette = silhouette_score(X_scaled_df, kmeans_clusters)
kmeans_compactness = calculate_compactness(X_scaled_df, kmeans_clusters)
kmeans_separation = calculate_separation(X_scaled_df, kmeans_clusters)

# Метрики для иерархической кластеризации
agg_silhouette = silhouette_score(X_scaled_df, agg_clusters)
agg_compactness = calculate_compactness(X_scaled_df, agg_clusters)
agg_separation = calculate_separation(X_scaled_df, agg_clusters)

print("Оценка качества кластеризации:")
print("K-means:")
print(f"  Silhouette = {kmeans_silhouette:.3f} (чем ближе к 1, тем лучше)")
print(f"  Компактность = {kmeans_compactness:.3f} (чем меньше, тем лучше)")
print(f"  Разделимость = {kmeans_separation:.3f} (чем больше, тем лучше)")
print("\nИерархическая кластеризация:")
print(f"  Silhouette = {agg_silhouette:.3f} (чем ближе к 1, тем лучше)")
print(f"  Компактность = {agg_compactness:.3f} (чем меньше, тем лучше)")
print(f"  Разделимость = {agg_separation:.3f} (чем больше, тем лучше)")


customer_id = data['ID'].iloc[0]  
customer_index = data[data['ID'] == customer_id].index[0]

plt.figure(figsize=(10, 6))
scatter = sns.scatterplot(x=X['Income'], y=X['MntWines'], hue=kmeans_clusters, palette='viridis', s=100)
plt.scatter(x=X.loc[customer_index, 'Income'], y=X.loc[customer_index, 'MntWines'], 
            color='magenta', s=200, label=f'ID {customer_id}')
plt.title('K-means кластеризация с выделенным клиентом')
plt.xlabel('Годовой доход')
plt.ylabel('Потрачено на вино')
plt.legend()
plt.show()