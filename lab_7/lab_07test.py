import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import time
import time

# 1. Загрузка данных
data = pd.read_csv('laptop_prices.csv')

# 2. Предобработка данных
# Кодируем категориальные признаки
columns_to_encode = ['Company', 'Product', 'TypeName', 'OS', 'Screen', 
                    'Touchscreen', 'IPSpanel', 'RetinaDisplay', 
                    'CPU_company', 'CPU_model', 'PrimaryStorageType', 
                    'SecondaryStorageType', 'GPU_company', 'GPU_model']

for column in columns_to_encode:
    data[column] = pd.factorize(data[column])[0]

# Выбираем только числовые признаки для PCA Анализ главных компонент
numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
X = data[numeric_cols]
y = data['TypeName']  # Используем TypeName как метки классов

# 3. Масштабирование данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Применение PCA
# Без масштабирования
pca_unscaled = PCA(n_components=2)
X_unscaled = pca_unscaled.fit_transform(X)

# С масштабированием
pca_scaled = PCA(n_components=2) #оставляем только 2 главные компоненты
X_scaled_pca = pca_scaled.fit_transform(X_scaled)

# 5. Визуализация весов первых компонент
# показывают вклад каждого исходного признака в первую главную компоненту
plt.figure(figsize=(18, 6))

# Гистограмма без нормализации
plt.subplot(1, 2, 1)
bars_unscaled = plt.bar(numeric_cols, pca_unscaled.components_[0])
plt.title('Веса первой компоненты PCA (без нормализации)\nОбъясненная дисперсия: {:.2f}%'.format(
    pca_unscaled.explained_variance_ratio_[0]*100))
plt.xticks(rotation=90)
plt.ylabel('Вес компоненты')
# Добавляем цветовую индикацию по величине весов
for bar in bars_unscaled:
    if bar.get_height() > 0:
        bar.set_color('blue')
    else:
        bar.set_color('red')

# Гистограмма после нормализации
plt.subplot(1, 2, 2)
bars_scaled = plt.bar(numeric_cols, pca_scaled.components_[0])
plt.title('Веса первой компоненты PCA (с нормализацией)\nОбъясненная дисперсия: {:.2f}%'.format(
    pca_scaled.explained_variance_ratio_[0]*100))
plt.xticks(rotation=90)
plt.ylabel('Вес компоненты')
# Цветовая индикация
for bar in bars_scaled:
    if bar.get_height() > 0:
        bar.set_color('blue')
    else:
        bar.set_color('red')

plt.tight_layout()
plt.show()

# 6. Визуализация распределения классов
# Точечные диаграммы показывают проекцию данных на первые две компоненты
plt.figure(figsize=(18, 8))

# Без масштабирования
plt.subplot(1, 2, 1)
scatter_unscaled = plt.scatter(X_unscaled[:, 0], X_unscaled[:, 1], 
                             c=y, cmap='tab20', alpha=0.7, 
                             edgecolor='k', s=50)
plt.title('PCA распределение классов (без нормализации)\nОбщая объясненная дисперсия: {:.2f}%'.format(
    sum(pca_unscaled.explained_variance_ratio_)*100))
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
cbar = plt.colorbar(scatter_unscaled)
cbar.set_label('Тип ноутбука (закодирован)')

# С масштабированием
plt.subplot(1, 2, 2)
scatter_scaled = plt.scatter(X_scaled_pca[:, 0], X_scaled_pca[:, 1], 
                           c=y, cmap='tab20', alpha=0.7, 
                           edgecolor='k', s=50)
plt.title('PCA распределение классов (с нормализацией)\nОбщая объясненная дисперсия: {:.2f}%'.format(
    sum(pca_scaled.explained_variance_ratio_)*100))
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
cbar = plt.colorbar(scatter_scaled)
cbar.set_label('Тип ноутбука (закодирован)')

plt.tight_layout()
plt.show()


X_svm = data[numeric_cols]  # Числовые признаки
y_svm = data['TypeName']    # Целевая переменная (тип ноутбука)

X_train, X_test, y_train, y_test = train_test_split(X_svm, y_svm, test_size=0.3, random_state=42)

# 2. Обучение SVM без масштабирования
start_time = time.time()
svm_unscaled = SVC(kernel='rbf', random_state=42)
svm_unscaled.fit(X_train, y_train)
unscaled_train_time = time.time() - start_time

# Предсказание и оценка
y_pred_unscaled = svm_unscaled.predict(X_test)
accuracy_unscaled = accuracy_score(y_test, y_pred_unscaled)

# 3. Обучение SVM с масштабированием
# Масштабируем данные 
X_train_scaled = scaler.transform(X_train)  # scaler уже был обучен ранее
X_test_scaled = scaler.transform(X_test)

start_time = time.time()
svm_scaled = SVC(kernel='rbf', random_state=42)
svm_scaled.fit(X_train_scaled, y_train)
scaled_train_time = time.time() - start_time

# Предсказание и оценка
y_pred_scaled = svm_scaled.predict(X_test_scaled)
accuracy_scaled = accuracy_score(y_test, y_pred_scaled)

# 4. Вывод результатов
print("\nРезультаты обучения SVM:")
print("----------------------------------------")
print("Без масштабирования:")
print(f"Точность: {accuracy_unscaled:.4f}")
print(f"Время обучения: {unscaled_train_time:.4f} секунд")

print("\nС масштабированием:")
print(f"Точность: {accuracy_scaled:.4f}")
print(f"Время обучения: {scaled_train_time:.4f} секунд")
print("----------------------------------------")


# 1. Определение оптимального числа компонент для 90% дисперсии
pca = PCA().fit(X_scaled)  # X_scaled из предыдущего кода

# Строим график кумулятивной дисперсии
plt.figure(figsize=(10, 6))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel('Количество компонент')
plt.ylabel('Объясненная дисперсия')
plt.title('Кумулятивная дисперсия от количества компонент')
plt.axhline(y=0.9, color='r', linestyle='--', label='90% дисперсии')
plt.grid(True)
plt.legend()
plt.show()

# Находим количество компонент для 90% дисперсии
n_components = np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.9) + 1
print(f"\nКоличество компонент для 90% дисперсии: {n_components}")

# 2. Применение PCA с выбранным числом компонент
pca_optimal = PCA(n_components=n_components)
X_pca = pca_optimal.fit_transform(X_scaled)

# 3. Разделение на train/test 
X_train_pca, X_test_pca, y_train, y_test = train_test_split(
    X_pca, y_svm, test_size=0.3, random_state=42)

# 4. Обучение SVM на PCA-признаках
start_time = time.time()
svm_pca = SVC(kernel='rbf', random_state=42)
svm_pca.fit(X_train_pca, y_train)
pca_train_time = time.time() - start_time

# 5. Оценка модели
y_pred_pca = svm_pca.predict(X_test_pca)
accuracy_pca = accuracy_score(y_test, y_pred_pca)

# 6. Вывод результатов  опорных векторов 
print("\nРезультаты SVM с PCA ({} компонент):".format(n_components))
print("----------------------------------------")
print(f"Точность: {accuracy_pca:.4f}")
print(f"Время обучения: {pca_train_time:.4f} секунд")
print("----------------------------------------")
























# Ключевые выводы
# Важность масштабирования:

# Без масштабирования PCA даст искаженные результаты

# Признаки с большим масштабом будут искусственно доминировать

# Интерпретация компонент:

# Веса компонент показывают вклад исходных признаков

# Первые компоненты содержат наибольшую информацию о данных

# Снижение размерности:

# Позволяет сократить число признаков, сохраняя основную информацию

# Ускоряет обучение моделей без существенной потери точности

# Визуализация:

# PCA позволяет визуализировать многомерные данные в 2D/3D

# Хорошо показывает кластерную структуру данных

# Оптимальное число компонент:

# Выбирается по кумулятивной дисперсии

# Компромисс между сокращением размерности и сохранением информации

