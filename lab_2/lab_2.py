import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

data = pd.read_csv('cars.csv')
print(data.head())

zero_counts = data.isnull().sum()
print("\nПропущенные значения в столбце:")
print(zero_counts)

cols = data.columns[:]
colours = ['#eeeeee', '#ff0000']
plt.figure(figsize=(10, 6))
sns.heatmap(data[cols].isnull(), cmap=sns.color_palette(colours))
plt.title("Пропущенные значения")
plt.show()

# удаляем столбец с наибольшим количеством пропусков
data = data.drop(columns=['gear'])

# заменяем все значения в столбце hp на средние
mean_hp = data['hp'].mean()
data['hp'] = data['hp'].fillna(mean_hp)
print("Нулевые значения столбца hp:")
print(data['hp'].isnull().sum())

#удаляем все строки с пропусками в model
data = data.dropna(subset=['model'])

plt.figure(figsize=(10, 6))
sns.heatmap(data.isnull(), cmap=sns.color_palette(colours), cbar=False)
plt.title("Пропущенные значения")
plt.show()

# ищем аномальные выбросы
numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns

plt.figure(figsize=(10, 6))
data[numeric_columns].boxplot()
plt.title('Усатые ящики')
plt.ylabel('Значения')
plt.show()

# удаление выбросов из всех числовых колонок
for column in numeric_columns:
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1 # размах между квартилями 
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # удаление выбросов
    data = data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
    
    remaining_outliers = ((data[column] < lower_bound) | (data[column] > upper_bound)).sum()
    print(f"{column} remaining outliers: {remaining_outliers}")
    
plt.figure(figsize=(10, 6))
data[numeric_columns].boxplot()
plt.title('Проверка усатых ящиков')
plt.ylabel('Значения')
plt.show()

columns_to_encode = ['model', 'make', 'fuel', 'offerType']

for column in columns_to_encode:
    # получаем уникальные значения чисел для замены строковых значений
    unique_values = data[column].unique()
    print(f"{column}: {unique_values}")
    codes, unique_categories = pd.factorize(data[column])
    # for idx, category in enumerate(unique_categories):
    #     print(f"{idx}: {category}")
    data[column] = codes
    
    
# minmax-нормализация
min_max_scaler = MinMaxScaler()

data[numeric_columns] = min_max_scaler.fit_transform(data[numeric_columns])

data.to_csv('normalized_dataset.csv', index=False)

print(data[numeric_columns].describe())

df = pd.read_csv('normalized_dataset.csv')
print(df.head())