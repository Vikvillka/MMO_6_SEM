import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = pd.read_csv('laptop_prices.csv')
print(data.head())
plt.figure(figsize=(15, 8))

columns_to_encode = ['Company', 'Product', 'TypeName', 'OS', 'Screen', 'Touchscreen', 'IPSpanel', 'RetinaDisplay', 'CPU_company', 'CPU_model', 'PrimaryStorageType', 'SecondaryStorageType', 'GPU_company', 'GPU_model']

with open('output.txt', 'w', encoding='utf-8') as file:
    for column in columns_to_encode:
        unique_values = data[column].unique()
        file.write(f"{column}: {unique_values}\n") 

        codes, unique_categories = pd.factorize(data[column])
        for idx, category in enumerate(unique_categories):
            file.write(f"{idx}: {category}\n")
            
        data[column] = codes
  
correlation_matrix = data.corr(numeric_only=True)

sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Матрица корреляций")
plt.show()

#Диаграмма рассеивания
g = sns.PairGrid(data, height=1.8, aspect=1)  
g.map_diag(sns.histplot)
g.map_offdiag(sns.scatterplot)

g.fig.set_size_inches(16, 16)
for ax in g.axes[-1, :]:
    ax.set_xlabel(ax.get_xlabel(), rotation=45, ha='right', fontsize=8)

for ax in g.axes[:, 0]:
    ax.set_ylabel(ax.get_ylabel(), rotation=0, ha='right', fontsize=8)

for axes in g.axes.flatten():
    axes.tick_params(labelsize=6)

plt.tight_layout()
plt.show()

# ====== 1. Простая линейная регрессия ======

X = data['Ram'].values.reshape(-1, 1)   
y = data['Price_euros'].values.reshape(-1, 1)  

reg = LinearRegression()
reg.fit(X, y)

# Y = b0 + b1*X
b0 = reg.intercept_[0]
b1 = reg.coef_[0][0]

print("Коэффициент наклона (b1):", b1)
print("Свободный член (b0):", b0)
print("Модель линейной регрессии: Y = {:.5} + {:.5} *Ram".format(b0, b1))

#начальный уровень цены 276. при увеличении ram на 1 условную еденицу, стоимость увеличиться на 101

y_pred = reg.predict(X)

plt.figure(figsize=(8, 6))
plt.scatter(X, y, color='blue', label='Фактические данные', alpha=0.5)
plt.plot(X, y_pred, color='red', linewidth=2, label='Модель линейной регрессии')
plt.xlabel("Ram")
plt.ylabel("Price")
plt.title("Линейная регрессия: Ram → Price")
plt.legend()
plt.grid(True)
plt.show()

r2 = r2_score(y, y_pred)
print("R² (коэффициент детерминации):", r2)

# ====== 2. Множественная линейная регрессия ======
X_multi = data[['Ram', 'Screen', 'ScreenW', 'ScreenH', 'CPU_freq']]
y = data['Price_euros']

reg_multi = LinearRegression()
reg_multi.fit(X_multi, y)

y_pred_multi = reg_multi.predict(X_multi)
r2_multi = r2_score(y, y_pred_multi)

print("\nМножественная модель:")
print("Коэффициенты: ", reg_multi.coef_)
print("Свободный член: ", reg_multi.intercept_)
print("R² множественной модели:", round(r2_multi, 4))

print("\n Вывод:")
if r2_multi > r2:
    print(f"Множественная модель лучше описывает зависимость цены, так как Rm² = {round(r2_multi, 4)} больше, чем у простой модели Rs² = {round(r2, 4)}.")
else:
    print(f"Простая модель лучше описывает зависимость цены, так как Rs² = {round(r2, 4)} больше, чем у множественной модели Rm² = {round(r2_multi, 4)}.")
    
