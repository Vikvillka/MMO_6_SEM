import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)

data = pd.read_csv('diabetes.csv')
print(data.head())

# Определение признаков и целевой переменной
feature_cols = ['Pregnancies','Glucose','BloodPressure','Insulin', 'Insulin', 'BMI','DiabetesPedigreeFunction', 'Age']
x = data[feature_cols]
y = data.Outcome

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=17)
print()

# Обучение модели логистической регрессии с C=1, C=100, C=0.01
def evaluate_model(C):
    model = LogisticRegression(C=C, solver='lbfgs', max_iter=1000)
    model.fit(x_train, y_train)
    train_accuracy = model.score(x_train, y_train)
    test_accuracy = model.score(x_test, y_test)
    print(f"Точность при C={C}:")
    print("Обучающий набор: {:.5f}".format(train_accuracy))
    print("Тестовый набор: {:.5f}".format(test_accuracy))
    print()

evaluate_model(C=1)
evaluate_model(C=100)
evaluate_model(C=0.01)

# Добавление L2-регуляризации
model_l2 = LogisticRegression(penalty='l2', C=1, solver='lbfgs', max_iter=1000)
model_l2.fit(x_train, y_train)

# Рассчет метрик качества
y_pred = model_l2.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=1) 
recall = recall_score(y_test, y_pred, zero_division=1)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\nМетрики качества для L2-регуляризации:")
print(f"Accuracy: {accuracy:.5f}")
print(f"Precision: {precision:.5f}")
print(f"Recall: {recall:.5f}")
print("Матрица Ошибок (Прогноз x Реальность):")
print(conf_matrix)

# Обучение модели SVC с подбором параметров
model_SVC = SVC()

# Определение параметров для GridSearchCV
SVC_params = {"C": [0.1, 1, 10], "gamma": [0.2, 0.6, 1]}
SVC_grid = GridSearchCV(model_SVC, SVC_params, cv=5, n_jobs=-1)

SVC_grid.fit(x_train, y_train)

# Вывод наилучших параметров и их точности
print("Лучшие параметры:", SVC_grid.best_params_)
print("Лучший score:", SVC_grid.best_score_)

# Оценка модели на тестовых данных с лучшими параметрами
best_model = SVC_grid.best_estimator_
train_accuracy = best_model.score(x_train, y_train)
test_accuracy = best_model.score(x_test, y_test)

print("Точность на обучающем наборе: {:.5f}".format(train_accuracy))
print("Точность на тестовом наборе: {:.5f}".format(test_accuracy))

# Рассчет метрик качества
y_pred = best_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=1)
recall = recall_score(y_test, y_pred, zero_division=1)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\nМетрики качества для модели SVC:")
print(f"Accuracy: {accuracy:.5f}")
print(f"Precision: {precision:.5f}")
print(f"Recall: {recall:.5f}")
print (f"Матрица ошибок:\n {conf_matrix}")

# Обучение модели дерева решений
tree_model = DecisionTreeClassifier(random_state=17)
tree_model.fit(x_train, y_train)

# Рассчет точности для дерева решений
train_accuracy_tree = tree_model.score(x_train, y_train)
test_accuracy_tree = tree_model.score(x_test, y_test)

print("Точность дерева решений на обучающем наборе: {:.5f}".format(train_accuracy_tree))
print("Точность дерева решений на тестовом наборе: {:.5f}".format(test_accuracy_tree))

# Обучение модели K-ближ соседей
knn_model = KNeighborsClassifier()
knn_model.fit(x_train, y_train)

# Рассчет точности для K-Bлижайших соседей
train_accuracy_knn = knn_model.score(x_train, y_train)
test_accuracy_knn = knn_model.score(x_test, y_test)

print("Точность K-ближайших соседей на обучающем наборе: {:.2f}".format(train_accuracy_knn))
print("Точность K-ближайших соседей на тестовом наборе: {:.2f}".format(test_accuracy_knn))

# Построение ROC-кривых
plt.figure(figsize=(10, 8))

# Логистическая регрессия
RocCurveDisplay.from_estimator(model_l2, x_test, y_test, ax=plt.gca(), name='Логистическая регрессия')

# Метод опорных векторов
RocCurveDisplay.from_estimator(best_model, x_test, y_test, ax=plt.gca(), name='Метод опорных векторов')

# Дерево решений
RocCurveDisplay.from_estimator(tree_model, x_test, y_test, ax=plt.gca(), name='Дерево решений')

# K-ближайшие соседи
RocCurveDisplay.from_estimator(knn_model, x_test, y_test, ax=plt.gca(), name='K-ближайшие соседи')

# Настройки графика
plt.plot([0, 1], [0, 1], linestyle=':', color='gray')  # Линия случайного 
plt.title('ROC-кривые для моделей')
plt.xlabel('100-Специфичность')
plt.ylabel('Чувствительность')
plt.legend()
plt.grid()
plt.show()

