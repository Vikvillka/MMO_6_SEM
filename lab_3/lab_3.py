import pandas as pd
import numpy as np

# =============================== Задание 1 ===============================
data= pd.read_csv("diabetes.csv")
print(data.head())

# =============================== Задание 2 ===============================
print(data.isnull().any())

# =============================== Задание 3 ===============================
# вектор меток У и матрицу признаков Х. 
Y = data['Outcome']
X = data.drop(columns=['Outcome'])
print(Y.head())
print(X.head())

# =============================== Задание 4 ===============================
from sklearn.model_selection import cross_val_score, train_test_split
# pазделяем на обучающую и тестовую выборки
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=17)

print("\nРазмеры выборок:")
print(f"X_train: {X_train.shape}, Y_train: {Y_train.shape}")
print(f"X_test: {X_test.shape}, Y_test: {Y_test.shape}")

# =============================== Задание 5 ===============================
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(random_state=17)
# обучение
tree.fit(X_train, Y_train)

print("Правильность на обучающем наборе: {:.3f}".format(tree.score(X_train, Y_train)))
print("Правильность на тестовом наборе: {:.3f}".format(tree.score(X_test, Y_test)))

# =============================== Задание 6 ===============================
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# предсказываем метки для тестовой выборки
Y_pred = tree.predict(X_test)

# точность модели
accuracy = accuracy_score(Y_test, Y_pred)
# матрица ошибок
conf_matrix = confusion_matrix(Y_test, Y_pred)
# метрики качества
# точность - насколько надежны положительные предсказания модели
precision = precision_score(Y_test, Y_pred)
# полнота - насколько хорошо модель находит все положительные примеры
recall = recall_score(Y_test, Y_pred)

print("\nТочность модели (Accuracy): {:.3f}".format(accuracy))
print("Матрица ошибок:\n", conf_matrix)
print("Точность (Precision): {:.3f}".format(precision))
print("Полнота (Recall): {:.3f}".format(recall))

# =============================== Задание 7 ===============================
from sklearn.model_selection import GridSearchCV

tree_params = {
    "max_depth": np.arange(1, 11), 
    "max_features": [0.5, 0.7, 1]
}

tree_grid = GridSearchCV(tree, tree_params, cv=5, n_jobs=-1)

tree_grid.fit(X_train, Y_train)

print("\nЛучший результат:", tree_grid.best_estimator_)
print("Лучшие параметры:", tree_grid.best_params_)

print("\nТочность модели (Accuracy): {:.3f}".format(accuracy))
print("Матрица ошибок:\n", conf_matrix)
print("Точность (Precision): {:.3f}".format(precision))
print("Полнота (Recall): {:.3f}".format(recall))

# =============================== Задание 5 (KNN) ===============================
from sklearn.neighbors import KNeighborsClassifier

# Обучение модели KNN
knn = KNeighborsClassifier()
knn.fit(X_train, Y_train)

# Оценка точности
Y_pred_knn = knn.predict(X_test)
accuracy_knn = accuracy_score(Y_test, Y_pred_knn)
conf_matrix_knn = confusion_matrix(Y_test, Y_pred_knn)
precision_knn = precision_score(Y_test, Y_pred_knn)
recall_knn = recall_score(Y_test, Y_pred_knn)

# Вывод результатов KNN
print("\nРезультаты KNN:")
print("Точность (Accuracy): {:.3f}".format(accuracy_knn))
print("Матрица ошибок:\n", conf_matrix_knn)
print("Точность (Precision): {:.3f}".format(precision_knn))
print("Полнота (Recall): {:.3f}".format(recall_knn))

# =============================== Задание 6 (KNN) ===============================
knn_params = {"n_neighbors": range(5, 30, 5)} 

knn_grid = GridSearchCV(knn, knn_params, cv=5)
knn_grid.fit(X_train, Y_train)

print("\nЛучший результат:", knn_grid.best_estimator_)
print("Лучшие параметры KNN:", knn_grid.best_params_)

best_knn = knn_grid.best_estimator_
Y_pred_best_knn = best_knn.predict(X_test)

accuracy_best_knn = accuracy_score(Y_test, Y_pred_best_knn)
conf_matrix_best_knn = confusion_matrix(Y_test, Y_pred_best_knn)
precision_best_knn = precision_score(Y_test, Y_pred_best_knn)
recall_best_knn = recall_score(Y_test, Y_pred_best_knn)

print("\nРезультаты после улучшения KNN:")
print("Точность (Accuracy): {:.3f}".format(accuracy_best_knn))
print("Матрица ошибок:\n", conf_matrix_best_knn)
print("Точность (Precision): {:.3f}".format(precision_best_knn))
print("Полнота (Recall): {:.3f}".format(recall_best_knn))

# =============================== Задание 7 (Случайный лес) ===============================
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(random_state=17)
rf.fit(X_train, Y_train)

Y_pred_rf = rf.predict(X_test)
accuracy_rf = accuracy_score(Y_test, Y_pred_rf)
conf_matrix_rf = confusion_matrix(Y_test, Y_pred_rf)
precision_rf = precision_score(Y_test, Y_pred_rf)
recall_rf = recall_score(Y_test, Y_pred_rf)

print("\nРезультаты случайного леса:")
print("Точность (Accuracy): {:.3f}".format(accuracy_rf))
print("Матрица ошибок:\n", conf_matrix_rf)
print("Точность (Precision): {:.3f}".format(precision_rf))
print("Полнота (Recall): {:.3f}".format(recall_rf))

# =============================== Задание 8 (Случайный лес) ===============================
rf_params = {
    'n_estimators': [10, 50, 100, 200],
    'max_depth': np.arange(1, 11),
}

rf_grid = GridSearchCV(rf, rf_params, cv=5)
rf_grid.fit(X_train, Y_train)

print("\nЛучший результат:", rf_grid.best_estimator_)
print("Лучшие параметры случайного леса:", rf_grid.best_params_)

best_rf = rf_grid.best_estimator_
Y_pred_best_rf = best_rf.predict(X_test)

accuracy_best_rf = accuracy_score(Y_test, Y_pred_best_rf)
conf_matrix_best_rf = confusion_matrix(Y_test, Y_pred_best_rf)
precision_best_rf = precision_score(Y_test, Y_pred_best_rf)
recall_best_rf = recall_score(Y_test, Y_pred_best_rf)

print("\nРезультаты после улучшения случайного леса:")
print("Точность (Accuracy): {:.3f}".format(accuracy_best_rf))
print("Матрица ошибок:\n", conf_matrix_best_rf)
print("Точность (Precision): {:.3f}".format(precision_best_rf))
print("Полнота (Recall): {:.3f}".format(recall_best_rf))
