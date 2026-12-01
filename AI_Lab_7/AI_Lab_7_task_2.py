import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin, silhouette_score

# Завантаження вбудованого набору даних Iris (150 зразків, 4 ознаки, 3 класи)
iris = load_iris()
X = iris['data']    # Матриця ознак (довжина/ширина чашолистка та пелюстки)
y = iris['target']  # Вектор істинних міток класів (0 - Setosa, 1 - Versicolour, 2 - Virginica)

# --- 1. Базова кластеризація KMeans з кількістю кластерів 5 (як у прикладі) ---
# Ініціалізація моделі KMeans для 5 кластерів з алгоритмом k-means++
kmeans = KMeans(n_clusters=5, init='k-means++', n_init=10, max_iter=300, tol=0.0001, random_state=42)

# Навчання моделі на матриці ознак X
kmeans.fit(X)

# Прогнозування індексів кластерів для кожної точки набору даних
y_kmeans = kmeans.predict(X)

# Створення полотна для 4 графіків порівняння методів
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Візуалізація результату для 5 кластерів (за першими двома ознаками: довжина та ширина чашолистка)
axs[0, 0].scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')
centers = kmeans.cluster_centers_
# Нанесення центроїдів кластерів на графік у вигляді напівпрозорих чорних кіл
axs[0, 0].scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5)
axs[0, 0].set_title('KMeans (n_clusters=5)')
axs[0, 0].set_xlabel('Довжина чашолистка (см)')
axs[0, 0].set_ylabel('Ширина чашолистка (см)')


# --- 2. Власна реалізація алгоритму k-середніх (метод Ллойда) ---
# Визначення функції пошуку кластерів із заданою кількістю груп та зерном випадковості
def find_clusters(X, n_clusters, rseed=2):
    # Ініціалізація генератора псевдовипадкових чисел для відтворюваності результатів
    rng = np.random.RandomState(rseed)
    # Випадковий вибір початкових індексів точок для центроїдів без повторень
    i = rng.permutation(X.shape[0])[:n_clusters]
    centers = X[i]

    while True:
        # Призначення кожній точці індексу найближчого до неї центроїда (за евклідовою відстанню)
        labels = pairwise_distances_argmin(X, centers)

        # Обчислення нових координат центроїдів як середнього арифметичного точок кожного кластера
        new_centers = np.array([X[labels == j].mean(0) for j in range(n_clusters)])

        # Перевірка умови збіжності: якщо центроїди перестали змінюватися, виходимо з циклу
        if np.all(centers == new_centers):
            break
        centers = new_centers

    return centers, labels


# Запуск власної реалізації для 3 кластерів із rseed=2
centers_2, labels_2 = find_clusters(X, 3, rseed=2)
# Відображення отриманих 3 кластерів та їхніх центрів на другому підграфіку
axs[0, 1].scatter(X[:, 0], X[:, 1], c=labels_2, s=50, cmap='viridis')
axs[0, 1].scatter(centers_2[:, 0], centers_2[:, 1], c='black', s=200, alpha=0.5)
axs[0, 1].set_title('Власна функція find_clusters (rseed=2)')
axs[0, 1].set_xlabel('Довжина чашолистка (см)')

# Запуск власної реалізації для 3 кластерів із іншим початковим наближенням (rseed=0)
centers_0, labels_0 = find_clusters(X, 3, rseed=0)
# Відображення результатів кластеризації при rseed=0 на третьому підграфіку
axs[1, 0].scatter(X[:, 0], X[:, 1], c=labels_0, s=50, cmap='viridis')
axs[1, 0].scatter(centers_0[:, 0], centers_0[:, 1], c='black', s=200, alpha=0.5)
axs[1, 0].set_title('Власна функція find_clusters (rseed=0)')
axs[1, 0].set_xlabel('Довжина чашолистка (см)')
axs[1, 0].set_ylabel('Ширина чашолистка (см)')

# --- 3. Оптимальна кластеризація бібліотечним KMeans для 3 кластерів ---
# Створення моделі KMeans на 3 кластери (відповідно до кількості реальних видів ірису) та передбачення міток
kmeans_3 = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=0)
labels_sk = kmeans_3.fit_predict(X)
centers_sk = kmeans_3.cluster_centers_

# Відображення фінальної кластеризації на четвертому підграфіку
axs[1, 1].scatter(X[:, 0], X[:, 1], c=labels_sk, s=50, cmap='viridis')
axs[1, 1].scatter(centers_sk[:, 0], centers_sk[:, 1], c='black', s=200, alpha=0.5)
axs[1, 1].set_title('KMeans sklearn (n_clusters=3, k-means++)')
axs[1, 1].set_xlabel('Довжина чашолистка (см)')

plt.tight_layout()
plt.show()

# Виведення оцінки якості (коефіцієнта силуету) у консоль для аналізу
print(f"Silhouette Score (n_clusters=5): {silhouette_score(X, y_kmeans):.4f}")
print(f"Silhouette Score (find_clusters, rseed=2): {silhouette_score(X, labels_2):.4f}")
print(f"Silhouette Score (find_clusters, rseed=0): {silhouette_score(X, labels_0):.4f}")
print(f"Silhouette Score (sklearn KMeans, n_clusters=3): {silhouette_score(X, labels_sk):.4f}")