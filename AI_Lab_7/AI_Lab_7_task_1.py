import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn import metrics

# Завантаження вхідних даних із файлу
X = np.loadtxt('data_clustering.txt', delimiter=',')

# Задаємо кількість кластерів
num_clusters = 5

# 1. Візуалізація вхідних даних (перший графік для звіту)
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
plt.title('Вхідні дані')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())
plt.show()

# Створення об'єкту KMeans з ініціалізацією k-means++
kmeans = KMeans(init='k-means++', n_clusters=num_clusters, n_init=10, random_state=42)

# Навчання моделі кластеризації KMeans
kmeans.fit(X)

# Оцінка якості кластеризації (метрика силуету)
silhouette_avg = metrics.silhouette_score(X, kmeans.labels_)
print(f"Коефіцієнт силуету (Silhouette Score) для {num_clusters} кластерів: {silhouette_avg:.4f}")
print("Координати центрів кластерів:\n", kmeans.cluster_centers_)

# Визначення кроку сітки для візуалізації областей
step_size = 0.01

# Створення координатної сітки
x_vals, y_vals = np.meshgrid(np.arange(x_min, x_max, step_size),
                             np.arange(y_min, y_max, step_size))

# Передбачення міток кластерів для всіх точок сітки
output = kmeans.predict(np.c_[x_vals.ravel(), y_vals.ravel()])

# 2. Графічне відображення областей та центрів кластерів (другий графік для звіту)
output = output.reshape(x_vals.shape)
plt.figure(figsize=(8, 6))
plt.clf()
plt.imshow(output, interpolation='nearest',
           extent=(x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()),
           cmap=plt.cm.Paired,
           aspect='auto',
           origin='lower')

# Відображення вхідних точок поверх кольорових областей
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)

# Відображення центрів кластерів
cluster_centers = kmeans.cluster_centers_
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1],
            marker='o', s=210, linewidths=4, color='black',
            zorder=12, facecolors='black')

plt.title('Межі кластерів (k-means)')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())
plt.show()