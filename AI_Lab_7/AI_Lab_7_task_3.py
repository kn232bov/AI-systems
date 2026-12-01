import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth

# Завантаження вхідних двовимірних даних із файлу
X = np.loadtxt('data_clustering.txt', delimiter=',')

# Оцінка ширини вікна (bandwidth) для набору даних X
# Параметр quantile=0.1 визначає частку найближчих сусідів для розрахунку радіуса вікна
bandwidth_X = estimate_bandwidth(X, quantile=0.1, n_samples=len(X))

# Ініціалізація та навчання моделі кластеризації методом зсуву середнього (Mean Shift)
# bin_seeding=True прискорює алгоритм за рахунок дискретизації початкових точок
meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)

# Витягування координат знайдених центрів кластерів (піків щільності)
cluster_centers = meanshift_model.cluster_centers_
print('\nCenters of clusters:\n', cluster_centers)

# Отримання міток кластерів для кожної точки та підрахунок загальної кількості кластерів
labels = meanshift_model.labels_
num_clusters = len(np.unique(labels))
print("\nNumber of clusters in input data =", num_clusters)

# Візуалізація точок даних та знайдених центрів кластерів
plt.figure(figsize=(8, 6))

# Набір маркерів для візуального розрізнення точок різних кластерів
markers = 'o*xvs'

# Цикл по кожному знайденому кластеру для відображення його точок та центру
for i, marker in zip(range(num_clusters), markers):
    # Відображення на графіку всіх точок, що належать поточному кластеру i
    plt.scatter(X[labels == i, 0], X[labels == i, 1], marker=marker, color='black')

    # Відображення центру поточного кластера у вигляді великого кола
    cluster_center = cluster_centers[i]
    plt.plot(cluster_center[0], cluster_center[1], marker='o',
             markerfacecolor='black', markeredgecolor='black',
             markersize=15)

plt.title('Кластери (Mean Shift)')
plt.show()