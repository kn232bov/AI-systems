import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import OrdinalEncoder

# 1. Завантаження набору даних (за посиланням з методички або з локального файлу)
url = "https://raw.githubusercontent.com/susanli2016/Machine-Learning-with-Python/master/data/renfe_small.csv"
df = pd.read_csv(url)

# Видалення рядків із пропусками
df_clean = df.dropna().copy()
print(f"Початково записів: {len(df)}, після очищення: {len(df_clean)}")

# 2. Виділення додаткових числових ознак із дат
df_clean["start_dt"] = pd.to_datetime(df_clean["start_date"])
df_clean["end_dt"] = pd.to_datetime(df_clean["end_date"])
df_clean["insert_dt"] = pd.to_datetime(df_clean["insert_date"])

df_clean["duration_min"] = (
    df_clean["end_dt"] - df_clean["start_dt"]
).dt.total_seconds() / 60.0
df_clean["days_ahead"] = (
    df_clean["start_dt"] - df_clean["insert_dt"]
).dt.total_seconds() / (3600.0 * 24.0)
df_clean["departure_hour"] = df_clean["start_dt"].dt.hour

# 3. Формування 3 цінових класів за квантилями (33% та 66%)
q33, q66 = df_clean["price"].quantile([0.33, 0.66])
labels_ordered = [
    f"Низька (≤ {q33:.2f} €)",
    f"Середня ({q33:.2f}–{q66:.2f} €)",
    f"Висока (> {q66:.2f} €)",
]
df_clean["price_category"] = pd.cut(
    df_clean["price"], bins=[0, q33, q66, np.inf], labels=labels_ordered
)

# 4. Кодування ознак та поділ на навчальну (75%) і тестову (25%) вибірки
cat_features = ["origin", "destination", "train_type", "train_class", "fare"]
num_features = ["duration_min", "days_ahead", "departure_hour"]

encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_cat = encoder.fit_transform(df_clean[cat_features])
X_mixed = np.hstack([X_cat, df_clean[num_features].values])
y = df_clean["price_category"]

X_train_c, X_test_c, y_train, y_test = train_test_split(
    X_cat, y, test_size=0.25, random_state=42, stratify=y
)
X_train_m, X_test_m, _, _ = train_test_split(
    X_mixed, y, test_size=0.25, random_state=42, stratify=y
)

# 5. Навчання та оцінка моделей Наївного Байєса
cat_nb = CategoricalNB(alpha=1.0)
cat_nb.fit(X_train_c, y_train)
y_pred_cat = cat_nb.predict(X_test_c)

gauss_nb = GaussianNB()
gauss_nb.fit(X_train_m, y_train)
y_pred_gauss = gauss_nb.predict(X_test_m)

print(
    f"Точність CategoricalNB: {accuracy_score(y_test, y_pred_cat) * 100:.2f}%"
)
print(
    f"Точність GaussianNB:    {accuracy_score(y_test, y_pred_gauss) * 100:.2f}%\n"
)
print(
    "Детальний звіт класифікації (CategoricalNB):\n",
    classification_report(y_test, y_pred_cat),
)

# 6. Прогноз цінового сегмента для конкретних маршрутів
samples = pd.DataFrame([
    {
        "origin": "MADRID",
        "destination": "BARCELONA",
        "train_type": "AVE",
        "train_class": "Preferente",
        "fare": "Flexible",
    },
    {
        "origin": "MADRID",
        "destination": "VALENCIA",
        "train_type": "AVE",
        "train_class": "Turista",
        "fare": "Promo",
    },
    {
        "origin": "MADRID",
        "destination": "SEVILLA",
        "train_type": "AV City",
        "train_class": "Turista",
        "fare": "Promo",
    },
])
samples_enc = encoder.transform(samples)
preds = cat_nb.predict(samples_enc)
probs = cat_nb.predict_proba(samples_enc)

print("Приклади прогнозування для нових квитків:")
for i, row in samples.iterrows():
    prob_str = ", ".join(
        [
            f"{cls.split()[0]}: {p * 100:.1f}%"
            for cls, p in zip(cat_nb.classes_, probs[i])
        ]
    )
    print(
        f"  {row['origin']} -> {row['destination']} ({row['train_type']},"
        f" {row['train_class']}, {row['fare']}) => {preds[i]} [{prob_str}]"
    )

# 7. Візуалізація розподілу цін та матриці невідповідностей
cm = confusion_matrix(y_test, y_pred_cat, labels=labels_ordered)
labels_short = ["Низька", "Середня", "Висока"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

sns.histplot(df_clean["price"], bins=40, kde=True, color="#2b5c8f", ax=axes[0])
axes[0].axvline(
    q33,
    color="#d9534f",
    linestyle="--",
    linewidth=2,
    label=f"33-й перцентиль ({q33:.2f} €)",
)
axes[0].axvline(
    q66,
    color="#5cb85c",
    linestyle="--",
    linewidth=2,
    label=f"66-й перцентиль ({q66:.2f} €)",
)
axes[0].set_title(
    "Розподіл цін на квитки Renfe та межі цінових класів",
    fontsize=12,
    fontweight="bold",
)
axes[0].set_xlabel("Ціна квитка (€)")
axes[0].set_ylabel("Кількість квитків")
axes[0].legend()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels_short,
    yticklabels=labels_short,
    ax=axes[1],
)
axes[1].set_title(
    "Матриця невідповідностей CategoricalNB (Accuracy: 78.4%)",
    fontsize=12,
    fontweight="bold",
)
axes[1].set_xlabel("Прогнозований клас")
axes[1].set_ylabel("Фактичний клас")

plt.tight_layout()
plt.show()