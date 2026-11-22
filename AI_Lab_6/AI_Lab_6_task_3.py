import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

data = [
    ("D1", "Sunny", "High", "Weak", "No"),
    ("D2", "Sunny", "High", "Strong", "No"),
    ("D3", "Overcast", "High", "Weak", "Yes"),
    ("D4", "Rain", "High", "Weak", "Yes"),
    ("D5", "Rain", "Normal", "Weak", "Yes"),
    ("D6", "Rain", "Normal", "Strong", "No"),
    ("D7", "Overcast", "Normal", "Strong", "Yes"),
    ("D8", "Sunny", "High", "Weak", "No"),
    ("D9", "Sunny", "Normal", "Weak", "Yes"),
    ("D10", "Rain", "Normal", "Weak", "Yes"),
    ("D11", "Sunny", "Normal", "Strong", "Yes"),
    ("D12", "Overcast", "High", "Strong", "Yes"),
    ("D13", "Overcast", "Normal", "Weak", "Yes"),
    ("D14", "Rain", "High", "Strong", "No"),
]

df = pd.DataFrame(data, columns=["Day", "Outlook", "Humidity", "Wind", "Play"])

target = {"Outlook": "Overcast", "Humidity": "High", "Wind": "Weak"}

# Прямий розрахунок за теоремою Байєса
yes_df = df[df["Play"] == "Yes"]
no_df = df[df["Play"] == "No"]

p_yes = len(yes_df) / len(df)
p_no = len(no_df) / len(df)

raw_yes = (
    (len(yes_df[yes_df["Outlook"] == target["Outlook"]]) / len(yes_df))
    * (len(yes_df[yes_df["Humidity"] == target["Humidity"]]) / len(yes_df))
    * (len(yes_df[yes_df["Wind"] == target["Wind"]]) / len(yes_df))
    * p_yes
)

raw_no = (
    (len(no_df[no_df["Outlook"] == target["Outlook"]]) / len(no_df))
    * (len(no_df[no_df["Humidity"] == target["Humidity"]]) / len(no_df))
    * (len(no_df[no_df["Wind"] == target["Wind"]]) / len(no_df))
    * p_no
)

prob_yes = raw_yes / (raw_yes + raw_no)
prob_no = raw_no / (raw_yes + raw_no)

print("=== Прямий розрахунок за теоремою Байєса ===")
print(f"Чисельник P(Yes | X): {raw_yes:.6f}")
print(f"Чисельник P(No | X):  {raw_no:.6f}")
print(f"Ймовірність Yes: {prob_yes:.4f} ({prob_yes * 100:.2f}%)")
print(f"Ймовірність No:  {prob_no:.4f} ({prob_no * 100:.2f}%)")

# Перевірка через scikit-learn (CategoricalNB зі згладжуванням Лапласа)
X = df[["Outlook", "Humidity", "Wind"]]
y = df["Play"]

encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

model = CategoricalNB(alpha=1.0)
model.fit(X_encoded, y)

sample_encoded = encoder.transform(pd.DataFrame([target]))
prediction = model.predict(sample_encoded)[0]
probs = model.predict_proba(sample_encoded)[0]

print("\n=== Scikit-learn CategoricalNB (alpha=1.0) ===")
print(f"Ймовірності [No, Yes]: [{probs[0]:.4f}, {probs[1]:.4f}]")
print(f"Прогноз моделі: {prediction}")