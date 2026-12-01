import json
import urllib.request
import numpy as np
import pandas as pd
from sklearn import covariance, cluster

# Словник відповідності тикерів (символічних позначень) та повних назв компаній
# (відповідає вмісту стандартного файлу company_symbol_mapping.json)
company_symbols_map = {
    "TOT": "Total", "XOM": "Exxon", "CVX": "Chevron", "COP": "ConocoPhillips",
    "VLO": "Valero Energy", "MSFT": "Microsoft", "IBM": "IBM", "TWX": "Time Warner",
    "CMCSA": "Comcast", "CVC": "Cablevision", "YHOO": "Yahoo", "DELL": "Dell",
    "HPQ": "HP", "AMZN": "Amazon", "TM": "Toyota", "CAJ": "Canon",
    "MTU": "Mitsubishi", "SNE": "Sony", "F": "Ford", "HMC": "Honda",
    "NAV": "Navistar", "NOC": "Northrop Grumman", "BA": "Boeing", "KO": "Coca Cola",
    "MMM": "3M", "MCD": "McDonald's", "PEP": "Pepsi", "MDLZ": "Kraft Foods",
    "K": "Kellogg", "UN": "Unilever", "MAR": "Marriott", "PG": "Procter Gamble",
    "CL": "Colgate-Palmolive", "GE": "General Electric", "WFC": "Wells Fargo",
    "JPM": "JPMorgan Chase", "AIG": "AIG", "AXP": "American Express",
    "BAC": "Bank of America", "GS": "Goldman Sachs", "AAPL": "Apple",
    "SAP": "SAP", "CSCO": "Cisco", "TXN": "Texas Instruments", "XRX": "Xerox",
    "LMT": "Lockheed Martin", "WMT": "Wal-Mart", "WBA": "Walgreen",
    "HD": "Home Depot", "GSK": "GlaxoSmithKline", "PFE": "Pfizer",
    "SNY": "Sanofi-Aventis", "NVS": "Novartis", "KMB": "Kimberly-Clark",
    "R": "Ryder", "GD": "General Dynamics", "RTN": "Raytheon", "CVS": "CVS",
    "CAT": "Caterpillar", "DD": "DuPont de Nemours"
}

# Зберігаємо словник у локальний файл company_symbol_mapping.json для повної відповідності умові
input_file = 'company_symbol_mapping.json'
with open(input_file, 'w', encoding='utf-8') as f:
    json.dump(company_symbols_map, f, indent=4)

# Завантаження прив'язок символів компаній до їхніх повних назв із JSON-файлу
with open(input_file, 'r', encoding='utf-8') as f:
    company_symbols_map = json.load(f)

symbols, names = np.array(list(company_symbols_map.items())).T

# Завантаження архівних даних котирувань (2003-2007 рр.) із офіційного репозиторію прикладів scikit-learn
url = "https://raw.githubusercontent.com/scikit-learn/examples-data/master/financial-data/{}.csv"
quotes = []
valid_symbols = []
valid_names = []

print("Завантаження історичних котирувань акцій...")
for symbol, name in zip(symbols, names):
    try:
        df = pd.read_csv(url.format(symbol))
        quotes.append(df)
        valid_symbols.append(symbol)
        valid_names.append(name)
    except Exception:
        # Пропускаємо тикер, якщо дані для нього відсутні в архіві
        pass

names = np.array(valid_names)

# Вилучення котирувань, що відповідають відкриттю (open) та закриттю (close) біржі
opening_quotes = np.array([q['open'].values for q in quotes], dtype=float)
closing_quotes = np.array([q['close'].values for q in quotes], dtype=float)

# Обчислення денної варіації (різниці між ціною закриття та відкриття)
quotes_diff = closing_quotes - opening_quotes

# Нормалізація даних: транспонування та ділення на стандартне відхилення кожної компанії
X = quotes_diff.copy().T
X /= X.std(axis=0)

# Створення моделі графа розрідженої оберненої коваріації (GraphicalLassoCV)
edge_model = covariance.GraphicalLassoCV()

# Навчання графової моделі для виявлення кореляцій між змінами котирувань компаній
with np.errstate(invalid='ignore'):
    edge_model.fit(X)

# Кластеризація на основі поширення подібності (Affinity Propagation)
_, labels = cluster.affinity_propagation(edge_model.covariance_, random_state=0)
num_labels = labels.max()

# Виведення сформованих кластерів (підгруп компаній) у консоль
print("\nРезультати кластеризації фондового ринку:\n")
for i in range(num_labels + 1):
    print(f"Cluster {i + 1} ==> {', '.join(names[labels == i])}")