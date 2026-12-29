# Modelos sintéticos con verdad conocida: fuerte(+) > medio(-) > debil(+) ; ruido = 0
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
rng = np.random.default_rng(7)
n = 600
X = pd.DataFrame({k: rng.uniform(0, 10, n).round(2) for k in ["fuerte", "medio", "debil", "ruido"]})
score = 3.0*X.fuerte - 1.5*X.medio + 0.5*X.debil
def save(name, model, y):
    p = Pipeline([("sc", StandardScaler()), ("m", model)]).fit(X, y)
    joblib.dump(p, f"/out/{name}.pkl"); df = X.copy(); df["objetivo"] = y; df.to_csv(f"/out/{name}.csv", index=False)
save("reg_lineal", LinearRegression(), (score + 10).round(3))
save("reg_bosque", RandomForestRegressor(40, max_depth=8, random_state=0), (score + 10).round(3))
save("bin_logistica", LogisticRegression(C=10), (score > score.median()).astype(int))
save("multi_bosque", RandomForestClassifier(40, max_depth=8, random_state=0), pd.qcut(score, 3, labels=False).astype(int))
# Con variable categórica
C = X[["fuerte", "medio"]].copy(); C["zona"] = rng.choice(["norte", "sur"], n)
y = ((C.zona == "norte")*8 + C.fuerte > 9).astype(int)
p = Pipeline([("pre", ColumnTransformer([("num", StandardScaler(), ["fuerte", "medio"]), ("cat", OneHotEncoder(), ["zona"])])), ("m", LogisticRegression())]).fit(C, y)
joblib.dump(p, "/out/bin_categorica.pkl"); C["objetivo"] = y; C.to_csv("/out/bin_categorica.csv", index=False)
# Modelo ancho: 25 variables, solo v0 (+) y v1 (-) importan
W = pd.DataFrame(rng.uniform(0, 10, (600, 25)).round(2), columns=[f"v{i}" for i in range(25)])
y = (W.v0 - W.v1 > 0).astype(int)
p = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=10))]).fit(W, y)
joblib.dump(p, "/out/ancho.pkl"); W["objetivo"] = y; W.to_csv("/out/ancho.csv", index=False)
