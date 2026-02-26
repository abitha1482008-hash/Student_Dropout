import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("dataset.csv")

# --------- Engagement Score ----------
data["engagement_score"] = (
    0.4 * data["attendance"] +
    0.3 * data["assignments"] +
    0.3 * data["test_score"]
)

# --------- 3 Level Risk Classification ----------
conditions = [
    (data["engagement_score"] >= 75),                       # Low Risk
    (data["engagement_score"] >= 55) &
    (data["engagement_score"] < 75),                        # Medium Risk
    (data["engagement_score"] < 55)                         # High Risk
]

choices = [0, 1, 2]   # 0=Low, 1=Medium, 2=High

data["risk"] = np.select(conditions, choices)

# --------- Features & Target ----------
X = data[["attendance","assignments","test_score","lms_logins"]]
y = data["risk"]

# --------- Scaling ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------- Train Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# --------- Multiclass Logistic Regression ----------
model = LogisticRegression(multi_class="multinomial", max_iter=500)
model.fit(X_train, y_train)

# --------- Save Model ----------
pickle.dump(model, open("model.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))

print("3-Level Risk Model trained and saved!")