import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Sample dataset (You can replace with real dataset)
data = {
    'attendance': [90, 40, 75, 30, 85, 20, 60, 50],
    'marks': [85, 35, 70, 25, 90, 30, 65, 45],
    'assignments': [8, 2, 6, 1, 9, 2, 5, 3],
    'dropout': [0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[['attendance', 'marks', 'assignments']]
y = df['dropout']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

joblib.dump(model, 'student_model.pkl')

print("Model trained and saved!")
