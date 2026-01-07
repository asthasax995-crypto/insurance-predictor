import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# 1️⃣ Create models folder inside insurance
os.makedirs("models", exist_ok=True)

# 2️⃣ Load dataset
df = pd.read_csv("insurance.csv")

# 3️⃣ Convert text to numbers
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['smoker'] = df['smoker'].map({'no': 0, 'yes': 1})
df['region'] = df['region'].map({
    'southwest': 0,
    'southeast': 1,
    'northwest': 2,
    'northeast': 3
})

# 4️⃣ Select features and target
X = df[['age', 'sex', 'bmi', 'children', 'smoker', 'region']]
y = df['charges']

# 5️⃣ Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestRegressor()
model.fit(X_train, y_train)

# 6️⃣ Save model INSIDE insurance/models
joblib.dump(model, "models/rf_model.pkl")

print("✅ Model saved inside insurance/models folder")