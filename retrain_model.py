import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import os, json

# Load dataset
df = pd.read_csv("dataset/student_data.csv")

X = df.drop(columns=["student_id", "name", "final_marks", "performance_label"])
y = df["performance_label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42, test_size=0.2)

# Preprocessing
numeric = ["age","attendance_percent","study_time_hrs_per_week","previous_year_marks",
           "sports_score","cultural_score","extra_curricular_count","avg_sleep_hrs"]
categorical = ["gender","parental_education","internet_access"]

num_tf = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
cat_tf = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), 
                   ("encoder", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer([
    ("num", num_tf, numeric),
    ("cat", cat_tf, categorical)
])

# Model
rf = Pipeline([
    ("pre", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=150, random_state=42))
])

rf.fit(X_train, y_train)
acc = rf.score(X_test, y_test)
print(f"✅ Model trained successfully! Accuracy = {acc:.3f}")

# Save model (overwrite old one)
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/model_joblib.pkl")

# Save small metadata file
with open("models/evaluation.json", "w") as f:
    json.dump({"accuracy": acc, "model": "RandomForest"}, f, indent=2)

print("✅ Model saved successfully! You can now run: python app.py")
