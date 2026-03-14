import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
df = pd.read_csv("data/penguins.csv")

# Basic cleaning: drop rows with missing values for simplicity
df = df.dropna()

# Map species to numbers if needed, but sklearn can handle string targets
# Features: bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
X = df[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']]
y = df['species']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Save model
joblib.dump(clf, "penguin_clf.pkl")
print("Model trained and saved as penguin_clf.pkl")
