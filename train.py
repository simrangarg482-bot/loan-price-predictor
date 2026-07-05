import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

# Load the dataset
df = pd.read_csv("data/loan_data.csv")

# Features and Target
X = df.iloc[:, 0:4]
y = df.iloc[:, -1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the model
model = DecisionTreeClassifier(random_state=42, max_depth=4)

# Train the model
model.fit(X_train, y_train)

# Evaluate the model
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# Create model folder if it doesn't exist
os.makedirs("model", exist_ok=True)

# Save the model
joblib.dump(model, "model/loan_model.pkl")

print("Model saved successfully to 'model/loan_model.pkl'")