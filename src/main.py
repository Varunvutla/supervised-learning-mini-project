import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/StudentsPerformance.csv")

# Create target column
average_math_score = df['math score'].mean()
df['performance'] = df['math score'].apply(lambda x: 1 if x >= average_math_score else 0)

# Features and target
X = df.drop(['math score', 'performance'], axis=1)
y = df['performance']

# Convert all text columns to numeric
X = pd.get_dummies(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

accuracies = {}

# Train models
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    accuracies[name] = accuracy

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print(classification_report(y_test, predictions))

# Plot results
plt.figure(figsize=(8,5))
plt.bar(accuracies.keys(), accuracies.values())

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")

# Important: tighten layout first
plt.tight_layout()

# Save AFTER drawing everything
plt.savefig("output/model_accuracy.png", dpi=300)

# Show chart
plt.show()