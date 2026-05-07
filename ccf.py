# Import necessary libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("card_transdata.csv")

# Display basic info
print("First 5 rows of dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nClass Distribution:")
print(df['fraud'].value_counts())

# ----------------------------
# Preprocessing
# ----------------------------

# Features and target
X = df.drop('fraud', axis=1)
y = df['fraud']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# Scaling (IMPORTANT)
# ----------------------------

scaler = StandardScaler()

# Scale ALL features (since all are numeric)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# Model Training
# ----------------------------

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ----------------------------
# Prediction
# ----------------------------

y_pred = model.predict(X_test)

# ----------------------------
# Evaluation
# ----------------------------

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nAccuracy:", model.score(X_test, y_test))

# ----------------------------
# Visualization
# ----------------------------

sns.countplot(x=y_pred)
plt.title("Fraud Predictions (0 = Normal, 1 = Fraud)")
plt.xlabel("Predicted Class")
plt.ylabel("Count")
plt.show()