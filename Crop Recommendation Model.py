import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = {
    "N": [90, 40, 50, 70, 60, 20],
    "P": [40, 60, 50, 30, 50, 20],
    "K": [40, 50, 30, 20, 60, 10],
    "temperature": [22, 26, 24, 28, 20, 19],
    "humidity": [80, 60, 65, 70, 85, 90],
    "rainfall": [200, 100, 150, 160, 220, 250],
    "crop": ["rice", "wheat", "maize", "wheat", "rice", "rice"]
}

df = pd.DataFrame(data)
X = df.drop("crop", axis=1)
y = df["crop"]


encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)


X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy_score(y_test, y_pred)
sample = [[70, 40, 30, 25, 75, 180]]  # N , P , K , temp, humidity, rainfall
pred = model.predict(sample)[0]
encoder.inverse_transform([pred])[0]