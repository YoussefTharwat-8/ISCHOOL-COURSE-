# Import libraries
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score

# Load the data
data = load_breast_cancer()
X = data.data
y = data.target

 # train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Make an ensemble model
model = VotingClassifier([
    ('tree', DecisionTreeClassifier()),
    ('forest', RandomForestClassifier(n_estimators=50)),
    ('boost', GradientBoostingClassifier(n_estimators=50))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# acc
print("Accuracy:", accuracy_score(y_test, y_pred))
