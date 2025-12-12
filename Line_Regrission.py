import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


np.random.seed(42)
X = 2.5 * np.random.randn(100, 1) + 1.5   
y = 5 + 1.8 * X + np.random.randn(100, 1) 


plt.scatter(X, y)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Data Distribution")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Slope : ", model.coef_[0][0])
print("Intercept : ", model.intercept_[0])

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R suquareed Score:", r2)

plt.scatter(X_test, y_test, label="Actual" )
plt.plot(X_test, y_pred, label="Prediction")
plt.legend()
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression Fit")
plt.show()




