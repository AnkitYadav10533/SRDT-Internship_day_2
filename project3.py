# Project 2: Predict Canada's Per Capita Income using Linear Regression

import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("canada_per_capita_income.csv")

# Display first five rows
print("First Five Rows:")
print(df.head())

# Prepare independent and dependent variables
X = df[["year"]]
y = df["per capita income (US$)"]

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Predict income for the year 2020
prediction = model.predict([[2020]])

print("\nPredicted Per Capita Income in 2020:")
print(prediction[0])

# Display model parameters
print("\nSlope:", model.coef_[0])
print("Intercept:", model.intercept_)

# Plot actual data
plt.scatter(df["year"], df["per capita income (US$)"], color="blue", label="Actual Data")

# Plot regression line
plt.plot(df["year"], model.predict(X), color="red", label="Regression Line")

plt.xlabel("Year")
plt.ylabel("Per Capita Income (US$)")
plt.title("Canada Per Capita Income Prediction")
plt.legend()
plt.show()
