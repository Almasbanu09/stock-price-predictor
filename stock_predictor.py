import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Download Stock Data
stock = yf.download("AAPL", start="2020-01-01", end="2024-01-01")

# Select Closing Price
data = stock[['Close']]

# Create Prediction Column
data['Prediction'] = data[['Close']].shift(-10)

#  Create Features and Labels
X = np.array(data.drop(['Prediction'], axis=1))[:-10]
y = np.array(data['Prediction'])[:-10]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict Future Price
prediction_days = 10
future = np.array(data.drop(['Prediction'], axis=1))[-prediction_days:]
predictions = model.predict(future)

print("Predicted Prices for Next 10 Days:")
print(predictions)

# python stock_predictor.py Plot Graph
plt.figure(figsize=(10,5))
plt.plot(data['Close'], label="Actual Price")
plt.title("Stock Price History")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()