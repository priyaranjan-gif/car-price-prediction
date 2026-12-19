import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
df = pd.read_csv("dataset/Car details v3.csv")
print("First 5 rows:")
print(df.head())
print("Dataset size:", df.shape)
print("Missing values:")
print(df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
df["mileage"] = df["mileage"].astype(str).str.replace(" kmpl", "", regex=False).str.replace(" km/kg", "", regex=False)
df["engine"] = df["engine"].astype(str).str.replace(" CC", "", regex=False)
df["max_power"] = df["max_power"].astype(str).str.replace(" bhp", "", regex=False)
num = ["year", "km_driven", "mileage", "engine", "max_power", "seats", "selling_price"]
for col in num:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["selling_price", "year", "km_driven"])
df = df[df["selling_price"] > 0]
for col in num[2:-1]:
    df[col] = df[col].fillna(df[col].median())
for col in ["fuel", "seller_type", "transmission", "owner"]:
    df[col] = df[col].fillna(df[col].mode()[0])
df["torque"] = df["torque"].fillna("Unknown")
df.to_csv("dataset/cleaned_car_data.csv", index=False)
print("Cleaned data saved!")
print("Missing values after cleaning:")
print(df.isnull().sum())
plt.figure(figsize=(8, 5))
sns.histplot(df["selling_price"], bins=30, kde=True)
plt.title("Selling Price")
plt.show()
plt.figure(figsize=(8, 5))
sns.scatterplot(x="year", y="selling_price", data=df)
plt.title("Year and Selling Price")
plt.show()
plt.figure(figsize=(8, 5))
sns.boxplot(x="fuel", y="selling_price", data=df)
plt.title("Fuel Type and Selling Price")
plt.show()
features = ["year", "km_driven", "mileage", "engine", "max_power", "seats", "fuel", "seller_type", "transmission", "owner"]
data = pd.get_dummies(df[features + ["selling_price"]], columns=features[6:], drop_first=True, dtype=int)
X = data.drop("selling_price", axis=1)
y = data["selling_price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained!")
y_pred = model.predict(X_test)
error = y_test.values - y_pred
mae = np.abs(error).mean()
mse = (error ** 2).mean()
rmse = np.sqrt(mse)
r2 = 1 - ((error ** 2).sum() / ((y_test.values - y_test.mean()) ** 2).sum())
print("Model results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
car = X_test.iloc[[0]]
price = model.predict(car)
print("Car details:")
print(car)
print("Actual price:", y_test.iloc[0])
print("Predicted price: Rs.", round(price[0], 2))
