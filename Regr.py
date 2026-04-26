import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

newdf = pd.read_csv("cars.csv")

print("\nFirst 5 rows:\n", newdf.head())
print("\nDataset Info:\n")
print(newdf.info())
print("\nDescriptive Statistics:\n", newdf.describe())

newtarget = newdf.columns[-1]
print("Selected Target Column:", newtarget)

newdf = newdf.dropna(subset=[newtarget])

newX = newdf.drop(columns=[newtarget])
newy = newdf[newtarget]

newnum = newX.select_dtypes(include=np.number)
newcat = newX.select_dtypes(exclude=np.number)

newcat = newcat.loc[:, newcat.nunique() < 20]

newnum = newnum.fillna(newnum.mean())
newcat = newcat.fillna("Unknown")

if not newcat.empty:
    newcat = pd.get_dummies(newcat, drop_first=True)

newX = pd.concat([newnum, newcat], axis=1)

newX_train, newX_test, newy_train, newy_test = train_test_split(
    newX, newy, test_size=0.2, random_state=42
)

newscaler = StandardScaler()
newX_train = pd.DataFrame(
    newscaler.fit_transform(newX_train),
    columns=newX_train.columns
)

newX_test = pd.DataFrame(
    newscaler.transform(newX_test),
    columns=newX_test.columns
)

newmodel = LinearRegression()
print("\nModel: Linear Regression")
newmodel.fit(newX_train, newy_train)

newy_pred = newmodel.predict(newX_test)

print("\nMSE:", mean_squared_error(newy_test, newy_pred))
print("MAE:", mean_absolute_error(newy_test, newy_pred))
print("R2 Score:", r2_score(newy_test, newy_pred))

plt.scatter(newy_test, newy_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()

newsample = newX_test.iloc[0:1]
newprediction = newmodel.predict(newsample)
print("\nSample Prediction:", newprediction[0])