import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


#### Load dataset
df = joblib.load("data/preprocessed_dataset.csv")
#print(df['Material_Type_encoded'].unique())
#print(df.head())



x = df[["Material_Type_encoded", "Coating_Type_encoded", "temperature", "vibration", "pressure"]]
y = df["Life_Hours"]
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.20, random_state=42)
# print(x_train.head())
# print(x_test.head())
# print(y_train.head())
# print(y_test.head())

#### Dump all splitted dataset
# joblib.dump(x_train, "splitted_data/x_train.pkl")
# joblib.dump(x_test, "splitted_data/x_test.pkl")
# joblib.dump(y_train, "splitted_data/y_train.pkl")
# joblib.dump(y_test, "splitted_data/y_test.pkl")




