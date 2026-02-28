import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

#### Load dataset
df = pd.read_csv("data/exhaust_life_hours_dataset.csv")
#print(df.head())
#print(df.isna().sum())


#### Handle missing values
most_common_coating = df['Coating_Type'].mode().iloc[0]
#print(most_common_coating)
df.fillna({'Coating_Type':most_common_coating}, inplace=True)
# print(df)
# print(df.isna().sum())



#### Encode categorical features
le = LabelEncoder()
df['Material_Type_encoded'] = le.fit_transform(df['Material_Type'])
df['Coating_Type_encoded'] = le.fit_transform(df['Coating_Type'])
# print(df)


#### Remove Unnecessary columns
df.drop('Material_Type', axis=1, inplace=True)
df.drop('Coating_Type', axis=1, inplace=True)
print(df)

joblib.dump(df, "data/preprocessed_dataset.csv")