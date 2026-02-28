import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from python_files.train_model import x_train


#### Load Model
model_life = joblib.load("model/model_xgb.pkl")


Material_Type = 'Alloy_Y'
Coating_Type = 'Anti_Corrosion'


#### Encode Columns's values
le = LabelEncoder()
Material_Type_encoded = le.fit_transform([Material_Type])[0]
Coating_Type_encoded = le.fit_transform([Coating_Type])[0]
# print("Encoded Material Type" ,Material_Type_encoded)
# print("Encoded Coating type", Coating_Type_encoded)

#### Predict Hours of Exhaust System
features = np.array([[Material_Type_encoded, Coating_Type_encoded, 579, 2.65, 5]])
predicted_hours = model_life.predict(features)
print(f"Total age of Exhaust system will be {predicted_hours[0]:.2f} hours")
