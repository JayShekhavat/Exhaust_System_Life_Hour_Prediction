from xgboost import XGBRegressor
import joblib
from sklearn.metrics import mean_absolute_error
from python_files.train_model import x_train, x_test, y_train, y_test




model_life = XGBRegressor()
model_life.fit(x_train, y_train)

predicted = model_life.predict(x_test)
print("MAE:", mean_absolute_error(y_test, predicted))

joblib.dump(model_life,  'model/model_xgb.pkl')

