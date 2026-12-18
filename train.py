import pandas as pd
import numpy as np
import seaborn as sns

from sklearn.linear_model import Ridge


from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder,OneHotEncoder, StandardScaler
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV

import joblib

df = pd.read_csv("health_regression_cost.csv")

le = LabelEncoder()
df["gender_enc"] = le.fit_transform(df["gender"])
df.drop("gender",axis = 1, inplace = True)

df_enc = pd.get_dummies(df, columns=["insurance_type", "admission_type"], drop_first = True)
df_enc.drop("admission_id", axis = 1, inplace = True)

X = df_enc.drop("total_hospital_cost_ghs", axis = 1)
features = X.columns
y = df_enc["total_hospital_cost_ghs"]

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size= 0.2,random_state= 2)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

param_grid = {
    "alpha":[0.1, 1, 10],
    "fit_intercept":[True, False],
    "solver":["auto","svd", "lsqr","sag", "saga","cholesky","sparse_cg"]
}

model = Ridge()

kf = KFold(n_splits = 5, shuffle = True, random_state = 34)


random_search = RandomizedSearchCV(estimator = model, param_distributions = param_grid, cv = kf, n_iter = 30, n_jobs = -1, random_state = 42, verbose = 1, 
                                   scoring = "r2")

random_search.fit(X_train_scaled, y_train)

best_params = random_search.best_params_
best_score = random_search.best_score_

final_model = Ridge(**best_params)
final_model.fit(X_train_scaled, y_train)

#joblib.dump(final_model, "ridge_best_model.joblib")
#joblib.dump(scaler, "scaler.joblib")
#joblib.dump(le,"gender_encoder.joblib")
#joblib.dump(features,"feature_columns.joblib")

