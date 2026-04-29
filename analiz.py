import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.constants import pt
from xgboost import XGBRegressor

# # Atıl Samancıoğlu Udemy veri bilimi kursu bölüm 59 transformation ödevine ithafen yapılmıştır.

df = pd.read_csv('data/AB_NYC_2019.csv')

pd.set_option('display.max_columns', None)
#print(df.head())
#print(df.info())
#print(df.describe())

silinicek_cols = ['id', 'name', 'host_id', 'host_name', 'last_review', 'neighbourhood']

for col in silinicek_cols:
    df = df.drop(col, axis = 1)

#print(df.columns)

#print(df.info())

#print(df['neighbourhood_group'].nunique())
#print(df['room_type'].nunique())

df = pd.get_dummies(data=df, columns=['neighbourhood_group'], drop_first=True)
df = pd.get_dummies(data=df ,columns=['room_type'], drop_first=True)

#print(df.head())


#print(df.isnull().sum())
#print(df.shape)
#print((df['price'] == 0).sum())
df = df[df['price'] > 0]
df = df.drop('reviews_per_month', axis = 1)

#plt.figure(figsize=(10,6))
#sns.boxplot(data=df, y='price')
#plt.show()

#sns.pairplot(data=df, hue='price')
#plt.show()

#print(df['price'].describe())

df = df[df['price'] <1500]

#print(df['price'].describe())

sns.boxplot(data=df, y='price')
plt.show()

#print(df.shape)

#sns.histplot(df['price'], bins=50)
#plt.show()

X = df.drop('price', axis = 1)
y = df['price']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.preprocessing import PowerTransformer

power_transformer = PowerTransformer(method='box-cox')
y_train_transform = power_transformer.fit_transform(y_train.values.reshape(-1, 1))
y_test_transform = power_transformer.transform(y_test.values.reshape(-1, 1))


from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso Regression": Lasso(),
    "SVR Regression": SVR(),
    "AdaBoost Regression": AdaBoostRegressor(),
    "Gradient Boosting Regression": GradientBoostingRegressor(),
    "Decision Tree Regression": DecisionTreeRegressor(),
    "Random Forest Regression": RandomForestRegressor(),
    "XGBoost Regression": XGBRegressor()
}

def model_deneme(models):
    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train_transform.ravel())
        y_pred = model.predict(X_test_scaled)

        rmse = mean_squared_error(y_test_transform, y_pred)
        r2 = r2_score(y_test_transform, y_pred)

        results[name] = {'RMSE': round(rmse, 4), 'R2': round(r2, 4)}
        print(f"{name} -> RMSE: {rmse:.4f} | R2: {r2:.4f}")

    return results



#results = model_deneme(models)


params = {
    "n_estimator" : [100, 200, 300, 400, 500],
    "max_depth" : [3, 5, 7, 10],
    "learning_rate" : [0.01, 0.05, 0.1, 0.2],
    "subsample" : [0.5, 0.6, 0.7, 0.8, 0.9],
    "colsample_bytree" : [0.5, 0.6, 0.7, 0.8, 0.9],

}

from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(estimator=XGBRegressor(), param_distributions=params, n_iter=100, cv=5, verbose=2, n_jobs=-1)

search.fit(X_train_scaled, y_train_transform)
y_pred = search.predict(X_test_scaled)

print(search.best_params_)
print(search.best_score_)

best_params_ = search.best_estimator_

y_pred = best_params_.predict(X_test_scaled)

rmse = mean_squared_error(y_test_transform, y_pred)
r2 = r2_score(y_test_transform, y_pred)

print(f"RMSE: {rmse:.4f} | R2: {r2:.4f}")


best_xg = XGBRegressor(subsample=0.7, n_estimators=500, colsample_bytree=0.8, learning_rate=0.05, n_jobs=-1, max_depth=10)
best_xg.fit(X_train_scaled, y_train_transform.ravel())
y_pred = best_xg.predict(X_test_scaled)


y_pred_original = power_transformer.inverse_transform(y_pred.reshape(-1, 1))
y_test_original = power_transformer.inverse_transform(y_test_transform)

for i in range(5):
    print(f"Gerçek: ${y_test_original[i][0]:,.0f} | Tahmin: ${y_pred_original[i][0]:,.0f}")

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_xg.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10))

sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
plt.title('En Önemli 10 Feature')
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(y_test_original, y_pred_original, alpha=0.5)
plt.plot([y_test_original.min(), y_test_original.max()],
         [y_test_original.min(), y_test_original.max()],
         'r--', linewidth=2)
plt.xlabel('Gerçek Maaş')
plt.ylabel('Tahmin Edilen Maaş')
plt.title('Gerçek vs Tahmin')
plt.show()