import pandas as pd
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False


df_train = pd.read_excel(train_filepath, header=0)
X_train = df_train.iloc[:, :-1].values
y_train = df_train.iloc[:, -1].values

df_val = pd.read_excel(val_filepath, header=0)
X_val = df_val.iloc[:, :-1].values
y_val = df_val.iloc[:, -1].values

df_test = pd.read_excel(test_filepath, header=0)
X_test = df_test.iloc[:, :-1].values
y_test = df_test.iloc[:, -1].values

alphas = np.logspace(-10, -1, 100)

rmse_list = []
for alpha in alphas:
    lasso = Lasso(alpha=alpha, max_iter=10000)
    lasso.fit(X_train, y_train)
    y_val_pred = lasso.predict(X_val)
    rmse_list.append(np.sqrt(mean_squared_error(y_val, y_val_pred)))

best_idx = np.argmin(rmse_list)
print(f'最优参数为 {alphas[best_idx]:.6f}，其RMSE为 {rmse_list[best_idx]:.3f}')

plt.figure(figsize=(8,5))
plt.plot(alphas, rmse_list, marker='o')
plt.xscale('log')
plt.xlabel('Alpha (log scale)')
plt.ylabel('RMSE')
plt.title('Lasso Regression Hyperparameter Tuning Curve')
plt.grid()
plt.show()

process = pd.DataFrame({
    'alphas': alphas,
    'RMSE': rmse_list,
})
process.to_excel('process_lasso.xlsx', index=False)
print("参数寻优过程已保存到 process_lasso.xlsx。")


best_model = Lasso(alpha=alphas[best_idx], max_iter=10000)
best_model.fit(X_train, y_train)

feature_names = df_train.columns[:-1].tolist()
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': best_model.coef_,
    'Abs_Coefficient': np.abs(best_model.coef_),
})
coef_df['Rank'] = coef_df['Abs_Coefficient'].rank(ascending=False, method='dense').astype(int)
coef_df_sorted = coef_df.sort_values('Abs_Coefficient', ascending=False)
print("\n系数绝对值最大的前20个特征：")
print(coef_df_sorted.head(20))

n_nonzero = np.sum(best_model.coef_ != 0)
print(f"Lasso 选择的非零特征数: {n_nonzero} / {X_train.shape[1]}")

y_val_pred = best_model.predict(X_val)
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_r2 = r2_score(y_val, y_val_pred)
print(f"\n验证集 RMSE: {val_rmse:.3f}")
print(f"验证集 R2: {val_r2:.3f}")

y_test_pred = best_model.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)
print(f"测试集 RMSE: {test_rmse:.3f}")
print(f"测试集 R2: {test_r2:.3f}")

plt.figure(figsize=(10, 5))
plt.scatter(y_test, y_test_pred, color='blue', label='Predicted vs Actual')
slope, intercept = np.polyfit(y_test, y_test_pred, 1)
fit_line = slope * y_test + intercept
plt.plot(y_test, fit_line, color='red', label=f'Test R² = {test_r2:.3f}')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Lasso Regression: Test Set Prediction')
plt.legend()
plt.savefig('test_prediction_lasso.png')
plt.show()
plt.close()

test_results = pd.DataFrame({
    'Sample_Index': np.arange(len(y_test)),
    'Actual': y_test,
    'Predicted': y_test_pred,
    'Fit_Line': fit_line
})
test_summary = pd.DataFrame({
    'Metric': ['Best alpha', 'Val RMSE', 'Val R2', 'Test RMSE', 'Test R2'],
    'Value': [alphas[best_idx], val_rmse, val_r2, test_rmse, test_r2]
})

with pd.ExcelWriter('prediction_results_lasso.xlsx') as writer:
    test_results.to_excel(writer, sheet_name='TestSet', index=False)
    test_summary.to_excel(writer, sheet_name='Summary', index=False)

print("\n预测结果与性能指标已保存到 prediction_results_lasso.xlsx。")