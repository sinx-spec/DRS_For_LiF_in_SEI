import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time

pre = 'None'

train_filepath =
val_filepath =
test_filepath =

df_train = pd.read_excel(train_filepath, header=0)
df_val = pd.read_excel(val_filepath,   header=0)
df_test = pd.read_excel(test_filepath,  header=0)

X_train = df_train.iloc[:, :-1].values
y_train = df_train.iloc[:, -1].values
X_val = df_val.iloc[:, :-1].values
y_val = df_val.iloc[:, -1].values
X_test = df_test.iloc[:, :-1].values
y_test = df_test.iloc[:, -1].values

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

alphas = np.logspace(-10, -1, 100)
val_rmse_list = []
for alpha in alphas:
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_val_pred))
    val_rmse_list.append(rmse_val)
best_alpha_full = alphas[np.argmin(val_rmse_list)]
print(f"全特征 Ridge 最佳 alpha: {best_alpha_full:.3f}")

baseline = Ridge(alpha=best_alpha_full)
baseline.fit(X_train, y_train)
rmse_train_base = np.sqrt(mean_squared_error(y_train, baseline.predict(X_train)))
rmse_val_base = np.sqrt(mean_squared_error(y_val,   baseline.predict(X_val)))
print(f"全特征 Ridge 训练 RMSE: {rmse_train_base:.3f}, 验证 RMSE: {rmse_val_base:.3f}")

np.random.seed(1)
n_features = X_train.shape[1]
subset_size = int(0.2 * n_features)
batch_size = 500
similarity_threshold = 0.9
patience = 3
max_batches = 100

delta_sum = np.zeros(n_features)
freq = np.zeros(n_features)

def get_current_selected(delta_sum, freq, threshold_ratio=0.8):
    DR = np.zeros(n_features)
    for j in range(n_features):
        if freq[j] > 0:
            avg_red = delta_sum[j] / freq[j]
            DR[j] = avg_red * np.log(1 + freq[j])
    if DR.max() > 0:
        DR /= DR.max()
    max_score = DR.max()
    selected_indices = np.where(DR > threshold_ratio * max_score)[0]
    return set(selected_indices)

prev_selected = None
stable_count = 0
total_iter = 0
batch_idx = 0
start_time = time.time()
jaccard_history = []

for batch_idx in range(1, max_batches + 1):
    print(f'当前为第{batch_idx}个batch')
    for _ in range(batch_size):
        feat_idx = np.random.choice(n_features, size=subset_size, replace=False)
        X_sub_train = X_train[:, feat_idx]
        X_sub_val = X_val[:, feat_idx]

        best_rmse = np.inf
        best_alpha_sub = None
        for alpha in alphas:
            model = Ridge(alpha=alpha)
            model.fit(X_sub_train, y_train)
            y_pred = model.predict(X_sub_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            if rmse < best_rmse:
                best_rmse = rmse
                best_alpha_sub = alpha

        reduction = (rmse_val_base - best_rmse) / rmse_val_base
        if reduction < 0:
            reduction = 0
        delta_sum[feat_idx] += reduction
        freq[feat_idx] += 1
        total_iter += 1

    current_selected = get_current_selected(delta_sum, freq, threshold_ratio=0.8)
    if prev_selected is not None:
        intersection = len(current_selected & prev_selected)
        union = len(current_selected | prev_selected)
        jaccard = intersection / union if union > 0 else 0
        print(f"Batch {batch_idx}, total_iter={total_iter}, Jaccard={jaccard:.4f}")
        jaccard_history.append({
            'batch': batch_idx,
            'total_iter': total_iter,
            'jaccard': jaccard,
            'stable_count': stable_count
        })
        if jaccard >= similarity_threshold:
            stable_count += 1
            if stable_count >= patience:
                print(f"特征集合已稳定，停止于 total_iter={total_iter}")
                break
        else:
            stable_count = 0
    prev_selected = current_selected

print(f"随机子空间聚合完成，总迭代次数: {total_iter}, 用时: {time.time()-start_time:.2f}秒")
if jaccard_history:
    pd.DataFrame(jaccard_history).to_excel('jaccard_history.xlsx', index=False)
    print("Jaccard 历史已保存至 jaccard_history.xlsx")

DR = np.zeros(n_features)
for j in range(n_features):
    if freq[j] > 0:
        avg_red = delta_sum[j] / freq[j]
        DR[j] = avg_red * np.log(1 + freq[j])
if DR.max() > 0:
    DR /= DR.max()
DR_final = DR

sorted_indices = np.argsort(DR_final)[::-1]
max_features = n_features
step = 1
candidate_counts = list(range(step, max_features + 1, step))
if max_features not in candidate_counts:
    candidate_counts.append(max_features)

def evaluate_feature_subset(feature_idx_list):
    X_tr = X_train[:, feature_idx_list]
    X_v = X_val[:, feature_idx_list]
    best_rmse = np.inf
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(X_tr, y_train)
        rmse = np.sqrt(mean_squared_error(y_val, model.predict(X_v)))
        if rmse < best_rmse:
            best_rmse = rmse
    return best_rmse

val_rmse_list = []
print("开始自适应特征数量选择...")
for m in candidate_counts:
    cur_features = sorted_indices[:m]
    rmse_val = evaluate_feature_subset(cur_features)
    val_rmse_list.append(rmse_val)
    print(f"特征数 {m}: 验证 RMSE = {rmse_val:.6f}")

best_idx = np.argmin(val_rmse_list)
best_m = candidate_counts[best_idx]
selected = sorted_indices[:best_m]
selected = np.sort(selected)
print(f"自动选择特征数量: {best_m}, 验证 RMSE = {val_rmse_list[best_idx]:.6f}")

df_rmse_curve = pd.DataFrame({
    'feature_count': candidate_counts,
    'validation_rmse': val_rmse_list
})
df_rmse_curve.to_excel('feature_count_vs_rmse.xlsx', index=False)
print("特征数量与验证 RMSE 的关系已保存至 feature_count_vs_rmse.xlsx")

plt.figure(figsize=(8,5))
plt.plot(candidate_counts, val_rmse_list, marker='o')
plt.axhline(rmse_val_base, linestyle='--', color='r', label='Full feature baseline')
plt.xlabel('Number of selected features')
plt.ylabel('Validation RMSE')
plt.legend()
plt.title('Adaptive feature number selection')
plt.grid(True)
plt.savefig('feature_selection_curve.png', dpi=150)
# plt.show()


X_train_sel = X_train[:, selected]
X_val_sel = X_val[:,   selected]
X_test_sel = X_test[:,  selected]

best_alpha_sel = None
best_rmse_sel = np.inf
for alpha in alphas:
    model = Ridge(alpha=alpha).fit(X_train_sel, y_train)
    rmse = np.sqrt(mean_squared_error(y_val, model.predict(X_val_sel)))
    if rmse < best_rmse_sel:
        best_rmse_sel = rmse
        best_alpha_sel = alpha

model_sel = Ridge(alpha=best_alpha_sel)
model_sel.fit(X_train_sel, y_train)

y_train_pred_sel = model_sel.predict(X_train_sel)
y_val_pred_sel = model_sel.predict(X_val_sel)
y_test_pred_sel = model_sel.predict(X_test_sel)

rmse_train_sel = np.sqrt(mean_squared_error(y_train, y_train_pred_sel))
rmse_val_sel = np.sqrt(mean_squared_error(y_val,   y_val_pred_sel))
rmse_test_sel = np.sqrt(mean_squared_error(y_test,  y_test_pred_sel))

r2_train_sel = r2_score(y_train, y_train_pred_sel)
r2_val_sel = r2_score(y_val,   y_val_pred_sel)
r2_test_sel = r2_score(y_test,  y_test_pred_sel)

y_train_pred_base = baseline.predict(X_train)
y_val_pred_base = baseline.predict(X_val)

print("全特征 Ridge")
print(f"训练集 -> RMSE: {rmse_train_base:.6f}, R2: {r2_score(y_train, y_train_pred_base):.6f}")
print(f"验证集 -> RMSE: {rmse_val_base:.6f}, R2: {r2_score(y_val, y_val_pred_base):.6f}")

print("DR Ridge")
print(f"训练集 -> RMSE: {rmse_train_sel:.6f}, R2: {r2_train_sel:.6f}")
print(f"验证集 -> RMSE: {rmse_val_sel:.6f}, R2: {r2_val_sel:.6f}")
print(f"测试集 -> RMSE: {rmse_test_sel:.6f}, R2: {r2_test_sel:.6f}")

plt.figure(figsize=(14,5))
plt.plot(DR, label='Raw DR', alpha=0.7)
plt.plot(DR_final, label='Final DR', linewidth=2)
plt.scatter(selected, DR_final[selected], color='red', label='Selected features')
plt.xlabel('Wavelength index')
plt.ylabel('Reliability score')
plt.legend()
plt.grid(True)
plt.savefig('DR_curve.png', dpi=150)
plt.close()

original_feature_names = df_train.columns[:-1].tolist()
selected_feature_names = [original_feature_names[i] for i in selected]
selected_wavelength_df = pd.DataFrame({
    '原始索引': selected,
    '特征名称': selected_feature_names
})
selected_wavelength_df.to_excel('selected_wavelengths.xlsx', index=False)
print(f"筛选出的 {len(selected)} 个波长已保存至 selected_wavelengths.xlsx")

def save_selected_dataset(df, selected_indices, name):
    X_sel = df.iloc[:, selected_indices].copy()
    y_sel = df.iloc[:, -1].copy()
    df_sel = pd.concat([X_sel, y_sel], axis=1)
    df_sel.columns = list(X_sel.columns) + ['Label']
    df_sel.to_excel(f'{name}.xlsx', index=False)
    print(f"{name}.xlsx 已保存 (样本数: {df_sel.shape[0]}, 特征数: {df_sel.shape[1]-1})")

save_selected_dataset(df_train, selected, f'DR_{pre}_training set')
save_selected_dataset(df_val,   selected, f'DR_{pre}_val set')
save_selected_dataset(df_test,  selected, f'DR_{pre}_test set')

wavelength_indices = np.arange(n_features)
is_selected = np.isin(wavelength_indices, selected)
df_curve = pd.DataFrame({
    'Wavelength_Index': wavelength_indices,
    'DR_Raw': DR,
    'DR_Final': DR_final,
    'Selected': is_selected
})
df_curve.to_excel(f'DR_{pre}_curve_data.xlsx', index=False)
print("DR 曲线数据已保存至 DR_curve_data.xlsx")