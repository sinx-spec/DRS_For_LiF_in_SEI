import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

file_path = r'm5spec.xlsx'
df = pd.read_excel(file_path, header=0)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

def kennard_stone(X, num_select, first_idx=None):
    n_samples = X.shape[0]
    if first_idx is None:
        center = np.mean(X, axis=0)
        dist_to_center = cdist(X, center.reshape(1, -1)).flatten()
        first_idx = np.argmin(dist_to_center)
    selected_idx = [first_idx]
    remaining_idx = list(range(n_samples))
    remaining_idx.remove(first_idx)
    for _ in range(1, num_select):
        dist_mat = cdist(X[remaining_idx], X[selected_idx])
        min_dist = np.min(dist_mat, axis=1)
        farthest_idx_in_remaining = np.argmax(min_dist)
        next_select = remaining_idx[farthest_idx_in_remaining]
        selected_idx.append(next_select)
        remaining_idx.remove(next_select)
    return selected_idx

n_total = len(X)
n_train = int(0.6 * n_total)
n_val = int(0.2 * n_total)

print(f"训练集: {n_train}, 验证集: {n_val}, 测试集: {n_total - n_train - n_val}")

train_idx = kennard_stone(X, n_train)

remaining_mask = np.ones(n_total, dtype=bool)
remaining_mask[train_idx] = False
X_rem = X[remaining_mask]
rem_original_idx = np.where(remaining_mask)[0]

val_idx_in_rem = kennard_stone(X_rem, n_val)
val_idx = rem_original_idx[val_idx_in_rem]

test_mask = np.ones(n_total, dtype=bool)
test_mask[train_idx] = False
test_mask[val_idx] = False
test_idx = np.where(test_mask)[0]

columns = df.columns[:-1].tolist()
label_col = df.columns[-1]

def save_subset(indices, filename):
    subset_df = pd.DataFrame(X[indices], columns=columns)
    subset_df[label_col] = y[indices]
    subset_df.to_excel(filename, index=False)
    print(f"保存 {filename}，样本数: {len(indices)}")

save_subset(train_idx, "corn_train set.xlsx")
save_subset(val_idx, "corn_val set.xlsx")
save_subset(test_idx, "corn_test set.xlsx")

print("划分完成！")


