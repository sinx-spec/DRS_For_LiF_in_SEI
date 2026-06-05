import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

file_path = r'diesel_clean.xlsx'

df = pd.read_excel(file_path, header=0)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

mean_spectrum = np.mean(X, axis=0).reshape(1, -1)

similarities = cosine_similarity(X, mean_spectrum).ravel()

sorted_indices = np.argsort(similarities)[::-1]

n_total = len(df)
n_train = int(0.6 * n_total)
n_val = int(0.2 * n_total)

n_test = n_total - n_train - n_val

train_idx = sorted_indices[:n_train]
val_idx = sorted_indices[n_train:n_train+n_val]
test_idx = sorted_indices[n_train+n_val:]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

columns = df.columns[:-1]
label_name = df.columns[-1]

train_df = pd.DataFrame(X_train, columns=columns)
train_df[label_name] = y_train

val_df = pd.DataFrame(X_val, columns=columns)
val_df[label_name] = y_val

test_df = pd.DataFrame(X_test, columns=columns)
test_df[label_name] = y_test

train_df.to_excel(r'diesel_train set.xlsx', index=False)
val_df.to_excel(r'diesel_val set.xlsx', index=False)
test_df.to_excel(r'diesel_test set.xlsx', index=False)

print(f"总样本数: {n_total}")
print(f"训练集样本数: {len(train_df)} ({len(train_df)/n_total:.1%})")
print(f"验证集样本数: {len(val_df)} ({len(val_df)/n_total:.1%})")
print(f"测试集样本数: {len(test_df)} ({len(test_df)/n_total:.1%})")
print("划分完成，已保存 train_set.xlsx, val_set.xlsx, test_set.xlsx")