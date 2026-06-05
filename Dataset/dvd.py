import pandas as pd
import numpy as np
import os

def cos_score(x, y):
    x_mol = np.sqrt(np.sum(np.power(x, 2)))
    y_mol = np.sqrt(np.sum(np.power(y, 2)))
    x_y = np.sum(x*y)
    score = x_y / (x_mol * y_mol)
    return float(score)

def unif(x):
    aver = np.mean(x, axis=0)
    var = np.var(x, axis=0)
    std = np.sqrt(var)
    unif_x = (x - aver) / std
    return unif_x

df = pd.read_excel(r"Dataset.xlsx", header=0)

test_dvd = []
val_dvd = []
train_dvd = []

for i in range(0,1000,100):
    df_part = df.iloc[i:i+100, :]
    df_part_values = df_part.iloc[:, :-1].values.reshape((5, 20, 251))
    aver_part = []
    for _ in range(5):
        aver_part.append(np.mean(df_part_values[_], axis=0))
    aver_aver = unif(np.mean(np.array(aver_part), axis=0))
    score_list = []
    for u in range(5):
        score_list.append(cos_score(aver_part[u], aver_aver))
    sorted_score = sorted(enumerate(score_list), key=lambda x: x[1])
    test_idx = [i for i in range(sorted_score[0][0]*20, (sorted_score[0][0]*20)+20)]
    val_idx = [i for i in range(sorted_score[1][0]*20, (sorted_score[1][0]*20)+20)]
    train_idx = [i for i in range(sorted_score[2][0]*20, (sorted_score[2][0]*20)+20)]+[i for i in range(sorted_score[3][0] * 20, (sorted_score[3][0]*20)+20)]+[i for i in range(sorted_score[4][0]*20, (sorted_score[4][0]*20)+20)]

    test_dvd.append(df_part.iloc[test_idx, :])
    val_dvd.append(df_part.iloc[val_idx, :])
    train_dvd.append(df_part.iloc[train_idx, :])

test_df = pd.concat(test_dvd, axis=0)
val_df = pd.concat(val_dvd, axis=0)
train_df = pd.concat(train_dvd, axis=0)

test_filename = 'Testing set.xlsx'
test_df.to_excel(test_filename, index=False)
val_filename = 'Val set.xlsx'
val_df.to_excel(val_filename, index=False)
train_filename = 'Training set.xlsx'
train_df.to_excel(train_filename, index=False)

print('ok')


