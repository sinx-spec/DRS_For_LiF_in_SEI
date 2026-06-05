import numpy as np
import pandas as pd


df = pd.read_excel(file_path, header=0)

def aver(x):
    x_values = x.values
    lst = []
    for num in range(0, x_values.shape[0], 20):
        lst.append(np.mean(x_values[num:num+20, :], axis=0))
    arr_lst = np.array(lst)
    return arr_lst

aver_train = aver(df)
df_aver_train = pd.DataFrame(aver_train, columns=df.columns)

outpath = rf'1st_graphic_training set.xlsx'
df_aver_train.to_excel(outpath, index=False)

