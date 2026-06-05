import pandas as pd
import numpy as np

def first_derivative(spectrum):
    return np.gradient(spectrum)

files_name = ['Training set.xlsx','Val set.xlsx', 'Testing set.xlsx']
for i in files_name:
    file_path =
    df = pd.read_excel(file_path)
    X = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values
    X_1st = np.apply_along_axis(
        first_derivative,
        axis=1,
        arr=X
    )

    X_2nd = np.apply_along_axis(
        first_derivative,
        axis=1,
        arr=X_1st
    )

    df_2nd = pd.DataFrame(X_2nd, columns=df.columns[:-1])
    df_2nd['Label'] = labels
    a = i.replace('.xlsx', '')
    out_path = rf'{a}_2nd_data.xlsx'
    df_2nd.to_excel(out_path, index=False)
    print(f"结果已保存到 {out_path}")

