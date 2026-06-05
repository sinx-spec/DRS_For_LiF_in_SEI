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

    df_1st = pd.DataFrame(X_1st, columns=df.columns[:-1])
    df_1st['Label'] = labels
    a = i.replace('.xlsx', '')
    out_path = rf'{a}_1st_data.xlsx'
    df_1st.to_excel(out_path, index=False)
    print(f"结果已保存到 {out_path}")

