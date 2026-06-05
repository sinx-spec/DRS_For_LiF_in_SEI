import pandas as pd
import numpy as np
from sklearn.svm import SVR
import matplotlib


def first_derivative(spectrum):
    return np.gradient(spectrum)

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

pre = '1st'

df_train = pd.read_excel(train_filepath, header=0)
X_train = df_train.iloc[:, :-1].values
y_train = df_train.iloc[:, -1].values


df_SEI = pd.read_excel(SEI_filepath, header=0)
X_SEI = df_SEI.iloc[:, :].values


X_SEI_1st = np.apply_along_axis(
    first_derivative,
    axis=1,
    arr=X_SEI
    )


true_spectrum_df = pd.DataFrame(X_SEI_1st, columns=df_SEI.columns)


waves = df_train.columns[:-1]
DR_SEI = true_spectrum_df.loc[:, waves].values

best_model = SVR(C=517947.46792312, epsilon=0.001, kernel='linear')

best_model.fit(X_train, y_train)

y_test_pred = best_model.predict(DR_SEI)

# print(y_test_pred)

true_idx = [i for i in range(len(y_test_pred))]

true_dict = {}
true_dict['idx'] = true_idx
true_dict['DRS_results'] = y_test_pred
true_df = pd.DataFrame(true_dict)
true_df.to_excel('DRS_prediction_results.xlsx', index=False)



