import pandas as pd

val_file =  r'E:\A_大论文数据\随机子空间降维\Dataset\Val set.xlsx'
test_file = r'E:\A_大论文数据\随机子空间降维\Dataset\Testing set.xlsx'

alg = 'CARS'
file_path = rf'E:\A_大论文数据\随机子空间降维\Feature selections\不同的特征筛选\CARS\无预处理\CARS_training data.xlsx'
df_file = pd.read_excel(file_path, header=0)
index_slec = df_file.columns
df_test_file = pd.read_excel(test_file, header=0)
df_val_file = pd.read_excel(val_file, header=0)
df_val_slec = df_val_file.loc[:, index_slec]
df_test_slec = df_test_file.loc[:, index_slec]
val_out_path = rf'{alg}_val data.xlsx'
test_out_path = rf'{alg}_testing data.xlsx'
df_val_slec.to_excel(val_out_path, index=False)
df_test_slec.to_excel(test_out_path, index=False)
print(f'{alg} 数据集已构建')




