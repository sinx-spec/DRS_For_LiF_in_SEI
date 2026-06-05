import pandas as pd

file_path = r'diesel.xlsx'

df = pd.read_excel(file_path, header=0)

label_col = df.columns[-1]

df_cleaned = df.dropna(subset=[label_col])

print(f"原始样本数: {len(df)}")
print(f"删除标签NaN后样本数: {len(df_cleaned)}")
print(f"已删除 {len(df) - len(df_cleaned)} 个无效样本")

output_path = r'diesel_clean.xlsx'
df_cleaned.to_excel(output_path, index=False)
print(f"清洗后的数据已保存至: {output_path}")