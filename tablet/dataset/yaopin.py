import pandas as pd
import numpy as np
import scipy.io

mat_data = scipy.io.loadmat('nir_shootout_2002.mat')

print(mat_data.keys())

name = 'validate_Y'

data_struct = mat_data[name]

spectra_data = data_struct['data'][0, 0]

print(f"原始 spectra_data 形状: {spectra_data.shape}")
print(f"数据类型: {spectra_data.dtype}")

if spectra_data.dtype == np.object_:
    spectra = np.vstack(spectra_data)
else:
    spectra = np.asarray(spectra_data, dtype=float)

print(f"转换后的光谱形状: {spectra.shape}")

df = pd.DataFrame(spectra)

df.to_excel(name+'.xlsx', index=False)
print(f"已保存为{name}.xlsx")