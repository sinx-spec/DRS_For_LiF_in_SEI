import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, List
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, KFold


class CARS:
    def __init__(self, X: np.ndarray, y: np.ndarray, n_iter: int = 30,
            n_end: int = 2,
            n_components_max: int = 20,
            sample_ratio: float = 0.8,
            random_state: Optional[int] = 1,
            verbose: bool = True):
        self.X = np.asarray(X)
        self.y = np.asarray(y).reshape(-1)
        self.n_samples, self.n_features = self.X.shape
        self.n_iter = n_iter
        self.n_end = max(1, n_end)
        self.n_components_max = max(1, n_components_max)
        self.sample_ratio = sample_ratio
        self.verbose = verbose
        self.rng = np.random.default_rng(random_state)
        self.cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

        Nvar = self.n_features
        Nend = self.n_end
        if self.n_iter == 1:
            self.r_seq = [Nend]
        else:
            self.r_seq = [
                max(1,
                    int(round(Nvar * (Nend / Nvar) ** (i / (self.n_iter - 1))))) for i in range(self.n_iter)
            ]
            for i in range(1, len(self.r_seq)):
                if self.r_seq[i] > self.r_seq[i - 1]:
                    self.r_seq[i] = self.r_seq[i - 1]
        self.val_rmse_history: List[float] = []
        self.num_vars_history: List[int] = []
        self.selected_sets: List[np.ndarray] = []
        self.coef_history: List[np.ndarray] = []
        self.best_iter: Optional[int] = None
        self.best_subset_: Optional[np.ndarray] = None
        self.freq_: Optional[np.ndarray] = None


    def _find_optimal_ncomp(self, X_sub, y_sub, max_comp):
        max_comp = min(max_comp, X_sub.shape[0] - 1, X_sub.shape[1])
        max_comp = max(1, max_comp)
        best_c = 1
        best_rmse = np.inf
        for c in range(1, max_comp + 1):
            pls = PLSRegression(n_components=c)
            scores = cross_val_score(pls, X_sub, y_sub, cv=self.cv,scoring='neg_mean_squared_error', n_jobs=-1)
            rmse = np.sqrt(np.mean(-scores))
            if rmse < best_rmse:
                best_rmse = rmse
                best_c = c
        return best_c

    def _fit_pls(self, X_sub, y_sub, ncomp):
        pls = PLSRegression(n_components=ncomp)
        pls.fit(X_sub, y_sub)
        return pls

    def fit(self, X_val: np.ndarray, y_val: np.ndarray,
            df_train: Optional[pd.DataFrame] = None, label_col: Optional[str] = None):
        current_vars = np.arange(self.n_features)
        freq = np.zeros(self.n_features, dtype=int)
        for it in range(self.n_iter):
            r_target = self.r_seq[it]
            n_cal = max(2, int(round(self.sample_ratio * self.n_samples)))
            id_cal = self.rng.choice(self.n_samples, size=n_cal, replace=False)

            X_cur = self.X[id_cal][:, current_vars]
            y_cur = self.y[id_cal]

            max_c0 = min(self.n_components_max, X_cur.shape[0] - 1, X_cur.shape[1])
            max_c0 = max(1, max_c0)
            best_c0 = self._find_optimal_ncomp(X_cur, y_cur, max_c0)
            pls0 = self._fit_pls(X_cur, y_cur, best_c0)

            w = np.abs(pls0.coef_).reshape(-1)
            if np.allclose(w.sum(), 0):
                w = np.ones_like(w) / len(w)
            else:
                w = w / w.sum()

            if r_target >= len(current_vars):
                next_vars = current_vars.copy()
            else:
                u = self.rng.random(len(current_vars))
                keys = u ** (1.0 / (w + 1e-12))
                sel_idx = np.argpartition(keys, r_target - 1)[:r_target]
                sel_idx = sel_idx[np.argsort(keys[sel_idx])]
                next_vars = current_vars[sel_idx]

            X_sel = self.X[id_cal][:, next_vars]
            y_sel = self.y[id_cal]

            max_c = min(self.n_components_max, X_sel.shape[0] - 1, X_sel.shape[1])
            max_c = max(1, max_c)
            best_c = self._find_optimal_ncomp(X_sel, y_sel, max_c)

            X_train_sel = self.X[:, next_vars]
            pls_final = self._fit_pls(X_train_sel, self.y, best_c)
            X_val_sel = X_val[:, next_vars]
            y_val_pred = pls_final.predict(X_val_sel)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            self.val_rmse_history.append(val_rmse)
            self.num_vars_history.append(len(next_vars))
            self.selected_sets.append(next_vars)
            coef_full = np.zeros(self.n_features)
            coef_full[next_vars] = pls_final.coef_.reshape(-1)
            self.coef_history.append(coef_full)
            freq[next_vars] += 1

            if self.verbose:
                print(
                    f"Iter {it + 1:02d}/{self.n_iter} | "
                    f"vars={len(next_vars):4d} | "
                    f"best_c={best_c:2d} | "
                    f"Val RMSE={val_rmse:.6f}"
                )
            current_vars = next_vars

        self.best_iter = int(np.argmin(self.val_rmse_history))
        self.best_subset_ = self.selected_sets[self.best_iter]
        self.freq_ = freq

        print('\n===================================')
        print(f'最优迭代: {self.best_iter + 1}')
        print(f'最优变量数: {len(self.best_subset_)}')
        print(f'最小验证集RMSE: {self.val_rmse_history[self.best_iter]:.6f}')
        print('===================================\n')
        if df_train is not None:
            self._save_results(df_train, label_col)
        return self

    def _save_results(self, df_train: pd.DataFrame, label_col: Optional[str] = None):
        if label_col is None:
            col_list = df_train.columns[:-1]
        else:
            col_list = [c for c in df_train.columns if c != label_col]

        X_full = df_train[col_list].values

        if label_col is None:
            y_full = df_train.iloc[:, -1].values
        else:
            y_full = df_train[label_col].values

        W_list = sorted(list(self.best_subset_))
        filter_features = [col_list[i]for i in W_list]

        cars_data = pd.DataFrame(X_full[:, W_list], columns=filter_features)
        cars_data['Label'] = y_full
        cars_data.to_excel('CARS_training_selected.xlsx', index=False)

        selection_matrix = np.array([np.isin(range(self.n_features), s, assume_unique=True) for s in self.selected_sets], dtype=int)
        retention_count = selection_matrix.sum(axis=0)
        retention_rate = retention_count / self.n_iter

        with pd.ExcelWriter(f'CARS_tuning.xlsx') as writer:
            pd.DataFrame({
                "Iteration": range(1, self.n_iter + 1),
                "Val_RMSE": self.val_rmse_history,
                "Num_vars": self.num_vars_history}).to_excel(writer, sheet_name="Val_RMSE_history", index=False)
            pd.DataFrame({
                "Variable": col_list,
                "Retention_count": retention_count.astype(int),
                "Retention_rate": retention_rate}).to_excel(writer, sheet_name="Variable_retention", index=False)
            coef_df = pd.DataFrame(self.coef_history, columns=col_list)
            coef_df.insert(0,"Iteration", range(1, self.n_iter + 1))
            coef_df.to_excel(writer, sheet_name="Coef_history", index=False)
        print("调参过程和最优子集已保存.")

    def plot_diagnostics(self):
        iters = np.arange(1, self.n_iter + 1)
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(iters,self.val_rmse_history, marker='o')
        plt.scatter(self.best_iter + 1, self.val_rmse_history[self.best_iter], s=80)
        plt.xlabel('Iteration')
        plt.ylabel('Validation RMSE')
        plt.title('CARS Validation RMSE')
        plt.grid(True)
        plt.subplot(1, 2, 2)
        plt.plot(iters, self.num_vars_history, marker='o')
        plt.scatter(self.best_iter + 1, self.num_vars_history[self.best_iter], s=80)
        plt.xlabel('Iteration')
        plt.ylabel('Number of variables')
        plt.title('CARS Variable Count')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('CARS_diagnostics.png', dpi=150)
        plt.show()


if __name__ == "__main__":
    pre = 'None'
    train_file = rf"Dataset\Training set.xlsx"
    val_file = rf"Dataset\Val set.xlsx"
    test_file = rf"Dataset\Testing set.xlsx"

    df_train = pd.read_excel(train_file, header=0)
    df_val = pd.read_excel(val_file, header=0)
    df_test = pd.read_excel(test_file, header=0)

    X_train = df_train.iloc[:, :-1].values
    y_train = df_train.iloc[:, -1].values
    X_val = df_val.iloc[:, :-1].values
    y_val = df_val.iloc[:, -1].values
    X_test = df_test.iloc[:, :-1].values
    y_test = df_test.iloc[:, -1].values

    cars = CARS(
        X_train, y_train,
        n_iter=30, n_end=2, n_components_max=20, sample_ratio=0.8, random_state=1, verbose=True)

    cars.fit(X_val, y_val, df_train=df_train, label_col=df_train.columns[-1])

    best_idx = cars.best_subset_
    feature_names = df_train.columns[:-1].tolist()
    best_names = [feature_names[i] for i in best_idx]

    X_train_sel = X_train[:, best_idx]
    X_val_sel = X_val[:, best_idx]
    X_test_sel = X_test[:, best_idx]

    df_train_sel = pd.DataFrame(X_train_sel, columns=best_names)
    df_train_sel['Label'] = y_train
    df_val_sel = pd.DataFrame(X_val_sel, columns=best_names)
    df_val_sel['Label'] = y_val
    df_test_sel = pd.DataFrame(X_test_sel, columns=best_names)
    df_test_sel['Label'] = y_test

    df_train_sel.to_excel(f'CARS_{pre}_training set.xlsx', index=False)
    df_val_sel.to_excel(f'CARS_{pre}_val set.xlsx', index=False)
    df_test_sel.to_excel(f'CARS_{pre}_testing set.xlsx', index=False)

    cars.plot_diagnostics()