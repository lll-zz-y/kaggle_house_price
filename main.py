import numpy as np
import pandas as pd
import gc
import warnings

warnings.filterwarnings('ignore')

DATA_DIR = 'data/'
SEED = 42


def load_data():
    train = pd.read_csv(DATA_DIR + 'train.csv')
    test = pd.read_csv(DATA_DIR + 'test.csv')
    train_id = train['Id'].values
    test_id = test['Id'].values
    y_train = np.log1p(train['SalePrice'].values)
    all_data = pd.concat((train.drop(['Id', 'SalePrice'], axis=1),
                          test.drop(['Id'], axis=1)), axis=0, sort=False).reset_index(drop=True)
    n_train = train.shape[0]
    del train, test
    gc.collect()
    return all_data, y_train, train_id, test_id, n_train


def drop_outliers(all_data, y_train, n_train):
    grlivarea = all_data.iloc[:n_train]['GrLivArea'].values
    saleprice = np.expm1(y_train)
    outlier_mask = (grlivarea > 4000) & (saleprice < 300000)
    outlier_idx = np.where(outlier_mask)[0]
    print(f'删除异常点: {list(outlier_idx)}')
    keep_idx = np.array([i for i in range(n_train) if i not in outlier_idx])
    y_train = y_train[keep_idx]
    n_train = len(keep_idx)
    all_data = all_data.drop(outlier_idx).reset_index(drop=True)
    return all_data, y_train, n_train


def fill_missing(all_data):
    none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
                 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                 'MasVnrType']
    for col in none_cols:
        all_data[col] = all_data[col].fillna('None')

    zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars',
                 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
    for col in zero_cols:
        all_data[col] = all_data[col].fillna(0)

    all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
        lambda x: x.fillna(x.median()))

    mode_cols = ['MSZoning', 'Functional', 'Electrical', 'KitchenQual',
                 'Exterior1st', 'Exterior2nd', 'SaleType', 'Utilities']
    for col in mode_cols:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

    for col in all_data.columns:
        if all_data[col].isnull().sum() > 0:
            if all_data[col].dtype == 'object':
                all_data[col] = all_data[col].fillna(all_data[col].mode()[0])
            else:
                all_data[col] = all_data[col].fillna(all_data[col].median())

    remaining = all_data.isnull().sum().sum()
    print(f'缺失值填充完毕，剩余缺失: {remaining}')
    return all_data


def label_encode(all_data):
    quality_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}
    quality_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond',
                    'HeatingQC', 'KitchenQual', 'FireplaceQu',
                    'GarageQual', 'GarageCond', 'PoolQC']
    for col in quality_cols:
        all_data[col] = all_data[col].map(quality_map).fillna(0).astype(int)

    all_data['BsmtExposure'] = all_data['BsmtExposure'].map(
        {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, 'None': 0}).fillna(0).astype(int)

    bsmt_fin_map = {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'None': 0}
    all_data['BsmtFinType1'] = all_data['BsmtFinType1'].map(bsmt_fin_map).fillna(0).astype(int)
    all_data['BsmtFinType2'] = all_data['BsmtFinType2'].map(bsmt_fin_map).fillna(0).astype(int)

    all_data['GarageFinish'] = all_data['GarageFinish'].map(
        {'Fin': 3, 'RFn': 2, 'Unf': 1, 'None': 0}).fillna(0).astype(int)

    all_data['Fence'] = all_data['Fence'].map(
        {'GdPrv': 4, 'MnPrv': 3, 'GdWo': 2, 'MnWw': 1, 'None': 0}).fillna(0).astype(int)

    all_data['LandSlope'] = all_data['LandSlope'].map(
        {'Sev': 2, 'Mod': 1, 'Gtl': 0}).fillna(0).astype(int)

    all_data['LotShape'] = all_data['LotShape'].map(
        {'IR3': 3, 'IR2': 2, 'IR1': 1, 'Reg': 0}).fillna(0).astype(int)

    all_data['Functional'] = all_data['Functional'].map(
        {'Sal': 0, 'Sev': 1, 'Maj2': 2, 'Maj1': 3, 'Mod': 4, 'Min2': 5, 'Min1': 6, 'Typ': 7}
    ).fillna(7).astype(int)

    all_data['Street'] = all_data['Street'].map({'Grvl': 0, 'Pave': 1}).fillna(0).astype(int)
    all_data['PavedDrive'] = all_data['PavedDrive'].map({'N': 0, 'P': 1, 'Y': 2}).fillna(0).astype(int)
    all_data['CentralAir'] = all_data['CentralAir'].map({'N': 0, 'Y': 1}).fillna(0).astype(int)

    all_data['MiscFeature'] = all_data['MiscFeature'].map(
        {'Elev': 5, 'Gar2': 4, 'Othr': 3, 'Shed': 2, 'TenC': 1, 'None': 0}).fillna(0).astype(int)
    all_data['Alley'] = all_data['Alley'].map(
        {'Grvl': 1, 'Pave': 2, 'None': 0}).fillna(0).astype(int)

    cat_cols = all_data.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        vals = all_data[col].unique()
        val_map = {v: i for i, v in enumerate(vals)}
        all_data[col] = all_data[col].map(val_map).astype(int)

    return all_data


def feature_engineering(all_data):
    all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
    all_data['TotalBath'] = (all_data['FullBath'] + 0.5 * all_data['HalfBath'] +
                             all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath'])
    all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + all_data['EnclosedPorch'] +
                                all_data['3SsnPorch'] + all_data['ScreenPorch'] +
                                all_data['WoodDeckSF'])
    all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
    all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
    all_data['GarageAge'] = all_data['YrSold'] - all_data['GarageYrBlt']
    all_data['GarageAge'] = all_data['GarageAge'].apply(lambda x: 0 if x < 0 else x)
    all_data['IsNew'] = (all_data['YearBuilt'] == all_data['YrSold']).astype(int)
    all_data['IsRemod'] = (all_data['YearRemodAdd'] != all_data['YearBuilt']).astype(int)

    all_data['HasPool'] = (all_data['PoolArea'] > 0).astype(int)
    all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)
    all_data['HasBsmt'] = (all_data['TotalBsmtSF'] > 0).astype(int)
    all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)
    all_data['Has2ndFlr'] = (all_data['2ndFlrSF'] > 0).astype(int)
    all_data['HasMasVnr'] = (all_data['MasVnrArea'] > 0).astype(int)
    all_data['HasWoodDeck'] = (all_data['WoodDeckSF'] > 0).astype(int)
    all_data['HasOpenPorch'] = (all_data['OpenPorchSF'] > 0).astype(int)
    all_data['HasEnclosedPorch'] = (all_data['EnclosedPorch'] > 0).astype(int)

    all_data['TotalArea'] = all_data['GrLivArea'] + all_data['TotalBsmtSF']
    all_data['Qual_GrLiv'] = all_data['OverallQual'] * all_data['GrLivArea']
    all_data['Qual_TotalSF'] = all_data['OverallQual'] * all_data['TotalSF']

    all_data.drop(['Utilities', 'Street', 'PoolQC', 'PoolArea'], axis=1, inplace=True, errors='ignore')

    return all_data


def skew_transform(all_data):
    numeric_cols = all_data.select_dtypes(include='number').columns
    skewness = all_data[numeric_cols].apply(lambda x: float(pd.Series(x).skew())).abs()
    skew_cols = skewness[skewness > 0.75].index.tolist()
    print(f'偏度>0.75的特征数: {len(skew_cols)}')
    for col in skew_cols:
        all_data[col] = np.log1p(all_data[col])
    return all_data


def preprocess():
    print('=== 加载数据 ===')
    all_data, y_train, train_id, test_id, n_train = load_data()

    print('\n=== 删除异常点 ===')
    all_data, y_train, n_train = drop_outliers(all_data, y_train, n_train)

    print('\n=== 缺失值填充 ===')
    all_data = fill_missing(all_data)

    print('\n=== Label Encoding ===')
    all_data = label_encode(all_data)

    print('\n=== 特征工程 ===')
    all_data = feature_engineering(all_data)

    print('\n=== 偏度变换 ===')
    all_data = skew_transform(all_data)

    X_train = all_data.iloc[:n_train].values.astype(np.float64)
    X_test = all_data.iloc[n_train:].values.astype(np.float64)
    del all_data
    gc.collect()

    print(f'\n最终: X_train {X_train.shape}, X_test {X_test.shape}, y_train {y_train.shape}')
    return X_train, y_train, X_test, train_id, test_id


def standardize(X_tr, X_val, X_test):
    mu = X_tr.mean(axis=0)
    sigma = X_tr.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    X_tr_n = (X_tr - mu) / sigma
    X_val_n = (X_val - mu) / sigma
    X_test_n = (X_test - mu) / sigma
    ones_tr = np.ones((X_tr_n.shape[0], 1))
    ones_val = np.ones((X_val_n.shape[0], 1))
    ones_test = np.ones((X_test_n.shape[0], 1))
    return (np.hstack([X_tr_n, ones_tr]),
            np.hstack([X_val_n, ones_val]),
            np.hstack([X_test_n, ones_test]))


def ridge_fit(X, y, alpha):
    n, d = X.shape
    penalty = alpha * np.eye(d)
    penalty[-1, -1] = 0.0
    A = X.T @ X / n + penalty
    b = X.T @ y / n
    w = np.linalg.solve(A, b)
    return w


def ridge_predict(X, w):
    return X @ w


def kfold_split(n, n_folds=5, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
    fold_sizes[:n % n_folds] += 1
    current = 0
    folds = []
    for size in fold_sizes:
        val_idx = idx[current:current + size]
        tr_idx = np.concatenate([idx[:current], idx[current + size:]])
        folds.append((tr_idx, val_idx))
        current += size
    return folds


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def train_stacking(X_train, y_train, X_test, n_folds=5):
    folds = kfold_split(len(y_train), n_folds, SEED)
    n_test = X_test.shape[0]

    configs = [
        ('ridge_a0.01', 0.01),
        ('ridge_a0.1', 0.1),
        ('ridge_a1', 1.0),
        ('ridge_a10', 10.0),
        ('ridge_a100', 100.0),
    ]
    model_names = [c[0] for c in configs]
    n_models = len(configs)

    oof_preds = np.zeros((len(y_train), n_models))
    test_preds = np.zeros((n_test, n_models))

    for i, (name, alpha) in enumerate(configs):
        print(f'\n--- 训练 {name} (alpha={alpha}) ---')
        fold_scores = []

        for fold, (tr_idx, val_idx) in enumerate(folds):
            X_tr, X_val, X_te = standardize(
                X_train[tr_idx], X_train[val_idx], X_test)
            y_tr = y_train[tr_idx]
            y_val = y_train[val_idx]

            w = ridge_fit(X_tr, y_tr, alpha)
            val_pred = ridge_predict(X_val, w)
            test_pred = ridge_predict(X_te, w)

            oof_preds[val_idx, i] = val_pred
            test_preds[:, i] += test_pred / n_folds

            fold_rmse = rmse(y_val, val_pred)
            fold_scores.append(fold_rmse)
            print(f'  Fold {fold+1}: RMSE = {fold_rmse:.6f}')

            del w, X_tr, X_val, X_te
            gc.collect()

        oof_rmse = rmse(y_train, oof_preds[:, i])
        print(f'  OOF RMSE = {oof_rmse:.6f}')

    return oof_preds, test_preds, model_names


def stacking_meta(oof_preds, test_preds, y_train, n_folds=5):
    print('\n=== 加权平均融合 ===')
    n_models = oof_preds.shape[1]
    best_rmse = 999
    best_weights = None

    for a in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        weights = np.exp(-a * np.array([0.01, 0.1, 1.0, 10.0, 100.0]))
        weights = weights / weights.sum()
        avg_pred = oof_preds @ weights
        r = rmse(y_train, avg_pred)
        if r < best_rmse:
            best_rmse = r
            best_weights = weights.copy()

    weights_equal = np.ones(n_models) / n_models
    avg_pred = oof_preds @ weights_equal
    r_equal = rmse(y_train, avg_pred)
    if r_equal < best_rmse:
        best_rmse = r_equal
        best_weights = weights_equal

    single_rmses = [rmse(y_train, oof_preds[:, i]) for i in range(n_models)]
    best_single_idx = np.argmin(single_rmses)
    if single_rmses[best_single_idx] < best_rmse:
        best_rmse = single_rmses[best_single_idx]
        best_weights = np.zeros(n_models)
        best_weights[best_single_idx] = 1.0

    print(f'最佳权重: {best_weights}')
    print(f'最佳OOF RMSE = {best_rmse:.6f}')

    final_log_pred = test_preds @ best_weights
    return final_log_pred, best_rmse


def main():
    X_train, y_train, X_test, train_id, test_id = preprocess()

    oof_preds, test_preds, model_names = train_stacking(X_train, y_train, X_test, n_folds=5)

    print('\n=== 各模型单独OOF RMSE ===')
    for i, name in enumerate(model_names):
        r = rmse(y_train, oof_preds[:, i])
        print(f'  {name:15s}: {r:.6f}')

    final_log_pred, meta_rmse = stacking_meta(oof_preds, test_preds, y_train)

    final_pred = np.expm1(final_log_pred)
    final_pred = np.clip(final_pred, 0, None)

    submission = pd.DataFrame({'Id': test_id.astype(int), 'SalePrice': final_pred})
    submission.to_csv('submission.csv', index=False)
    print(f'\n=== 提交文件已保存: submission.csv ===')
    print(f'融合RMSE (log): {meta_rmse:.6f}')
    print(f'预测价格范围: [{final_pred.min():.0f}, {final_pred.max():.0f}]')
    print(f'预测价格均值: {final_pred.mean():.0f}')


if __name__ == '__main__':
    main()
