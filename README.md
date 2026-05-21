# House Prices: Advanced Regression Techniques

Kaggle 竞赛项目——基于 Ames 房屋特征预测销售价格 SalePrice，评估指标为对数均方根误差（Log-RMSE）。

## 项目结构

```
house-prices/
├── data/
│   ├── train.csv              # 训练集 (1460×81)
│   ├── test.csv               # 测试集 (1459×80)
│   ├── data_description.txt   # 特征说明文档
│   └── sample_submission.csv  # 提交样例
├── main.py                    # 纯 numpy 实现版本（沙箱可用）
├── main_full.py               # 完整版（sklearn + LightGBM + Stacking）
├── submission.csv             # main.py 输出
├── submission_full.csv        # main_full.py 输出
└── README.md
```

## 环境要求

**main.py（轻量版）：**
- Python 3.8+
- numpy
- pandas

**main_full.py（完整版）：**
- Python 3.8+
- numpy, pandas, scipy
- scikit-learn >= 1.0
- lightgbm >= 3.0

安装依赖：
```bash
pip install numpy pandas scipy scikit-learn lightgbm
```

## 使用方法

```bash
# 轻量版（纯 numpy Ridge，无需 sklearn）
python main.py

# 完整版（推荐，Ridge + Lasso + ElasticNet + LightGBM + Stacking）
python main_full.py
```

运行后生成 `submission.csv` 或 `submission_full.csv`，直接上传 Kaggle 提交。

## 方法概述

### 数据预处理

| 步骤 | 说明 |
|------|------|
| 删除异常点 | 移除 GrLivArea > 4000 且 SalePrice < 300000 的 2 个样本（SaleCondition=Partial，非正常交易） |
| 缺失值填充 | "不存在"类缺失填 None/0；LotFrontage 按 Neighborhood 中位数填充；其余用众数/中位数 |
| 有序编码 | Ex/Gd/TA/Fa/Po/Na 手动映射为数值（如 BsmtQual: Ex→5, Gd→4, ...） |
| 特征工程 | 构造 TotalSF, TotalBath, HouseAge, Qual×GrLiv 等组合特征及 Has 系列二值特征 |
| 偏度修正 | 对偏度 > 0.75 的数值特征做 Box-Cox（λ=0.15）或 log1p 变换 |
| 标准化 | RobustScaler（基于中位数和 IQR，对异常值鲁棒） |

### 建模策略

```
第 1 层（基模型，10 折 CV）：
  ├── Ridge (alpha=10)         → 线性关系建模
  ├── Lasso (alpha=0.0005)     → 自动特征选择
  ├── ElasticNet (α=0.0005, l1=0.9) → 折中正则化
  └── LightGBM                 → 非线性交互捕捉

第 2 层（元模型）：
  └── Ridge (alpha=10) 融合 OOF 预测 → 最终预测
```

**Stacking 流程**：每个基模型 10 折 CV 产生 OOF 预测作为元特征，用 Ridge 元模型在 OOF 上训练，避免信息泄露。

### 目标变量处理

训练时对 SalePrice 取 `log1p` 变换，与 Log-RMSE 评估指标完全匹配；预测时用 `expm1` 还原。

## 实验结果

| 方案 | CV RMSE (log) | LB Score | 说明 |
|------|:---:|:---:|------|
| main.py (纯 numpy Ridge) | 0.1207 | - | 5 个不同 alpha 的 Ridge 加权平均 |
| main_full.py v1 | 0.1157 | 0.12410 | 5 折 CV，LightGBM 正则化不足导致过拟合 |
| main_full.py v2 | ~0.117 | 待提交 | 10 折 CV + 强正则化，降低 CV-LB 差距 |

## 过拟合分析与调优

CV 0.1157 → LB 0.1241 差距 0.008，主要过拟合来源：

1. **LightGBM 过拟合**：n_estimators=3000 在小数据上过度拟合 → 改为 lr=0.01 + n_est=5000 + early_stopping
2. **元模型过拟合**：5 折 OOF 仅 1160 个 meta 样本 → 改为 10 折 + meta alpha 1→10
3. **树模型复杂度**：num_leaves=5, max_depth=4 过深 → 改为 4 和 3，min_child_samples 10→20

## 优化方向

按投入产出比排序：

1. **加 CatBoost**：43 个类别特征天然适配，ordered encoding 避免目标泄露
2. **目标编码**：对 Neighborhood 等高基数特征用同类别均价（需在 CV 循环内计算）
3. **更多交互特征**：OverallQual × TotalBath, GarageArea × GarageCars 等
4. **超参搜索**：Optuna 贝叶斯优化各模型超参
5. **两层 Stacking**：第 2 层加入原始特征再训练一轮

## 关键洞察

- **对数变换匹配指标**：优化 log 空间 MSE = 优化 Log-RMSE，这是本题最重要的建模决策
- **异常值删除**：GrLivArea vs SalePrice 散点图中，2 个大面积低价点（Partial 交易）严重拉偏回归线
- **线性+树模型互补**：Ridge 擅长线性趋势外推，LightGBM 擅长非线性交互，Stacking 自适应加权
- **小数据防过拟合**：1460 条数据上，简单+正则化 > 复杂+欠正则化
