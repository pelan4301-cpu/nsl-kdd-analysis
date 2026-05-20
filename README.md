# NSL-KDD 网络入侵检测数据分析

基于 NSL-KDD 数据集的网络入侵检测分析项目，包含完整的探索性数据分析（EDA）、数据预处理、特征工程，以及多种传统机器学习算法的二分类与五分类对比实验。

## 数据集

本项目使用 [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) 数据集，它是经典 KDD Cup 1999 数据集的改进版本，解决了原始数据集中的冗余记录问题。

| 文件 | 记录数 | 说明 |
|------|--------|------|
| `KDDTrain+.txt` | 125,973 | 训练集 |
| `KDDTest+.txt` | 22,544 | 测试集 |

每条记录包含 **41 个特征**、**1 个攻击类型标签** 和 **1 个难度等级**。

### 特征分组

| 分组 | 特征数 | 说明 |
|------|--------|------|
| 基本特征 | 9 | TCP 连接基本属性（持续时间、协议、字节数等） |
| 内容特征 | 13 | 连接内容相关（登录状态、文件操作、shell 等） |
| 流量特征 | 9 | 过去 2 秒内的流量统计 |
| 主机特征 | 10 | 目标主机的历史连接统计 |

### 攻击分类

| 类别 | 说明 | 示例攻击类型 |
|------|------|--------------|
| Normal | 正常流量 | normal |
| DoS | 拒绝服务攻击 | neptune, smurf, back, land, pod, teardrop |
| Probe | 探测攻击 | ipsweep, portsweep, nmap, satan |
| R2L | 远程到本地攻击 | guess_passwd, ftp_write, warezclient |
| U2R | 用户到根权限攻击 | buffer_overflow, rootkit, perl |

> 注意：测试集中包含 17 种训练集中不存在的攻击类型，用于评估模型对未知攻击的泛化能力。

## 项目结构

```
├── main.py                 # 主程序入口
├── requirements.txt        # Python 依赖
├── README.md
├── dataset/
│   ├── KDDTrain+.txt       # 训练集
│   └── KDDTest+.txt        # 测试集
├── src/
│   ├── config.py           # 配置（列名、攻击分类映射、路径）
│   ├── data_loader.py      # 数据加载与预处理
│   ├── eda.py              # 探索性数据分析
│   └── model.py            # 模型训练与评估
└── results/
    └── figures/            # 生成的可视化图表
```

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/your-username/nsl-kdd-analysis.git
cd nsl-kdd-analysis

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 运行分析

```bash
python main.py
```

程序将依次执行：
1. 数据加载与预处理
2. 探索性数据分析（生成 8 张 EDA 图表）
3. 二分类实验（Normal vs Attack，6 种算法对比）
4. 五分类实验（Normal / DoS / Probe / R2L / U2R，6 种算法对比）

所有图表自动保存至 `results/figures/` 目录。

## 分析结果展示

### 探索性数据分析

#### 二分类 / 五分类标签分布

<p align="center">
  <img src="results/figures/01_binary_distribution.png" width="80%">
</p>

<p align="center">
  <img src="results/figures/02_category_distribution.png" width="80%">
</p>

#### 各攻击类型样本分布

<p align="center">
  <img src="results/figures/03_attack_detail.png" width="80%">
</p>

#### 分类特征分布

<p align="center">
  <img src="results/figures/04_categorical_features.png" width="90%">
</p>

#### 数值特征相关性热力图

<p align="center">
  <img src="results/figures/05_correlation_heatmap.png" width="70%">
</p>

#### 正常流量 vs 攻击流量关键特征对比

<p align="center">
  <img src="results/figures/06_feature_boxplots.png" width="90%">
</p>

#### 五类攻击特征均值雷达图

<p align="center">
  <img src="results/figures/07_category_radar.png" width="50%">
</p>

### 模型性能对比

#### 二分类（Normal vs Attack）

<p align="center">
  <img src="results/figures/09_model_comparison_二分类.png" width="80%">
</p>

<p align="center">
  <img src="results/figures/10_confusion_matrix_二分类.png" width="90%">
</p>

#### 五分类（Normal / DoS / Probe / R2L / U2R）

<p align="center">
  <img src="results/figures/09_model_comparison_五分类.png" width="80%">
</p>

<p align="center">
  <img src="results/figures/10_confusion_matrix_五分类.png" width="90%">
</p>

#### 特征重要性

<p align="center">
  <img src="results/figures/11_feature_importance_二分类.png" width="80%">
</p>

### 机器学习模型

| 算法 | 说明 |
|------|------|
| 决策树 | 基线模型，可解释性强 |
| 随机森林 | 集成方法，稳定性好 |
| KNN | 基于距离的分类 |
| 逻辑回归 | 线性分类器 |
| 线性 SVM | 支持向量机 |
| XGBoost | 梯度提升，通常性能最优 |

### 评估指标

- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1 分数 (F1-Score)
- 混淆矩阵
- 特征重要性排序

## 数据预处理流程

```
原始数据 → 添加列名 → 添加分类标签 → 分类特征编码(LabelEncoder) → 数值特征归一化(MinMaxScaler) → 建模
```

## 技术栈

- Python 3.9+
- pandas / numpy — 数据处理
- scikit-learn — 机器学习
- XGBoost — 梯度提升
- matplotlib / seaborn — 数据可视化

## 参考资料

- M. Tavallaee, E. Bagheri, W. Lu, and A. Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set," *IEEE Symposium on Computational Intelligence for Security and Defense Applications*, 2009.
- [NSL-KDD 数据集官方页面](https://www.unb.ca/cic/datasets/nsl.html)
