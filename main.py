"""
NSL-KDD 网络入侵检测数据分析
==============================
主程序入口：依次执行数据加载、探索性分析、二分类和五分类建模。
运行方式：python main.py
"""

import warnings
import os

warnings.filterwarnings("ignore")

from src.config import FIGURES_DIR
from src.data_loader import load_raw_data, add_labels, encode_features, get_xy
from src.eda import run_eda
from src.model import run_classification


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── 1. 加载数据 ──
    print("=" * 60)
    print("第一步：加载数据")
    print("=" * 60)
    train_raw, test_raw = load_raw_data()
    train_raw = add_labels(train_raw)
    test_raw = add_labels(test_raw)
    print(f"训练集: {train_raw.shape}, 测试集: {test_raw.shape}")

    # ── 2. 探索性数据分析 ──
    print()
    run_eda(train_raw, test_raw)

    # ── 3. 特征工程 ──
    print("\n" + "=" * 60)
    print("特征工程：编码 + 归一化")
    print("=" * 60)
    train_enc, test_enc, feature_cols, _, _ = encode_features(train_raw, test_raw)
    print(f"特征数: {len(feature_cols)}")

    # ── 4. 二分类 ──
    X_train, y_train = get_xy(train_enc, feature_cols, "binary_label")
    X_test, y_test = get_xy(test_enc, feature_cols, "binary_label")
    run_classification(X_train, y_train, X_test, y_test, feature_cols, "二分类")

    # ── 5. 五分类 ──
    X_train, y_train = get_xy(train_enc, feature_cols, "category")
    X_test, y_test = get_xy(test_enc, feature_cols, "category")
    run_classification(X_train, y_train, X_test, y_test, feature_cols, "五分类")

    print("\n" + "=" * 60)
    print("全部分析完成！")
    print(f"图表保存位置: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
