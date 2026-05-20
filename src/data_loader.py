"""数据加载与预处理"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.config import (
    TRAIN_FILE, TEST_FILE, COLUMN_NAMES,
    ATTACK_CATEGORY, CATEGORICAL_FEATURES,
)


def load_raw_data():
    """加载原始数据并添加列名"""
    train = pd.read_csv(TRAIN_FILE, header=None, names=COLUMN_NAMES)
    test = pd.read_csv(TEST_FILE, header=None, names=COLUMN_NAMES)
    return train, test


def add_labels(df):
    """添加二分类和五分类标签"""
    df["binary_label"] = df["label"].apply(lambda x: "Normal" if x == "normal" else "Attack")
    df["category"] = df["label"].map(ATTACK_CATEGORY).fillna("Unknown")
    return df


def encode_features(train, test):
    """对分类特征进行 Label Encoding，对数值特征进行 Min-Max 归一化"""
    train = train.copy()
    test = test.copy()

    encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        le.fit(pd.concat([train[col], test[col]], axis=0))
        train[col] = le.transform(train[col])
        test[col] = le.transform(test[col])
        encoders[col] = le

    feature_cols = [c for c in train.columns if c not in
                    ["label", "difficulty", "binary_label", "category"]]

    scaler = MinMaxScaler()
    train[feature_cols] = scaler.fit_transform(train[feature_cols])
    test[feature_cols] = scaler.transform(test[feature_cols])

    return train, test, feature_cols, encoders, scaler


def get_xy(df, feature_cols, label_col):
    """提取特征矩阵和标签向量"""
    X = df[feature_cols].values
    y = df[label_col].values
    return X, y


def prepare_data():
    """完整的数据准备流程，返回可直接建模的数据"""
    train_raw, test_raw = load_raw_data()
    train_raw = add_labels(train_raw)
    test_raw = add_labels(test_raw)

    train_enc, test_enc, feature_cols, encoders, scaler = encode_features(
        train_raw, test_raw
    )

    return {
        "train_raw": train_raw,
        "test_raw": test_raw,
        "train_enc": train_enc,
        "test_enc": test_enc,
        "feature_cols": feature_cols,
        "encoders": encoders,
        "scaler": scaler,
    }
