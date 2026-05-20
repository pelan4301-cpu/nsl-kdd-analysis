"""探索性数据分析 (EDA)"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

from src.config import (
    FIGURES_DIR, CATEGORICAL_FEATURES, CATEGORY_ORDER,
    BASIC_FEATURES, CONTENT_FEATURES, TRAFFIC_FEATURES, HOST_FEATURES,
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "Normal": "#2ecc71", "DoS": "#e74c3c", "Probe": "#3498db",
    "R2L": "#f39c12", "U2R": "#9b59b6", "Attack": "#e74c3c",
}


def save_fig(fig, name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_dataset_overview(train, test):
    """打印数据集基本信息"""
    print("=" * 60)
    print("数据集概览")
    print("=" * 60)
    print(f"训练集: {train.shape[0]} 条记录, {train.shape[1]} 个字段")
    print(f"测试集: {test.shape[0]} 条记录, {test.shape[1]} 个字段")
    print(f"\n训练集攻击类型数: {train['label'].nunique()}")
    print(f"测试集攻击类型数: {test['label'].nunique()}")

    test_only = set(test["label"].unique()) - set(train["label"].unique())
    if test_only:
        print(f"仅在测试集中出现的攻击类型 ({len(test_only)}): {sorted(test_only)}")

    print(f"\n训练集数值特征统计:")
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "difficulty"]
    print(train[numeric_cols].describe().round(2).to_string())


def plot_binary_distribution(train, test):
    """二分类标签分布"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (df, title) in zip(axes, [(train, "训练集"), (test, "测试集")]):
        counts = df["binary_label"].value_counts()
        colors = [COLORS[l] for l in counts.index]
        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white")
        ax.set_title(f"{title} - 二分类分布", fontsize=14)
        ax.set_ylabel("样本数")
        for bar, v in zip(bars, counts.values):
            pct = v / len(df) * 100
            ax.text(bar.get_x() + bar.get_width() / 2, v + len(df) * 0.01,
                    f"{v:,}\n({pct:.1f}%)", ha="center", fontsize=10)

    fig.suptitle("正常流量 vs 攻击流量分布", fontsize=16, y=1.02)
    fig.tight_layout()
    save_fig(fig, "01_binary_distribution.png")


def plot_category_distribution(train, test):
    """五分类标签分布"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (df, title) in zip(axes, [(train, "训练集"), (test, "测试集")]):
        counts = df["category"].value_counts().reindex(CATEGORY_ORDER).dropna()
        colors = [COLORS[c] for c in counts.index]
        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white")
        ax.set_title(f"{title} - 五分类分布", fontsize=14)
        ax.set_ylabel("样本数")
        ax.set_yscale("log")
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.2,
                    f"{int(v):,}", ha="center", fontsize=9)

    fig.suptitle("五类攻击分布 (对数刻度)", fontsize=16, y=1.02)
    fig.tight_layout()
    save_fig(fig, "02_category_distribution.png")


def plot_attack_detail(train):
    """训练集各攻击类型详细分布"""
    counts = train["label"].value_counts()
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = sns.color_palette("husl", len(counts))
    bars = ax.barh(range(len(counts)), counts.values, color=colors)
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(counts.index, fontsize=9)
    ax.set_xlabel("样本数")
    ax.set_title("训练集 - 各攻击类型样本数", fontsize=14)
    ax.set_xscale("log")
    for bar, v in zip(bars, counts.values):
        ax.text(v * 1.1, bar.get_y() + bar.get_height() / 2,
                f"{v:,}", va="center", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "03_attack_detail.png")


def plot_protocol_service_flag(train):
    """协议、服务、标志位分布"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = ["协议类型", "服务类型 (Top 15)", "连接标志"]

    for ax, col, title in zip(axes, CATEGORICAL_FEATURES, titles):
        if col == "service":
            counts = train[col].value_counts().head(15)
        else:
            counts = train[col].value_counts()
        ax.barh(range(len(counts)), counts.values, color=sns.color_palette("Set2", len(counts)))
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels(counts.index)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("样本数")

    fig.suptitle("分类特征分布", fontsize=16, y=1.02)
    fig.tight_layout()
    save_fig(fig, "04_categorical_features.png")


def plot_correlation_heatmap(train):
    """数值特征相关性热力图"""
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "difficulty"]
    corr = train[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0,
                ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, vmin=-1, vmax=1,
                xticklabels=True, yticklabels=True)
    ax.set_title("数值特征相关性热力图", fontsize=16, pad=20)
    ax.tick_params(axis="both", labelsize=7)
    fig.tight_layout()
    save_fig(fig, "05_correlation_heatmap.png")


def plot_feature_boxplots(train):
    """正常 vs 攻击流量的关键特征箱线图"""
    key_features = ["duration", "src_bytes", "dst_bytes", "count",
                    "srv_count", "dst_host_count", "dst_host_srv_count"]
    plot_data = train[key_features + ["binary_label"]].copy()

    for col in key_features:
        plot_data[col] = np.log1p(plot_data[col])

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for i, col in enumerate(key_features):
        sns.boxplot(data=plot_data, x="binary_label", y=col, ax=axes[i],
                    palette={"Normal": COLORS["Normal"], "Attack": COLORS["Attack"]},
                    fliersize=1)
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("log(1+x)")

    axes[-1].axis("off")
    fig.suptitle("正常流量 vs 攻击流量关键特征对比 (log变换)", fontsize=16, y=1.02)
    fig.tight_layout()
    save_fig(fig, "06_feature_boxplots.png")


def plot_category_radar(train):
    """五类攻击的特征均值雷达图"""
    rate_features = [
        "serror_rate", "rerror_rate", "same_srv_rate",
        "diff_srv_rate", "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate", "dst_host_serror_rate",
        "dst_host_rerror_rate",
    ]

    means = train.groupby("category")[rate_features].mean()
    means = means.reindex(CATEGORY_ORDER).dropna()

    angles = np.linspace(0, 2 * np.pi, len(rate_features), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for cat in means.index:
        values = means.loc[cat].tolist()
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=1.5, label=cat, color=COLORS[cat])
        ax.fill(angles, values, alpha=0.1, color=COLORS[cat])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(rate_features, fontsize=8)
    ax.set_title("五类攻击特征均值雷达图", fontsize=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    save_fig(fig, "07_category_radar.png")


def plot_difficulty_distribution(train, test):
    """难度等级分布"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (df, title) in zip(axes, [(train, "训练集"), (test, "测试集")]):
        for cat in CATEGORY_ORDER:
            subset = df[df["category"] == cat]["difficulty"]
            if len(subset) > 0:
                ax.hist(subset, bins=21, alpha=0.5, label=cat,
                        color=COLORS[cat], density=True)
        ax.set_title(f"{title} - 难度等级分布", fontsize=14)
        ax.set_xlabel("难度等级")
        ax.set_ylabel("密度")
        ax.legend()

    fig.tight_layout()
    save_fig(fig, "08_difficulty_distribution.png")


def run_eda(train, test):
    """执行全部 EDA 分析"""
    print_dataset_overview(train, test)
    print("\n生成可视化图表...")

    plot_binary_distribution(train, test)
    print("  [1/8] 二分类分布图")

    plot_category_distribution(train, test)
    print("  [2/8] 五分类分布图")

    plot_attack_detail(train)
    print("  [3/8] 攻击类型详细分布图")

    plot_protocol_service_flag(train)
    print("  [4/8] 分类特征分布图")

    plot_correlation_heatmap(train)
    print("  [5/8] 相关性热力图")

    plot_feature_boxplots(train)
    print("  [6/8] 特征箱线图")

    plot_category_radar(train)
    print("  [7/8] 雷达图")

    plot_difficulty_distribution(train, test)
    print("  [8/8] 难度等级分布图")

    print(f"\n所有图表已保存至 {FIGURES_DIR}")
