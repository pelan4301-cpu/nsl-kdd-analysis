"""模型训练与评估"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import LabelEncoder, label_binarize

from src.config import FIGURES_DIR, CATEGORY_ORDER

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def get_models():
    """获取所有待评估的模型"""
    return {
        "决策树": DecisionTreeClassifier(max_depth=20, random_state=42),
        "随机森林": RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "逻辑回归": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        "线性SVM": LinearSVC(max_iter=2000, random_state=42, dual=True),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, eval_metric="logloss",
        ),
    }


def train_and_evaluate(models, X_train, y_train, X_test, y_test, task_name):
    """训练并评估所有模型，返回结果汇总表"""
    results = []

    for name, model in models.items():
        print(f"  训练 {name}...")
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        start = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start

        avg = "weighted"
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
        rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)

        results.append({
            "模型": name,
            "准确率": acc,
            "精确率": prec,
            "召回率": rec,
            "F1分数": f1,
            "训练时间(秒)": round(train_time, 2),
            "预测时间(秒)": round(pred_time, 2),
            "model": model,
            "y_pred": y_pred,
        })

        print(f"    准确率={acc:.4f}  F1={f1:.4f}  "
              f"训练={train_time:.1f}s  预测={pred_time:.1f}s")

    return results


def plot_model_comparison(results, task_name):
    """模型性能对比柱状图"""
    metrics = ["准确率", "精确率", "召回率", "F1分数"]
    df = pd.DataFrame([{k: r[k] for k in ["模型"] + metrics} for r in results])

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    width = 0.18

    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i * width, df[metric], width, label=metric)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", fontsize=7, rotation=0)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df["模型"], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("分数")
    ax.set_title(f"{task_name} - 模型性能对比", fontsize=14)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    filename = f"09_model_comparison_{task_name}.png"
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results, labels, task_name):
    """混淆矩阵热力图"""
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, r in enumerate(results):
        cm = confusion_matrix(r["y_test"], r["y_pred"], labels=labels)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=axes[i],
                    cbar_kws={"format": "%.0f%%"})
        axes[i].set_title(f"{r['模型']} (准确率={r['准确率']:.4f})", fontsize=11)
        axes[i].set_ylabel("真实标签")
        axes[i].set_xlabel("预测标签")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{task_name} - 混淆矩阵 (%)", fontsize=16, y=1.02)
    fig.tight_layout()
    filename = f"10_confusion_matrix_{task_name}.png"
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(results, feature_names, task_name):
    """特征重要性 (随机森林 / XGBoost)"""
    tree_models = [(r["模型"], r["model"]) for r in results
                   if hasattr(r["model"], "feature_importances_")]
    if not tree_models:
        return

    fig, axes = plt.subplots(1, len(tree_models), figsize=(8 * len(tree_models), 8))
    if len(tree_models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, tree_models):
        importances = model.feature_importances_
        indices = np.argsort(importances)[-15:]
        ax.barh(range(len(indices)), importances[indices],
                color=sns.color_palette("viridis", len(indices)))
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
        ax.set_title(f"{name} - Top 15 特征重要性", fontsize=12)
        ax.set_xlabel("重要性")

    fig.suptitle(f"{task_name} - 特征重要性", fontsize=16, y=1.02)
    fig.tight_layout()
    filename = f"11_feature_importance_{task_name}.png"
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_classification(X_train, y_train, X_test, y_test, feature_names, task_name):
    """执行完整的分类实验"""
    print(f"\n{'=' * 60}")
    print(f"{task_name}")
    print(f"{'=' * 60}")

    le = LabelEncoder()
    le.fit(np.concatenate([y_train, y_test]))
    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    all_labels = list(le.classes_)
    if set(all_labels) == set(CATEGORY_ORDER):
        labels = CATEGORY_ORDER
    else:
        labels = sorted(all_labels)
    print(f"类别: {labels}")
    print(f"训练集: {len(y_train)}, 测试集: {len(y_test)}")

    models = get_models()
    results = train_and_evaluate(models, X_train, y_train_enc, X_test, y_test_enc, task_name)

    for r in results:
        r["y_pred"] = le.inverse_transform(r["y_pred"])

    for r in results:
        r["y_test"] = y_test

    print(f"\n--- {task_name} 模型性能汇总 ---")
    summary = pd.DataFrame([{k: r[k] for k in
                             ["模型", "准确率", "精确率", "召回率", "F1分数",
                              "训练时间(秒)", "预测时间(秒)"]}
                            for r in results])
    print(summary.to_string(index=False))

    print("\n生成图表...")
    plot_model_comparison(results, task_name)
    plot_confusion_matrices(results, labels, task_name)
    plot_feature_importance(results, feature_names, task_name)

    best = max(results, key=lambda r: r["F1分数"])
    print(f"\n最佳模型: {best['模型']} (F1={best['F1分数']:.4f})")
    print(f"\n{best['模型']} 详细分类报告:")
    print(classification_report(y_test, best["y_pred"], zero_division=0))

    return results
