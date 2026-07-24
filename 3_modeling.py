# -*- coding: utf-8 -*-
"""
任务(3): 人口增长率影响因素建模
Pearson相关 → 线性回归 → 随机森林 → 识别关键因素
注意: 自然增长率仅2021-2024有实际数据，样本量有限
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_config import *

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score


def load_data():
    filepath = os.path.join(OUTPUT_DIR, 'cleaned_city_data.csv')
    return pd.read_csv(filepath, encoding='utf-8-sig')


# ============================================================
# 准备建模数据
# ============================================================

def prepare_model_data(df):
    """选取特征和目标，剔除所有含NaN的行"""
    # 特征
    feature_cols = [
        '人均GDP(元)',
        '城镇化率(%)',
        '城镇居民可支配收入(元)',
        '农村居民可支配收入(元)',
        '每千人床位数',
        '每千人医生数',
        '每千人中学生在校生',
        '65岁以上比重(%)',
        '城乡收入比',
    ]
    feature_labels = [
        '人均GDP', '城镇化率', '城镇收入', '农村收入',
        '医疗(床位)', '医疗(医生)', '教育资源',
        '老龄化', '城乡收入差距',
    ]

    target = '自然增长率(‰)'

    # 只保留存在的特征列
    use_cols = []
    use_labels = []
    for i in range(len(feature_cols)):
        col = feature_cols[i]
        if col in df.columns:
            use_cols.append(col)
            use_labels.append(feature_labels[i])

    # 提取数据，剔除NaN行
    cols_needed = [target] + use_cols
    model_df = df[['地区', '年份'] + cols_needed].dropna()

    X = model_df[use_cols].values
    y = model_df[target].values

    print(f"  目标变量: {target}")
    print(f"  特征数: {len(use_cols)}")
    print(f"  有效样本: {len(y)} 条")
    print(f"  涉及年份: {sorted(model_df['年份'].unique())}")
    print(f"  说明: 2020年因七普无地级市出生/死亡数据；抚州2015-2017年数据未发布")

    return X, y, use_cols, use_labels, model_df


# ============================================================
# 1. Pearson 相关性
# ============================================================

def pearson_analysis(df, use_cols, use_labels, target):
    print("\n--- 1. Pearson 相关性 ---")
    results = []
    for col, label in zip(use_cols, use_labels):
        r = df[col].corr(df[target])
        results.append({'label': label, 'r': r})

    # 按绝对值从大到小排序
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            if abs(results[j]['r']) > abs(results[i]['r']):
                results[i], results[j] = results[j], results[i]

    for item in results:
        r = item['r']
        if abs(r) > 0.6:
            s = "强"
        elif abs(r) > 0.3:
            s = "中等"
        else:
            s = "弱"
        d = "正相关" if r > 0 else "负相关"
        print(f"  {item['label']:10s}: r={r:+.4f} ({d}, {s})")

    return results


# ============================================================
# 2. 回归分析
# ============================================================

def regression_analysis(X, y, use_labels):
    print("\n--- 2. 回归分析 ---")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # 线性回归
    lr = LinearRegression()
    lr.fit(Xs, y)
    lr_r2 = cross_val_score(lr, Xs, y, cv=3, scoring='r2').mean()

    # Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(Xs, y)
    ridge_r2 = cross_val_score(ridge, Xs, y, cv=3, scoring='r2').mean()

    # Lasso
    lasso = Lasso(alpha=0.1, max_iter=5000)
    lasso.fit(Xs, y)
    lasso_r2 = cross_val_score(lasso, Xs, y, cv=3, scoring='r2').mean()

    print(f"  线性回归 R^2 (3折CV): {lr_r2:.4f}")
    print(f"  Ridge回归 R^2 (3折CV): {ridge_r2:.4f}")
    print(f"  Lasso回归 R^2 (3折CV): {lasso_r2:.4f}")

    # 标准化系数
    print("\n  标准化回归系数:")
    coefs = []
    for i, label in enumerate(use_labels):
        coefs.append({'label': label, 'coef': lr.coef_[i]})
    for i in range(len(coefs)):
        for j in range(i + 1, len(coefs)):
            if abs(coefs[j]['coef']) > abs(coefs[i]['coef']):
                coefs[i], coefs[j] = coefs[j], coefs[i]
    for item in coefs:
        sign = "(+)" if item['coef'] > 0 else "(-)"
        print(f"    {item['label']:10s}: {item['coef']:+.4f} {sign}")

    return lr, ridge, lasso, lr_r2, ridge_r2, lasso_r2


# ============================================================
# 3. 随机森林
# ============================================================

def rf_analysis(X, y, use_labels):
    print("\n--- 3. 随机森林 ---")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=200, max_depth=4,
                                random_state=42, n_jobs=-1)
    rf.fit(Xs, y)
    rf_r2 = cross_val_score(rf, Xs, y, cv=3, scoring='r2').mean()
    print(f"  随机森林 R^2 (3折CV): {rf_r2:.4f}")

    # 重要性排序
    imp = []
    for i, label in enumerate(use_labels):
        imp.append({'label': label, 'importance': rf.feature_importances_[i]})
    for i in range(len(imp)):
        for j in range(i + 1, len(imp)):
            if imp[j]['importance'] > imp[i]['importance']:
                imp[i], imp[j] = imp[j], imp[i]

    print("\n  特征重要性:")
    for item in imp:
        bar = '|' * int(item['importance'] * 80)
        print(f"    {item['label']:10s}: {item['importance']:.4f} {bar}")

    return rf, rf_r2, imp


# ============================================================
# 4. 可视化
# ============================================================

def plot_correlation_heatmap(df, use_cols, use_labels, target):
    """相关性热力图"""
    all_cols = [target] + use_cols
    all_labels = ['自然增长率'] + use_labels

    n = len(all_cols)
    corr_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            corr_mat[i, j] = df[all_cols[i]].corr(df[all_cols[j]])

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(corr_mat, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, mask=mask, square=True, linewidths=0.5,
                xticklabels=all_labels, yticklabels=all_labels, ax=ax,
                vmin=-1, vmax=1)
    ax.set_title('自然增长率影响因素 — 相关性热力图', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig5_correlation_heatmap.png'))
    plt.close()
    print("\n  [OK] 图5: 相关性热力图")


def plot_feature_importance(corr_results, lr_model, rf_imp, use_labels):
    """三种方法对比"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # 子图1: Pearson (反序排列使水平条形图从上到下递减)
    ax = axes[0]
    labels = []
    vals = []
    for i in range(len(corr_results) - 1, -1, -1):
        labels.append(corr_results[i]['label'])
        vals.append(corr_results[i]['r'])
    colors = []
    for v in vals:
        if v < 0:
            colors.append('#E74C3C')
        else:
            colors.append('#2ECC71')
    ax.barh(range(len(labels)), vals, color=colors, edgecolor='white')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title('Pearson相关系数', fontsize=12, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=1)
    ax.grid(True, alpha=0.3, axis='x')

    # 子图2: 回归系数 (按绝对值升序排列)
    ax = axes[1]
    coefs = []
    for i in range(len(use_labels)):
        coefs.append({'label': use_labels[i], 'coef': lr_model.coef_[i]})
    # 按绝对值从小到大排序
    for i in range(len(coefs)):
        for j in range(i + 1, len(coefs)):
            if abs(coefs[j]['coef']) < abs(coefs[i]['coef']):
                coefs[i], coefs[j] = coefs[j], coefs[i]
    labels_lr = []
    vals_lr = []
    colors_lr = []
    for c in coefs:
        labels_lr.append(c['label'])
        vals_lr.append(c['coef'])
        if c['coef'] < 0:
            colors_lr.append('#E74C3C')
        else:
            colors_lr.append('#2ECC71')
    ax.barh(range(len(labels_lr)), vals_lr, color=colors_lr, edgecolor='white')
    ax.set_yticks(range(len(labels_lr)))
    ax.set_yticklabels(labels_lr, fontsize=9)
    ax.set_title('标准化回归系数', fontsize=12, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=1)
    ax.grid(True, alpha=0.3, axis='x')

    # 子图3: 随机森林 (按重要性从小到大排列)
    ax = axes[2]
    rf_sorted = []
    for r in rf_imp:
        rf_sorted.append(r)
    for i in range(len(rf_sorted)):
        for j in range(i + 1, len(rf_sorted)):
            if rf_sorted[j]['importance'] < rf_sorted[i]['importance']:
                rf_sorted[i], rf_sorted[j] = rf_sorted[j], rf_sorted[i]
    labels_rf = []
    vals_rf = []
    for r in rf_sorted:
        labels_rf.append(r['label'])
        vals_rf.append(r['importance'])
    ax.barh(range(len(labels_rf)), vals_rf, color='#9B59B6', edgecolor='white')
    ax.set_yticks(range(len(labels_rf)))
    ax.set_yticklabels(labels_rf, fontsize=9)
    ax.set_title('随机森林重要性', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    fig.suptitle('自然增长率影响因素 — 三种方法对比', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig6_feature_importance.png'))
    plt.close()
    print("  [OK] 图6: 特征重要性对比")


# ============================================================
# 5. 综合结论
# ============================================================

def print_conclusion(corr_results, lr_model, rf_imp, use_labels):
    print("\n" + "=" * 60)
    print("综合结论: 影响自然增长率的关键因素")
    print("=" * 60)
    print("  (注意: 2020年数据缺失，抚州2015-2017年缺失)")

    n = len(use_labels)

    # 相关性排名
    corr_rank = {}
    for rank, item in enumerate(corr_results):
        corr_rank[item['label']] = rank + 1

    # 回归系数排名（按绝对值从大到小）
    coef_abs = []
    for i in range(len(use_labels)):
        coef_abs.append({'label': use_labels[i], 'abs': abs(lr_model.coef_[i])})
    for i in range(len(coef_abs)):
        for j in range(i + 1, len(coef_abs)):
            if coef_abs[j]['abs'] > coef_abs[i]['abs']:
                coef_abs[i], coef_abs[j] = coef_abs[j], coef_abs[i]
    lr_rank = {}
    for rank, item in enumerate(coef_abs):
        lr_rank[item['label']] = rank + 1

    # RF排名
    rf_rank = {}
    for rank, item in enumerate(rf_imp):
        rf_rank[item['label']] = rank + 1

    # 综合
    print(f"\n  {'因素':12s}  相关性  回归  RF  综合")
    print("  " + "-" * 45)
    scores = []
    for label in use_labels:
        cr = corr_rank.get(label, n)
        lr = lr_rank.get(label, n)
        rfr = rf_rank.get(label, n)
        total = cr + lr + rfr
        scores.append({'label': label, 'total': total})
        print(f"  {label:10s}   #{cr}    #{lr}   #{rfr}   {total}")

    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            if scores[j]['total'] < scores[i]['total']:
                scores[i], scores[j] = scores[j], scores[i]
    print(f"\n  关键因素 (综合排名):")
    for i, item in enumerate(scores):
        star = "★" if i == 0 else ("☆" if i <= 2 else "  ")
        print(f"  {star} #{i+1}: {item['label']}")


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("任务(3): 人口增长率影响因素建模")
    print("=" * 60)

    df = load_data()

    # 准备数据
    print("\n[Step 1] 准备数据...")
    X, y, use_cols, use_labels, model_df = prepare_model_data(df)

    # Pearson
    print("\n[Step 2] 相关性分析...")
    corr_results = pearson_analysis(df, use_cols, use_labels, '自然增长率(‰)')

    # 回归
    print("\n[Step 3] 回归分析...")
    lr, ridge, lasso, lr_r2, ridge_r2, lasso_r2 = regression_analysis(X, y, use_labels)

    # 随机森林
    print("\n[Step 4] 随机森林...")
    rf, rf_r2, rf_imp = rf_analysis(X, y, use_labels)

    # 可视化
    print("\n[Step 5] 图表...")
    plot_correlation_heatmap(df, use_cols, use_labels, '自然增长率(‰)')
    plot_feature_importance(corr_results, lr, rf_imp, use_labels)

    # 结论
    print_conclusion(corr_results, lr, rf_imp, use_labels)

    print(f"\n图表已保存至: {FIGURES_DIR}")
    print("\n" + "=" * 60)
    print("任务(3)完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
