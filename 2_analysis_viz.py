# -*- coding: utf-8 -*-
"""
任务(2): 趋势分析与可视化
人口总量 / 人口增减 / 城镇化 / 老龄化
仅使用实际数据，缺失处不画
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_config import *


def load_data():
    filepath = os.path.join(OUTPUT_DIR, 'cleaned_city_data.csv')
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    df['年份'] = df['年份'].astype(int)
    return df


# ============================================================
# 控制台分析
# ============================================================

def print_report(df):
    print("=" * 60)
    print("趋势分析报告")
    print("=" * 60)

    # 说明数据完整度
    print("\n数据说明:")
    for key, status in DATA_AVAILABILITY.items():
        print(f"  {key}: {status}")
    print("  (缺失数据不估算，图表中相应年份留空)")

    # --- 1. 人口总量 ---
    print("\n--- 1. 常住人口变化 (2015 → 2024) ---")
    for city in CITIES:
        cdata = df[df['地区'] == city].sort_values('年份')
        p2015 = cdata['常住人口(万人)'].iloc[0]
        p2024 = cdata['常住人口(万人)'].iloc[-1]
        change = p2024 - p2015
        rate = change / p2015 * 100
        direction = "增长" if change > 0 else "减少"
        print(f"  {city}: {p2015:.1f}万 → {p2024:.1f}万, "
              f"{direction}{abs(change):.1f}万 ({rate:+.1f}%)")

    # --- 2. 城镇化 ---
    print("\n--- 2. 城镇化率变化 (2015 → 2024) ---")
    for city in CITIES:
        cdata = df[df['地区'] == city].sort_values('年份')
        u2015 = cdata['城镇化率(%)'].iloc[0]
        u2024 = cdata['城镇化率(%)'].iloc[-1]
        print(f"  {city}: {u2015:.1f}% → {u2024:.1f}% (+{u2024-u2015:.1f}百分点)")

    # --- 3. 老龄化 ---
    print("\n--- 3. 老龄化程度 (2024年) ---")
    d2024 = df[df['年份'] == 2024].sort_values('65岁以上比重(%)', ascending=False)
    for _, row in d2024.iterrows():
        city = row['地区']
        aging = row['65岁以上比重(%)']
        if pd.notna(aging):
            level = "深度老龄化" if aging > 14 else ("老龄化" if aging > 7 else "-")
            print(f"  {city}: {aging:.1f}% [{level}]")
        else:
            print(f"  {city}: 数据缺失")

    # --- 4. 自然增长率 (2015-2024, 缺2020) ---
    print("\n--- 4. 自然增长率 (2015-2024, 缺2020年) ---")
    for city in CITIES:
        cdata = df[df['地区'] == city]
        d2024 = cdata[cdata['年份'] == 2024]
        g2024 = d2024['自然增长率(‰)'].values[0] if len(d2024) > 0 else np.nan
        if pd.notna(g2024):
            status = "正增长" if g2024 > 0 else ("负增长" if g2024 < 0 else "零增长")
            print(f"  {city}: {g2024:+.2f}‰ [{status}]")
        else:
            print(f"  {city}: 数据缺失")


# ============================================================
# 图表
# ============================================================

def plot_population_trend(df):
    """图1: 常住人口变化 (2015-2024, 完整)"""
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, city in enumerate(CITIES):
        cdata = df[df['地区'] == city].sort_values('年份')
        ax.plot(cdata['年份'], cdata['常住人口(万人)'],
                color=COLORS[i], linewidth=2, marker='o', markersize=4,
                label=city)

    ax.set_title('各地级市常住人口变化 (2015-2024)', fontsize=15, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('常住人口 (万人)', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(YEARS)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig1_population_trend.png'))
    plt.close()
    print("  [OK] 图1: 人口总量")


def plot_natural_growth(df):
    """图2: 自然增长率 (2015-2024, 2020年七普缺失)"""
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, city in enumerate(CITIES):
        cdata = df[df['地区'] == city].sort_values('年份')
        valid = cdata.dropna(subset=['自然增长率(‰)'])
        if len(valid) > 0:
            ax.plot(valid['年份'], valid['自然增长率(‰)'],
                    color=COLORS[i], linewidth=2.5, marker='o', markersize=6,
                    label=city)

    ax.axhline(y=0, color='red', linewidth=1.5, linestyle='-', alpha=0.8)

    # 标注数据缺失说明
    ax.text(0.5, 0.02, '注: 2020年因第七次人口普查，地级市出生率/死亡率未公开发布；抚州2015-2017年未发布。其余年份均有实际数据',
            transform=ax.transAxes, fontsize=8.5, ha='center', color='gray',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    ax.set_title('人口自然增长率 (2015-2024, 2020年缺失)', fontsize=15, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('自然增长率 (‰)', fontsize=12)
    ax.legend(loc='lower left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(YEARS)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig2_natural_growth.png'))
    plt.close()
    print("  [OK] 图2: 自然增长率 (2015-2024, 2020缺失)")


def plot_urbanization(df):
    """图3: 城镇化率 (2015-2024, 完整)"""
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, city in enumerate(CITIES):
        cdata = df[df['地区'] == city].sort_values('年份')
        ax.plot(cdata['年份'], cdata['城镇化率(%)'],
                color=COLORS[i], linewidth=2, marker='D', markersize=4,
                label=city)

    ax.set_title('各地级市城镇化率变化 (2015-2024)', fontsize=15, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('城镇化率 (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(YEARS)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig3_urbanization.png'))
    plt.close()
    print("  [OK] 图3: 城镇化率")


def plot_aging(df):
    """图4: 老龄化程度 (2016-2024, 缺2015)"""
    fig, ax = plt.subplots(figsize=(14, 7))

    for i, city in enumerate(CITIES):
        cdata = df[df['地区'] == city].sort_values('年份')
        valid = cdata.dropna(subset=['65岁以上比重(%)'])
        if len(valid) > 0:
            ax.plot(valid['年份'], valid['65岁以上比重(%)'],
                    color=COLORS[i], linewidth=2, marker='^', markersize=4,
                    label=city)

    # 参考线
    ax.axhline(y=7, color='gray', linestyle='--', linewidth=1.5, alpha=0.7,
               label='老龄化社会 (7%)')
    ax.axhline(y=14, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
               label='深度老龄化 (14%)')

    ax.text(0.5, 0.02, '注: 2015年年龄结构数据缺失，从2016年开始',
            transform=ax.transAxes, fontsize=9, ha='center', color='gray',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    ax.set_title('各地级市老龄化程度变化 (2016-2024)', fontsize=15, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('65岁以上人口比重 (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(YEARS)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig4_aging.png'))
    plt.close()
    print("  [OK] 图4: 老龄化程度 (缺2015)")


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("任务(2): 趋势分析与可视化（仅实际数据）")
    print("=" * 60)

    df = load_data()

    # 控制台报告
    print_report(df)

    # 图表
    print("\n--- 生成图表 ---")
    plot_population_trend(df)
    plot_natural_growth(df)
    plot_urbanization(df)
    plot_aging(df)

    print(f"\n图表已保存至: {FIGURES_DIR}")
    print("\n" + "=" * 60)
    print("任务(2)完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
