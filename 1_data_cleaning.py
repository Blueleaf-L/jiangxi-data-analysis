# -*- coding: utf-8 -*-
"""
任务(1): 数据采集与整合
只取原始数据中实际存在的值，不插值、不估算
输出: output/cleaned_city_data.csv
"""

import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_config import *


# ============================================================
# 工具函数
# ============================================================

def read_csv_any_encoding(filepath):
    for enc in ['utf-8-sig', 'utf-8', 'gbk', 'gb18030', 'gb2312']:
        try:
            return pd.read_csv(filepath, encoding=enc)
        except (UnicodeDecodeError, FileNotFoundError):
            continue
    raise ValueError(f"无法读取: {filepath}")


def find_csv(year, name_variants):
    year_dir = os.path.join(BASE_DIR, str(year))
    if not os.path.isdir(year_dir):
        return None
    for fname in os.listdir(year_dir):
        for variant in name_variants:
            if fname == variant:
                return os.path.join(year_dir, fname)
    return None


def make_sub_df(df, year, col_map):
    """
    从原始DataFrame中提取列，按col_map重命名。
    col_map: {'原始列名': '统一列名'}
    """
    sub = pd.DataFrame()
    sub['地区'] = df['地区'].str.strip()
    sub['年份'] = year
    for old_name, new_name in col_map.items():
        if old_name == '地区':
            continue
        if old_name in df.columns:
            sub[new_name] = df[old_name]
    return sub


# ============================================================
# 补充数据（2015-2020年手工搜集）
# ============================================================

def parse_supp_value(val_str):
    """解析补充CSV中的数值: 去除单位(‰, 元, 亿元), 跳过'已有'和'未发布'"""
    val_str = str(val_str).strip()
    if val_str in ['已有', '未发布', 'nan', '']:
        return None
    cleaned = val_str.replace('亿元', '').replace('元', '').replace('‰', '')
    try:
        return float(cleaned)
    except ValueError:
        return None


def read_supplementary_data():
    """读取补充CSV, 返回 {(城市, 年份, 指标): 数值}"""
    filepath = os.path.join(BASE_DIR, '江西省各市人口经济数据（2015-2020）.csv')
    if not os.path.exists(filepath):
        print("  [跳过] 未找到补充数据文件")
        return {}

    raw = pd.read_csv(filepath, encoding='utf-8-sig')
    supp = {}
    for _, row in raw.iterrows():
        city = str(row['城市']).strip()
        indicator = str(row['指标']).strip()
        for year in range(2015, 2021):
            parsed = parse_supp_value(row[str(year)])
            if parsed is not None:
                supp[(city, year, indicator)] = parsed

    print(f"  补充数据条目: {len(supp)} 条")
    return supp


def fill_from_supplementary(df, supp):
    """用补充数据填补DataFrame中的NaN, 并重算人均GDP"""
    col_map = {
        '出生率': '出生率(‰)',
        '死亡率': '死亡率(‰)',
        '自然增长率': '自然增长率(‰)',
        'GDP': 'GDP(亿元)',
        '城镇居民可支配收入': '城镇居民可支配收入(元)',
        '农村居民可支配收入': '农村居民可支配收入(元)',
    }

    filled = 0
    for (city, year, indicator), value in supp.items():
        col = col_map.get(indicator)
        if col is None:
            continue
        mask = (df['地区'] == city) & (df['年份'] == year)
        idx_list = df[mask].index
        if len(idx_list) == 0:
            continue
        idx = idx_list[0]
        if col not in df.columns:
            df[col] = np.nan
        if pd.isna(df.loc[idx, col]):
            df.loc[idx, col] = value
            filled += 1
    print(f"  填补数据: {filled} 个单元格")

    # 用填补后的GDP重算人均GDP
    gdp_filled = 0
    for i in range(len(df)):
        gdp = df.loc[i, 'GDP(亿元)']
        pop = df.loc[i, '常住人口(人)']
        if pd.notna(gdp) and pd.notna(pop) and pop > 0:
            per_gdp = gdp * 100000000 / pop
            if pd.isna(df.loc[i, '人均GDP(元)']):
                df.loc[i, '人均GDP(元)'] = per_gdp
                gdp_filled += 1
    print(f"  重算人均GDP: {gdp_filled} 个")

    return df


# ============================================================
# 列映射表
# ============================================================

URBAN_RURAL_MAP = {
    '地区': '地区',
    '总人口(人)': '常住人口(人)',
    '城镇人口(人)': '城镇人口(人)',
    '城镇人口比重(%)': '城镇化率(%)',
}

AGE_MAP = {
    '地区': '地区',
    '0-14岁人口比重(%)': '0-14岁比重(%)',
    '15-64岁人口比重(%)': '15-64岁比重(%)',
    '65岁及以上人口比重(%)': '65岁以上比重(%)',
}

GDP_MAP = {
    '地区': '地区',
    '地区生产总值(亿元)': 'GDP(亿元)',
    '人均地区生产总值(元)': '人均GDP(元)',
}

INCOME_MAP = {
    '地区': '地区',
    '城镇居民可支配收入(元)': '城镇居民可支配收入(元)',
    '农村居民可支配收入(元)': '农村居民可支配收入(元)',
}

GROWTH_MAP = {
    '地区': '地区',
    '人口出生率(‰)': '出生率(‰)',
    '人口死亡率(‰)': '死亡率(‰)',
    '人口自然增长率(‰)': '自然增长率(‰)',
}

HEALTH_MAP = {
    '地区': '地区',
    '床位总数(张)': '床位数(张)',
}

HEALTH_TECH_MAP = {
    '地区': '地区',
    '卫生技术人员合计(人)': '卫生技术人员(人)',
    '医生总数(人)': '医生数(人)',
}

EDU_MAP = {
    '地区': '地区',
    '学校数(所)': '中学学校数(所)',
    '在校学生总数(人)': '中学生校生(人)',
    '专任教师数(人)': '中学专任教师(人)',
}


# ============================================================
# 各类型读取
# ============================================================

def read_type(label, col_map):
    """通用读取函数"""
    dfs = []
    for year in YEARS:
        variants = [f'{label} {year}.csv', f'{label}_{year}.csv']
        # 2019年GDP特殊后缀
        if label == '地区生产总值':
            variants.extend([
                f'{label}_{year}（汇总计算）.csv',
                f'{label} {year}（汇总计算）.csv',
            ])
        filepath = find_csv(year, variants)
        if filepath is None:
            continue
        df_raw = read_csv_any_encoding(filepath)
        dfs.append(make_sub_df(df_raw, year, col_map))
    result = pd.concat(dfs, ignore_index=True)
    print(f"  {label}: {len(dfs)}/{len(YEARS)}年")
    return result


# ============================================================
# 合并
# ============================================================

def merge_all(datasets):
    """横向合并，只保留11个地级市"""
    merged = datasets[0]
    for right_df in datasets[1:]:
        cols_to_use = ['地区', '年份']
        for col in right_df.columns:
            if col not in merged.columns:
                cols_to_use.append(col)
        merged = merged.merge(right_df[cols_to_use], on=['地区', '年份'], how='outer')

    # 只保留11个地级市
    merged = merged[merged['地区'].isin(CITIES)].copy()

    # 数值转换
    for col in merged.columns:
        if col not in ['地区', '年份']:
            merged[col] = pd.to_numeric(merged[col], errors='coerce')

    merged = merged.sort_values(['地区', '年份']).reset_index(drop=True)
    return merged


# ============================================================
# 派生指标
# ============================================================

def add_derived(df):
    """计算派生指标（只在有数据的地方计算）"""
    print("\n--- 计算派生指标 ---")

    # 常住人口(万人)
    df['常住人口(万人)'] = df['常住人口(人)'] / 10000

    # 人口增长率(%) — 只有连续两年都有数据时才能算
    rates = []
    for i in range(len(df)):
        if i == 0:
            rates.append(np.nan)
            continue
        same_city = (df.loc[i, '地区'] == df.loc[i-1, '地区'])
        prev = df.loc[i-1, '常住人口(人)']
        curr = df.loc[i, '常住人口(人)']
        if same_city and pd.notna(prev) and pd.notna(curr) and prev > 0:
            rates.append((curr - prev) / prev * 100)
        else:
            rates.append(np.nan)
    df['人口增长率(%)'] = rates

    # 每千人指标
    pop_k = df['常住人口(人)'] / 1000  # 千人为单位
    if '床位数(张)' in df.columns:
        df['每千人床位数'] = df['床位数(张)'] / pop_k
    if '医生数(人)' in df.columns:
        df['每千人医生数'] = df['医生数(人)'] / pop_k
    if '中学生校生(人)' in df.columns:
        df['每千人中学生在校生'] = df['中学生校生(人)'] / pop_k

    # 抚养比
    if '65岁以上比重(%)' in df.columns and '15-64岁比重(%)' in df.columns:
        young = df['15-64岁比重(%)']
        df['老年抚养比(%)'] = df['65岁以上比重(%)'] / young.replace(0, np.nan) * 100
        df['少儿抚养比(%)'] = df['0-14岁比重(%)'] / young.replace(0, np.nan) * 100

    # 城乡收入比
    if '城镇居民可支配收入(元)' in df.columns and '农村居民可支配收入(元)' in df.columns:
        rural = df['农村居民可支配收入(元)']
        df['城乡收入比'] = df['城镇居民可支配收入(元)'] / rural.replace(0, np.nan)

    print("  已计算: 常住人口(万人), 人口增长率, 每千人指标, 抚养比, 城乡收入比")
    return df


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 60)
    print("任务(1): 数据采集与整合（仅实际数据，不估算）")
    print("=" * 60)

    # Step 1: 读取
    print("\n[Step 1] 读取原始数据...")
    df_urban  = read_type('城乡人口',       URBAN_RURAL_MAP)
    df_age    = read_type('年龄结构人口',   AGE_MAP)
    df_gdp    = read_type('地区生产总值',   GDP_MAP)
    df_income = read_type('居民收入消费',   INCOME_MAP)
    df_growth = read_type('人口自然增长率', GROWTH_MAP)
    df_health = read_type('卫生事业基本情况', HEALTH_MAP)
    df_htech  = read_type('卫生技术人员',   HEALTH_TECH_MAP)
    df_edu    = read_type('普通中学教育资源', EDU_MAP)

    # Step 2: 合并
    print("\n[Step 2] 合并...")
    df = merge_all([df_urban, df_age, df_gdp, df_income, df_growth,
                    df_health, df_htech, df_edu])
    print(f"  行数: {len(df)} ({len(CITIES)}城市 × {len(YEARS)}年)")

    # Step 2.5: 补充手工搜集的2015-2020年数据
    print("\n[Step 2.5] 补充数据 (2015-2020)...")
    supp = read_supplementary_data()
    if supp:
        df = fill_from_supplementary(df, supp)

    # Step 3: 派生指标
    print("\n[Step 3] 计算派生指标...")
    df = add_derived(df)

    # Step 4: 缺失报告
    print("\n--- 数据完整度报告 ---")
    print("  (NaN = 该年份无实际数据，不估算)")
    for col in df.columns:
        if col in ['地区', '年份']:
            continue
        missing = df[col].isna().sum()
        if missing > 0:
            pct = missing / len(df) * 100
            print(f"  [缺{missing}行/{pct:.0f}%] {col}")

    # Step 5: 输出
    print("\n[Step 4] 保存...")
    outpath = os.path.join(OUTPUT_DIR, 'cleaned_city_data.csv')
    df.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f"  已保存: {outpath}")
    print(f"  数据: {len(df)}行 × {len(df.columns)}列")
    print("\n" + "=" * 60)
    print("任务(1)完成！（仅保留实际数据，缺失处为NaN）")
    print("=" * 60)
    return df


if __name__ == '__main__':
    df_clean = main()
