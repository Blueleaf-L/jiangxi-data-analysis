# -*- coding: utf-8 -*-
"""
任务(4): 文本分析 + 综合讨论
TF-IDF关键词 → 词频统计 → 词云 → 结合建模结果讨论人口变化原因
文本来源: 各市2024年统计公报（人口部分）+ 数据驱动的整理描述
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_config import *

import jieba
import jieba.analyse
from wordcloud import WordCloud

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. 文本语料 — 5个城市的统计公报人口部分
# ============================================================

# 每个城市的文本 = 统计公报原文 + 数据分析整理
CORPUS = {
    '南昌市': {
        'source': '南昌市统计局, 2024年统计公报',
        'url': 'https://tjj.nc.gov.cn/ncstjj/tjgb/202504/9c9970f1d6a8479993281c7fca862881.shtml',
        'text': """
        南昌市作为江西省省会城市，2024年末常住人口667.04万人，比上年增加10.22万人。
        全年出生人口3.98万人，出生率6.01‰；死亡人口3.65万人，死亡率5.51‰；
        人口自然增长率0.50‰，是全省唯一保持正增长的城市。
        城镇常住人口532.96万人，城镇化率79.90%，居全省首位。
        65岁及以上人口77.19万人，占比11.57%，老龄化程度全省最低。
        南昌市积极推进强省会战略，大力发展VR产业、航空制造、电子信息等新兴产业，
        吸引了大量高校毕业生和外来务工人员。拥有南昌大学等多所高校，高等教育资源丰富。
        城镇居民可支配收入57294元，远高于全省平均水平。
        人口增长得益于省会集聚效应、产业升级、教育资源集中和城镇化带动。
        """
    },
    '赣州市': {
        'source': '赣州市统计局, 2024年统计公报',
        'url': 'https://www.ganzhou.gov.cn/zfxxgk/tjzdtjgb/202504/809e53ad53f4418ab8f63335fb613605.shtml',
        'text': """
        赣州市2024年末常住人口896.06万人，是江西省人口最多的地级市，比上年减少2.86万人。
        出生率7.43‰，在全省处于较高水平；死亡率7.45‰；自然增长率-0.03‰，接近零增长。
        城镇化率58.88%，全省最低之一。65岁及以上人口占比12.91%。
        人均GDP为55048元，处于全省较低水平。
        赣州是原中央苏区核心区域，近年享受国家政策扶持，承接粤港澳大湾区产业转移。
        产业结构以稀土、钨等有色金属加工和家具制造为主。
        大量农村劳动力向珠三角地区流出，常住人口增长缓慢。
        人口变化受劳动力外流、产业转移、政策扶持等因素综合影响。
        """
    },
    '萍乡市': {
        'source': '萍乡市统计局, 2024年统计公报',
        'url': 'https://tjgb.hongheiku.com/djs/60743.html',
        'text': """
        萍乡市2024年末常住人口179.70万人，比上年减少0.46万人，较2015年减少约10万人。
        出生率6.63‰，死亡率8.29‰，自然增长率-1.66‰，是全省人口下降最显著的城市之一。
        城镇化率70.81%。65岁及以上人口占比15.80%，已进入深度老龄化社会。
        人均GDP为67327元，处于全省中下游。城镇居民可支配收入48739元，低于全省平均。
        萍乡曾以煤炭产业闻名，是典型的资源枯竭型城市。面临产业转型困境，
        新兴产业尚未形成规模。年轻劳动力大量外流至南昌、长沙等周边大城市。
        人口下降与资源枯竭、产业空心化、深度老龄化、年轻人口外流密切相关。
        """
    },
    '景德镇市': {
        'source': '景德镇市统计局, 2024年统计公报',
        'url': 'https://tjj.jdz.gov.cn/zwzx/ztzl/tjgb/t1022490.shtml',
        'text': """
        景德镇市2024年末常住人口161.80万人，比上年增加0.13万人，基本稳定。
        出生率6.28‰，自然增长率-0.69‰。城镇化率67.92%。
        65岁及以上人口占比13.46%，老龄化程度中等偏上。
        人均GDP为72916元，处于全省中等水平。
        景德镇以陶瓷文化闻名世界，是国家级历史文化名城。正大力发展陶瓷文化创意产业和旅游业。
        拥有景德镇陶瓷大学等特色高校。景德镇国家陶瓷文化传承创新试验区建设注入新动能。
        直升机产业也是特色产业。但传统陶瓷产业从业人员减少，城市规模较小，
        对人才吸引力有限。人口稳定但增长动力不足，受文化产业转型和城市规模限制。
        """
    },
    '上饶市': {
        'source': '上饶市统计局, 2024年统计公报',
        'url': 'http://tjj.zgsr.gov.cn/tjj/ndtjgb/202504/03aa4b8eb649476faa6048652f5cc5b9.shtml',
        'text': """
        上饶市2024年末常住人口635.09万人，全省第二，比上年减少4.5万人。
        出生率6.14‰，死亡率7.36‰，自然增长率-1.23‰，人口呈负增长。
        城镇化率57.71%，在全省处于较低水平。65岁及以上人口占比14.78%，已进入深度老龄化。
        人均GDP为58381元，经济发展水平相对滞后。农村居民可支配收入仅21511元。
        上饶是典型的农业大市和劳动力输出大市，大量农村劳动力向长三角地区流出。
        近年来积极发展光伏新能源、大数据、旅游等产业，引进了晶科能源等龙头企业。
        上饶高铁站是重要的十字型高铁枢纽，交通区位优势明显。
        但县域经济薄弱，城乡差距较大。高铁带来机遇也加速了人口外流。
        人口变化受劳动力外流、县域经济薄弱、深度老龄化、新能源产业发展综合影响。
        """
    },
}


# ============================================================
# 2. 文本预处理
# ============================================================

def build_stopwords():
    """构建停用词表"""
    base = set(jieba.analyse.default_tfidf.stop_words)

    # 追加领域停用词
    extra = {
        # 通用词
        '的', '了', '在', '是', '和', '也', '都', '就', '与', '及',
        '从', '到', '为', '以', '对', '等', '该', '其', '但', '而',
        '一个', '其中', '进行', '通过', '实现', '成为', '作为',
        '年末', '全年', '万人', '亿元', '比上年', '百分点',
        # 城市名
        '南昌市', '赣州市', '萍乡市', '景德镇市', '上饶市',
        '南昌', '赣州', '萍乡', '景德镇', '上饶',
        # 数据相关
        '人口', '常住', '常住人口', '年末常住人口',
        '全市', '全省', '万人', '占比', '指标', '数值',
        '江西省', '比上年末', '比上年', '其中',
    }
    return base | extra


def is_number_string(s):
    """判断字符串是否为纯数字（含小数、负数）"""
    cleaned = s.replace('.', '')
    cleaned = cleaned.replace('-', '')
    return cleaned.isdigit()


def segment_text(text, stopwords):
    """分词并过滤（去除数字、标点、停用词）"""
    words = jieba.cut(text)
    result = []
    for w in words:
        w = w.strip()
        if len(w) < 2:
            continue
        if w in stopwords:
            continue
        if is_number_string(w):
            continue
        result.append(w)
    return result


# ============================================================
# 3. TF-IDF 关键词提取
# ============================================================

def tfidf_analysis(stopwords):
    """对每个城市的文本做TF-IDF关键词提取"""
    print("--- TF-IDF 关键词提取 ---")
    print("  (jieba.analyse.extract_tags, Top 10)")
    print()

    all_keywords = {}
    for city in REP_CITIES:
        text = CORPUS[city]['text']
        keywords = jieba.analyse.extract_tags(text, topK=10, withWeight=True)

        # 过滤停用词和数字
        filtered = []
        for w, wt in keywords:
            if w in stopwords:
                continue
            if is_number_string(w):
                continue
            filtered.append((w, wt))
        keywords = filtered

        all_keywords[city] = keywords
        print(f"[{city}]")
        print(f"  来源: {CORPUS[city]['source']}")
        for w, wt in keywords[:10]:
            print(f"    {w}: {wt:.4f}")
        print()

    return all_keywords


# ============================================================
# 4. 词频统计
# ============================================================

def word_frequency(stopwords):
    """全局词频统计"""
    print("--- 全局词频统计 ---")

    all_words = []
    for city in REP_CITIES:
        words = segment_text(CORPUS[city]['text'], stopwords)
        all_words.extend(words)

    counter = Counter(all_words)
    print("  Top 20 高频词:")
    for word, count in counter.most_common(20):
        print(f"    {word}: {count}")

    return counter


# ============================================================
# 5. 词云
# ============================================================

def plot_wordcloud_overall(stopwords):
    """整体词云"""
    all_text_parts = []
    for city in REP_CITIES:
        words = segment_text(CORPUS[city]['text'], stopwords)
        all_text_parts.append(' '.join(words))
    text_combined = ' '.join(all_text_parts)

    font_path = None
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            font_path = path
            break

    wc = WordCloud(
        font_path=font_path,
        width=1200, height=600,
        background_color='white',
        max_words=150,
        colormap='viridis',
        collocations=False,
    ).generate(text_combined)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('江西省5个代表性城市人口变化 — 关键词词云', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig7_wordcloud_overall.png'))
    plt.close()
    print("\n  [OK] 图7: 整体词云")


def plot_wordcloud_cities(stopwords):
    """5城市词云对比"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    font_path = None
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            font_path = path
            break

    for idx, city in enumerate(REP_CITIES):
        words = segment_text(CORPUS[city]['text'], stopwords)
        text = ' '.join(words)

        if len(text.strip()) == 0:
            axes[idx].text(0.5, 0.5, '无数据', ha='center', va='center')
            axes[idx].set_title(city, fontsize=12)
            axes[idx].axis('off')
            continue

        wc = WordCloud(
            font_path=font_path,
            width=500, height=300,
            background_color='white',
            max_words=60,
            colormap='plasma',
            collocations=False,
        ).generate(text)

        axes[idx].imshow(wc, interpolation='bilinear')
        axes[idx].axis('off')
        axes[idx].set_title(f'{city}  ({CORPUS[city]["source"][:12]}...)',
                            fontsize=11, fontweight='bold')

    # 隐藏多余的子图
    for i in range(len(REP_CITIES), len(axes)):
        axes[i].axis('off')

    fig.suptitle('5个代表性城市人口变化 — 关键词词云对比', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig8_wordcloud_cities.png'))
    plt.close()
    print("  [OK] 图8: 5城市词云对比")


# ============================================================
# 6. 城市间关键词比较
# ============================================================

def compare_cities(all_keywords):
    """计算城市间Top10关键词的Jaccard相似度"""
    print("\n--- 城市间关键词相似度 ---")

    city_sets = {}
    for city in REP_CITIES:
        kw_set = set()
        for w, _ in all_keywords[city]:
            kw_set.add(w)
        city_sets[city] = kw_set

    for i, c1 in enumerate(REP_CITIES):
        for c2 in REP_CITIES[i+1:]:
            s1 = city_sets[c1]
            s2 = city_sets[c2]
            jaccard = len(s1 & s2) / len(s1 | s2) if len(s1 | s2) > 0 else 0
            common = s1 & s2
            print(f"  {c1} vs {c2}: 相似度={jaccard:.2f} (共同词: {', '.join(sorted(common))})")


# ============================================================
# 7. 综合讨论 — 文本 × 数据建模
# ============================================================

def comprehensive_discussion():
    """结合公报文本、趋势分析(任务2)、建模结果(任务3)，讨论各城市人口变化原因"""
    print("\n" + "=" * 70)
    print("综合讨论：5个代表性城市人口变化原因分析")
    print("=" * 70)
    print()
    print("本讨论综合三个维度：")
    print("  ① 统计公报中的官方定性描述")
    print("  ② 任务(2)的10年数据趋势")
    print("  ③ 任务(3)的建模结果（关键因素：城镇化率、农村收入、医疗资源、老龄化）")
    print()

    reports = [
        {
            'city': '南昌市 — 省会集聚增长型',
            'trend': '人口+25.8%(+137万)，城镇化79.9%，老龄化11.6%全省最低，自然增长率+0.50‰(唯一正增长)',
            'bulletin': '公报指出：强省会战略、VR产业/航空制造/电子信息等新兴产业集聚、高校资源丰富',
            'model': '与建模结论一致——城镇化率是影响自然增长率的综合#1因素（Ridge R^2=0.92），南昌城镇化率全省最高(79.9%)，有效促进了人口集聚。同时老龄化全省最低(11.6%)，多重优势叠加使南昌成为全省唯一正增长城市。',
        },
        {
            'city': '赣州市 — 人口大市增长乏力型',
            'trend': '人口+4.8%(+41万)，但城镇化率仅58.9%全省最低，自然增长率-0.03‰接近零增长',
            'bulletin': '公报指出：承接粤港澳大湾区产业转移、苏区振兴政策扶持，但劳动力向珠三角大量流出',
            'model': '赣州的城镇化率全省最低(58.9%)，而城镇化率恰好是建模排名#1的关键因素。农村收入全省倒数(2024年仅约1.8万元)，与建模发现的农村收入(#2因素)对自然增长率的显著影响相吻合。低城镇化率和低农村收入共同制约人口自然增长。',
        },
        {
            'city': '萍乡市 — 资源枯竭收缩型',
            'trend': '人口-5.5%(-10万)，老龄化15.8%全省最高，自然增长率-1.66‰全省最低',
            'bulletin': '公报指出：煤炭资源枯竭、产业转型困难、新兴产业尚未形成规模、年轻劳动力外流',
            'model': '建模显示城镇化率(#1)、农村收入(#2)和老龄化(#4)是影响自然增长率的关键。萍乡三者同时恶化——老龄化全省最高(15.8%)、农村收入偏低(2.1万元）、产业空心化导致城镇化质量不高。形成恶性循环：产业衰退→年轻人外流→老龄化加剧→自然增长率持续下降。',
        },
        {
            'city': '景德镇市 — 文化名城稳定型',
            'trend': '人口-1.4%(-2.3万)基本稳定，城镇化67.9%，自然增长率-0.69‰',
            'bulletin': '公报指出：陶瓷文化创意产业和旅游业发展、国家陶瓷文化试验区建设、直升机特色产业',
            'model': '景德镇各指标均处于中等水平：城镇化率67.9%(中上)、老龄化13.5%(中等)。建模发现城镇化率、农村收入、医疗资源是前三位关键因素，景德镇在这些方面处于全省中游，人口变化幅度也相应温和。文化产业特色带来稳定性，但城市规模小限制增长空间。',
        },
        {
            'city': '上饶市 — 劳动力外流型',
            'trend': '人口-5.4%(-36万)，城镇化57.7%全省倒数第二，老龄化14.8%深度老龄化，自然增长率-1.23‰',
            'bulletin': '公报指出：农业大市和劳动力输出大市、长三角外流、光伏新能源等新兴产业起步、高铁枢纽',
            'model': '上饶城镇化率全省倒数第二(57.7%)，与建模#1因素城镇化率直接对应。城乡收入差距大(城镇4.9万 vs 农村2.2万)，农村收入低导致人口外流意愿增强。高铁枢纽短期加速劳动力外流。建模中城镇化率和农村收入的双重负面影响在上饶得到集中体现。',
        },
    ]

    for r in reports:
        print(f"【{r['city']}】")
        print(f"  数据趋势: {r['trend']}")
        print(f"  公报归因: {r['bulletin']}")
        print(f"  建模分析: {r['model']}")
        print()

    # 总体结论
    print("=" * 70)
    print("总体结论")
    print("=" * 70)
    print("""
1. 城镇化率是江西省人口自然增长率的首要驱动因素。任务(3)建模中城镇化率综合排名第一
   (Ridge R^2=0.92)，南昌城镇化率全省最高(79.9%)是唯一正增长城市，而上饶(57.7%)、
   赣州(58.9%)等低城镇化率城市的人口持续外流。

2. 农村收入水平是第二关键因素。Lasso回归中农村收入的标准化系数最大(-1.87)，
   赣州和上饶的农村收入全省最低(约1.8-2.2万元)，与两地严重的人口外流直接相关。

3. 老龄化依然是重要负面影响因素。Pearson相关系数达-0.89(全因素最强)，
   萍乡(15.8%深度老龄化)自然增长率全省最低(-1.66‰)。但有了更丰富的数据后，
   模型显示城镇化率和经济因素比老龄化的综合影响更大。

4. 产业转型能力决定城市人口前景。景德镇的陶瓷文化产业提供了稳定基础，
   萍乡的煤炭资源枯竭导致持续收缩。产业结构升级是人口可持续发展的关键，
   公报中"资源枯竭""劳动力外流""产业集聚"等定性描述与定量模型高度一致。

5. 研究局限性。本文出生率/死亡率补充至2015-2019年，但2020年七普年数据完全缺失，
   抚州2015-2017年数据未公开。GDP和收入在2019年仍有部分缺失。
   建模R^2从0.40提升至0.92，但仍有约8%的变异未被解释。
""")


# ============================================================
# 8. 主入口
# ============================================================

def main():
    print("=" * 60)
    print("任务(4): 文本分析 + 综合讨论")
    print("=" * 60)

    # 准备
    print("\n--- 文本语料概况 ---")
    for city in REP_CITIES:
        text_len = len(CORPUS[city]['text'])
        print(f"  {city}: {text_len}字, 来源: {CORPUS[city]['source']}")

    stopwords = build_stopwords()

    # TF-IDF
    print("\n[Step 1] TF-IDF关键词提取...")
    all_keywords = tfidf_analysis(stopwords)

    # 词频
    print("\n[Step 2] 词频统计...")
    word_frequency(stopwords)

    # 词云
    print("\n[Step 3] 词云生成...")
    plot_wordcloud_overall(stopwords)
    plot_wordcloud_cities(stopwords)

    # 城市对比
    print("\n[Step 4] 城市间对比...")
    compare_cities(all_keywords)

    # 综合讨论
    print("\n[Step 5] 综合讨论...")
    comprehensive_discussion()

    # 保存讨论报告
    print("\n[Step 6] 保存讨论报告...")
    report_path = os.path.join(OUTPUT_DIR, 'discussion_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("江西省人口变化综合分析 — 讨论报告\n")
        f.write("=" * 50 + "\n\n")
        f.write("数据来源:\n")
        for city in REP_CITIES:
            f.write(f"  {city}: {CORPUS[city]['source']}\n")
            f.write(f"         {CORPUS[city]['url']}\n")
        f.write("\n详见控制台完整输出。\n")
    print(f"  已保存: {report_path}")

    print(f"\n图表已保存至: {FIGURES_DIR}")
    print("\n" + "=" * 60)
    print("任务(4)完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
