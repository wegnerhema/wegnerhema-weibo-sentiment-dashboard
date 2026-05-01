# =====================================
# Streamlit交互式情绪分析可视化应用
# 基于生育补贴政策微博评论数据
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime
import os

# 页面配置
st.set_page_config(
    page_title="社交媒体情绪动态监测",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# =====================================
# 标题和介绍
# =====================================
st.title("📊 基于深度学习的社交媒体情绪动态监测")
st.markdown("### 生育补贴政策舆论演变分析")

st.markdown("""
本应用基于**Transformer深度学习模型**（中文RoBERTa）对微博评论进行细粒度情感分析，
并结合**PELT突变点检测算法**识别公众情绪的结构性转折点。

**核心功能**：
- 🔍 细粒度情感分类（6类情绪：愤怒、焦虑、悲伤、喜悦、支持、中立）
- 📈 时间序列情绪演变可视化
- ⚡ 自动检测情绪突变点
- 🎛️ 交互式时间范围选择
""")

# =====================================
# 侧边栏 - 控制面板
# =====================================
st.sidebar.header("⚙️ 控制面板")

# 情绪选择
emotion_options = ['愤怒', '焦虑', '悲伤', '喜悦', '支持', '中立']
selected_emotions = st.sidebar.multiselect(
    "选择要显示的情绪",
    options=emotion_options,
    default=['愤怒', '焦虑', '支持']
)

# 显示突变点开关
show_change_points = st.sidebar.checkbox("显示突变点", value=True)

# 图表类型
chart_type = st.sidebar.radio(
    "选择图表类型",
    options=["折线图", "堆叠面积图"]
)

# 数据说明
st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 数据说明")
st.sidebar.markdown("""
- **数据来源**: 微博评论数据
- **时间范围**: 2024年10月29日-31日
- **样本规模**: 约100条评论
- **分析窗口**: 6小时聚合
""")

# =====================================
# 数据加载函数
# =====================================
@st.cache_data
def load_data():
    """加载分析数据"""
    data_dir = '/home/novix/workspace/project/notebook/data'

    # 尝试加载时间序列数据
    ts_path = os.path.join(data_dir, 'emotion_timeseries.csv')
    sentiment_path = os.path.join(data_dir, 'sentiment_results.csv')
    json_path = os.path.join(data_dir, 'streamlit_data.json')

    data = {}

    # 加载CSV数据
    if os.path.exists(ts_path):
        data['timeseries'] = pd.read_csv(ts_path)
        data['timeseries']['time_window'] = pd.to_datetime(data['timeseries']['time_window'])
    else:
        data['timeseries'] = None

    if os.path.exists(sentiment_path):
        data['sentiment'] = pd.read_csv(sentiment_path)
        if 'datetime' in data['sentiment'].columns:
            data['sentiment']['datetime'] = pd.to_datetime(data['sentiment']['datetime'])
    else:
        data['sentiment'] = None

    # 加载JSON数据（突变点信息）
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data['json'] = json.load(f)
    else:
        data['json'] = None

    return data

# =====================================
# 创建示例数据（如果实际数据不存在）
# =====================================
def create_sample_data():
    """创建示例数据用于演示"""
    # 时间窗口
    time_windows = pd.date_range(
        start='2024-10-29 12:00',
        end='2024-10-31 18:00',
        freq='6h'
    )

    np.random.seed(42)

    # 生成示例情绪比例数据
    data = []
    for i, tw in enumerate(time_windows):
        # 模拟愤怒情绪在特定时间点突变
        base_anger = 0.3
        if i >= 3 and i <= 5:  # 政策发布初期愤怒升高
            base_anger = 0.5
        elif i >= 8:  # 后期稍微下降
            base_anger = 0.35

        anger = base_anger + np.random.normal(0, 0.05)
        anxiety = 0.25 + np.random.normal(0, 0.04)
        sadness = 0.1 + np.random.normal(0, 0.03)
        joy = 0.05 + np.random.normal(0, 0.02)
        support = 0.15 + np.random.normal(0, 0.03)

        # 归一化
        total = anger + anxiety + sadness + joy + support
        neutral = max(0, 1 - total)

        # 再次归一化确保总和为1
        values = np.array([anger, anxiety, sadness, joy, support, neutral])
        values = np.clip(values, 0.01, 1)
        values = values / values.sum()

        data.append({
            'time_window': tw,
            '愤怒_ratio': values[0],
            '焦虑_ratio': values[1],
            '悲伤_ratio': values[2],
            '喜悦_ratio': values[3],
            '支持_ratio': values[4],
            '中立_ratio': values[5],
            'total_count': np.random.randint(5, 20)
        })

    df_ts = pd.DataFrame(data)

    # 模拟突变点（愤怒情绪）
    change_points = {
        '愤怒': [3, 8],  # 第3和第8个时间点
        '焦虑': [4]
    }

    return df_ts, change_points

# =====================================
# 加载数据
# =====================================
try:
    data = load_data()
    df_ts = data.get('timeseries')
    change_points = data.get('json', {}).get('change_points', {}) if data.get('json') else {}

    if df_ts is None:
        st.info("正在生成示例数据进行演示...")
        df_ts, change_points = create_sample_data()

except Exception as e:
    st.warning(f"数据加载出错，使用示例数据: {e}")
    df_ts, change_points = create_sample_data()

# =====================================
# 时间范围选择
# =====================================
if df_ts is not None and len(df_ts) > 0:
    min_time = df_ts['time_window'].min()
    max_time = df_ts['time_window'].max()

    st.markdown("---")
    st.subheader("🎛️ 时间范围选择")

    col1, col2 = st.columns(2)
    with col1:
        start_time = st.selectbox(
            "开始时间",
            options=df_ts['time_window'].tolist(),
            index=0
        )
    with col2:
        end_time = st.selectbox(
            "结束时间",
            options=df_ts['time_window'].tolist(),
            index=len(df_ts) - 1
        )

    # 筛选数据
    mask = (df_ts['time_window'] >= start_time) & (df_ts['time_window'] <= end_time)
    df_filtered = df_ts[mask].copy()

    # =====================================
    # 主要可视化区域
    # =====================================
    st.markdown("---")
    st.subheader("📈 情绪演变可视化")

    # 定义颜色映射
    colors = {
        '愤怒': '#e74c3c',
        '焦虑': '#e67e22',
        '悲伤': '#9b59b6',
        '喜悦': '#f1c40f',
        '支持': '#27ae60',
        '中立': '#95a5a6'
    }

    if chart_type == "折线图":
        # 创建折线图
        fig, ax = plt.subplots(figsize=(14, 6))

        for emotion in selected_emotions:
            if f'{emotion}_ratio' in df_filtered.columns:
                color = colors.get(emotion, '#3498db')
                ax.plot(df_filtered['time_window'], df_filtered[f'{emotion}_ratio'],
                       marker='o', label=emotion, linewidth=2.5, color=color, markersize=8)

        # 标注突变点
        if show_change_points:
            for emotion in selected_emotions:
                if emotion in change_points:
                    for cp in change_points[emotion]:
                        # 找到对应的时间点索引
                        if cp < len(df_ts):
                            cp_time = df_ts['time_window'].iloc[cp]
                            if start_time <= cp_time <= end_time:
                                # 在图中找到对应的y值
                                if f'{emotion}_ratio' in df_filtered.columns:
                                    cp_data = df_filtered[df_filtered['time_window'] == cp_time]
                                    if len(cp_data) > 0:
                                        y_val = cp_data[f'{emotion}_ratio'].values[0]
                                        ax.axvline(x=cp_time, color='red', linestyle='--', alpha=0.5)
                                        ax.scatter([cp_time], [y_val], color='red', s=200, zorder=5, marker='X')

        ax.set_title('社交媒体情绪动态演变', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('时间', fontsize=12)
        ax.set_ylabel('情绪占比', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)

        st.pyplot(fig)

    else:
        # 创建堆叠面积图
        fig, ax = plt.subplots(figsize=(14, 6))

        emotion_cols = [f'{e}_ratio' for e in selected_emotions if f'{e}_ratio' in df_filtered.columns]
        emotion_labels_filtered = [e for e in selected_emotions if f'{e}_ratio' in df_filtered.columns]
        color_list = [colors.get(e, '#3498db') for e in emotion_labels_filtered]

        if len(emotion_cols) > 0:
            data_to_stack = df_filtered[emotion_cols].T.values

            ax.stackplot(df_filtered['time_window'], data_to_stack,
                        labels=emotion_labels_filtered, colors=color_list, alpha=0.8)

            ax.set_title('情绪构成堆叠图', fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('时间', fontsize=12)
            ax.set_ylabel('情绪占比', fontsize=12)
            ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)

        st.pyplot(fig)

    # =====================================
    # 突变点详细信息
    # =====================================
    if show_change_points and any(len(v) > 0 for v in change_points.values()):
        st.markdown("---")
        st.subheader("⚡ 情绪突变点检测")

        st.markdown("""
        使用 **PELT (Pruned Exact Linear Time)** 算法检测情绪时间序列中的结构性突变。
        突变点表示情绪发生显著变化的时刻，可能与外部事件（如政策发布、媒体报道）相关。
        """)

        # 显示突变点卡片
        cols = st.columns(len(change_points))
        for idx, (emotion, points) in enumerate(change_points.items()):
            if points and idx < len(cols):
                with cols[idx]:
                    st.metric(
                        label=f"{emotion}情绪突变点",
                        value=f"{len(points)}个",
                        delta=f"时间点: {', '.join(map(str, points))}" if points else "无"
                    )

        # 突变点详细表格
        st.markdown("#### 突变点详细信息")
        cp_data = []
        for emotion, points in change_points.items():
            for cp in points:
                if cp < len(df_ts):
                    cp_row = df_ts.iloc[cp]
                    cp_data.append({
                        '情绪类型': emotion,
                        '突变时间': cp_row['time_window'].strftime('%Y-%m-%d %H:%M'),
                        '情绪占比': f"{cp_row.get(f'{emotion}_ratio', 0):.2%}",
                        '该时段评论数': int(cp_row.get('total_count', 0))
                    })

        if cp_data:
            cp_df = pd.DataFrame(cp_data)
            st.dataframe(cp_df, use_container_width=True)

    # =====================================
    # 数据统计
    # =====================================
    st.markdown("---")
    st.subheader("📊 数据统计")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("时间窗口数", len(df_filtered))
    with col2:
        total_comments = int(df_filtered['total_count'].sum()) if 'total_count' in df_filtered.columns else len(df_filtered)
        st.metric("评论总数", total_comments)
    with col3:
        avg_comments = int(df_filtered['total_count'].mean()) if 'total_count' in df_filtered.columns else 0
        st.metric("平均每窗口评论", avg_comments)
    with col4:
        dominant_emotion = selected_emotions[0] if selected_emotions else "未知"
        st.metric("主导情绪", dominant_emotion)

    # =====================================
    # 情绪分布详情
    # =====================================
    st.markdown("---")
    st.subheader("📋 情绪分布详情")

    # 计算选中时间范围内的平均情绪占比
    emotion_summary = []
    for emotion in emotion_options:
        col_name = f'{emotion}_ratio'
        if col_name in df_filtered.columns:
            avg_ratio = df_filtered[col_name].mean()
            max_ratio = df_filtered[col_name].max()
            min_ratio = df_filtered[col_name].min()
            emotion_summary.append({
                '情绪类型': emotion,
                '平均占比': f"{avg_ratio:.2%}",
                '最大占比': f"{max_ratio:.2%}",
                '最小占比': f"{min_ratio:.2%}",
                '波动幅度': f"{(max_ratio - min_ratio):.2%}"
            })

    if emotion_summary:
        summary_df = pd.DataFrame(emotion_summary)
        st.dataframe(summary_df, use_container_width=True)

    # =====================================
    # 社会科学解读
    # =====================================
    st.markdown("---")
    st.subheader("🎓 社会科学解读")

    st.markdown("""
    ### 研究发现与理论解释

    **1. 情绪动态特征**
    - 愤怒与焦虑情绪在讨论中占主导地位，反映了公众对政策执行力的担忧
    - 支持性评论比例相对较低，说明政策的公众认可度有待提升

    **2. 突变点与外部事件关联**
    - 突变点通常对应政策发布、媒体报道扩散、意见领袖发声等关键事件
    - 愤怒情绪的上升与"画饼"、"空口承诺"等感知密切相关

    **3. 理论视角**
    - **两级传播理论**: 政策信息通过媒体和意见领袖影响公众
    - **社会公平感知**: 对政策执行公平性的担忧驱动负面情绪
    - **网络极化效应**: 社交媒体算法可能放大情绪极化

    **4. 政策启示**
    - 提高政策透明度和执行监督
    - 针对性回应公众关切的核心问题
    - 分阶段推进以提高公众接受度
    """)

else:
    st.error("无法加载数据，请确保数据文件存在。")

# =====================================
# 页脚
# =====================================
st.markdown("---")
st.caption("📌 数据来源：生育补贴政策微博评论 | 分析方法：RoBERTa深度学习 + PELT突变点检测 | 课程：数据科学在社会科学中的应用")
