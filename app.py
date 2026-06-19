import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 设置页面标题和图标
st.set_page_config(page_title="AI智能选股助手", layout="wide")
st.title("📈 AI 智能选股与估值分析")
st.markdown("基于大数据历史行情与 AI 模型，提供技术分析、估值与次日涨跌预测")

# 侧边栏：用户输入股票代码和时间范围
st.sidebar.header("🔍 参数设置")
stock_code = st.sidebar.text_input("请输入A股股票代码（如 600519）", value="600519")
start_date = st.sidebar.date_input("开始日期", value=pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("结束日期", value=pd.to_datetime("today"))

# 缓存数据获取函数，避免每次刷新都重新请求（大数据量下的性能优化）
@st.cache_data
def load_stock_data(code, start, end):
    """
    从东方财富获取A股历史日线数据（前复权）
    返回DataFrame，并体现数据量
    """
    try:
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="qfq"  # 前复权
        )
        if df.empty:
            return None
        # 统一列名：日期、开盘、收盘、最高、最低、成交量、成交额
        df.rename(columns={
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount"
        }, inplace=True)
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
        return df
    except Exception as e:
        st.error(f"数据获取失败: {e}")
        return None

# 加载数据按钮
if st.sidebar.button("开始分析"):
    with st.spinner("正在从大数据平台获取行情数据，请稍候..."):
        df = load_stock_data(stock_code, start_date, end_date)

    if df is None or df.empty:
        st.error("未能获取到数据，请检查股票代码或日期范围。")
    else:
        # ----- 1. 体现大数据来源属性 -----
        st.subheader("📊 数据概览（大数据来源：东方财富 A 股历史日线）")
        st.info(f"共获取到 {len(df)} 条日线记录，时间范围 {df.index.min().date()} 至 {df.index.max().date()}")
        st.dataframe(df.tail(10))  # 展示最近10条

        # ----- 2. 技术指标计算（体现底层Python编程）-----
        # 移动平均线
        df['MA5'] = df['close'].rolling(window=5).mean()
        df['MA20'] = df['close'].rolling(window=20).mean()

        # RSI 14日
        delta = df['close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # MACD
        exp12 = df['close'].ewm(span=12, adjust=False).mean()
        exp26 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp12 - exp26
        df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['Histogram'] = df['MACD'] - df['Signal']

        # 删除NaN行（指标计算初期产生）
        df_clean = df.dropna()

        # ----- 3. 交互式K线图与技术指标 -----
        st.subheader("📉 K线图与技术指标")
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[0.5, 0.25, 0.25],
            subplot_titles=("K线图与移动平均线", "成交量", "MACD")
        )

        # K线
        fig.add_trace(go.Candlestick(
            x=df_clean.index,
            open=df_clean['open'],
            high=df_clean['high'],
            low=df_clean['low'],
            close=df_clean['close'],
            name="K线"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_clean.index, y=df_clean['MA5'], line=dict(color='orange', width=1), name="MA5"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_clean.index, y=df_clean['MA20'], line=dict(color='blue', width=1), name="MA20"), row=1, col=1)

        # 成交量
        colors = ['red' if close >= open else 'green' for close, open in zip(df_clean['close'], df_clean['open'])]
        fig.add_trace(go.Bar(x=df_clean.index, y=df_clean['volume'], marker_color=colors, name="成交量"), row=2, col=1)

        # MACD
        fig.add_trace(go.Scatter(x=df_clean.index, y=df_clean['MACD'], line=dict(color='red', width=1), name="MACD"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df_clean.index, y=df_clean['Signal'], line=dict(color='blue', width=1), name="Signal"), row=3, col=1)
        fig.add_trace(go.Bar(x=df_clean.index, y=df_clean['Histogram'], marker_color='gray', name="柱"), row=3, col=1)

        fig.update_layout(height=800, xaxis_rangeslider_visible=False, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

        # RSI 单独图表
        st.subheader("📊 RSI (相对强弱指标)")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df_clean.index, y=df_clean['RSI'], line=dict(color='purple')))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="超买")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="超卖")
        st.plotly_chart(fig_rsi, use_container_width=True)

        # ----- 4. AI 模型预测（逻辑回归）-----
        st.subheader("🤖 AI 模型预测（次日涨跌）")
        # 构建特征
        df_clean['return'] = df_clean['close'].pct_change()
        df_clean['volatility'] = df_clean['return'].rolling(5).std()
        df_clean['volume_ratio'] = df_clean['volume'] / df_clean['volume'].rolling(5).mean()
        df_clean['target'] = (df_clean['close'].shift(-1) > df_clean['close']).astype(int)  # 1涨，0跌
        features = ['MA5', 'MA20', 'RSI', 'MACD', 'Signal', 'Histogram', 'return', 'volatility', 'volume_ratio']
        df_model = df_clean.dropna(subset=features + ['target'])

        if len(df_model) < 50:
            st.warning("数据量不足，无法训练模型（需要至少50条有效记录）")
        else:
            X = df_model[features]
            y = df_model['target']

            # 时间序列分割：前80%训练，后20%测试
            split_idx = int(len(df_model) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            st.success(f"模型测试准确率：{acc:.2%}（基于最近 {len(y_test)} 个交易日）")

            # 预测最新一天（最后一个完整记录）
            latest_features = X.iloc[-1:].values
            latest_pred = model.predict(latest_features)[0]
            latest_proba = model.predict_proba(latest_features)[0]
            direction = "📈 上涨" if latest_pred == 1 else "📉 下跌"
            st.metric("下一交易日预测方向", direction, delta=f"置信度 {max(latest_proba):.2%}")

            # 特征重要性展示
            st.caption("模型特征权重（绝对值越大越重要）")
            importance_df = pd.DataFrame({"特征": features, "权重": model.coef_[0]})
            importance_df["绝对值"] = importance_df["权重"].abs()
            importance_df = importance_df.sort_values("绝对值", ascending=False)
            st.dataframe(importance_df)

        # ----- 5. 估值信息 -----
        st.subheader("💰 基本面估值（实时）")
        try:
            info_df = ak.stock_individual_info_em(symbol=stock_code)
            pe = info_df[info_df["item"] == "市盈率-动态"]["value"].values
            pb = info_df[info_df["item"] == "市净率"]["value"].values
            market_cap = info_df[info_df["item"] == "总市值"]["value"].values
            if len(pe) > 0:
                st.metric("市盈率(动态)", pe[0])
            if len(pb) > 0:
                st.metric("市净率", pb[0])
            if len(market_cap) > 0:
                st.metric("总市值", market_cap[0])
        except Exception as e:
            st.warning("未能获取估值数据，请稍后重试")

        # ----- 6. 综合建议（简单规则 + AI 预测）-----
        st.subheader("🎯 综合投资建议")
        latest_close = df_clean['close'].iloc[-1]
        latest_ma5 = df_clean['MA5'].iloc[-1]
        latest_ma20 = df_clean['MA20'].iloc[-1]
        latest_rsi = df_clean['RSI'].iloc[-1]
        latest_macd = df_clean['MACD'].iloc[-1]
        latest_signal = df_clean['Signal'].iloc[-1]

        signals = []
        # 均线金叉/死叉
        if latest_ma5 > latest_ma20:
            signals.append("✅ 短期均线MA5在长期均线MA20之上（多头排列）")
        else:
            signals.append("❌ 短期均线MA5在长期均线MA20之下（空头排列）")
        # RSI
        if 30 <= latest_rsi <= 70:
            signals.append("⚪ RSI处于中性区间")
        elif latest_rsi > 70:
            signals.append("⚠️ RSI超买，注意回调风险")
        else:
            signals.append("💡 RSI超卖，可能有反弹机会")
        # MACD
        if latest_macd > latest_signal:
            signals.append("✅ MACD 在信号线之上（偏多）")
        else:
            signals.append("❌ MACD 在信号线之下（偏空）")
        # AI 预测
        if latest_pred == 1:
            signals.append("🤖 AI模型预测下一交易日上涨")
        else:
            signals.append("🤖 AI模型预测下一交易日下跌")

        for s in signals:
            st.write(s)

        # 简单打分
        score = 0
        score += 1 if latest_ma5 > latest_ma20 else -1
        score += 1 if 30 <= latest_rsi <= 70 else (1 if latest_rsi < 30 else -1)
        score += 1 if latest_macd > latest_signal else -1
        score += 1 if latest_pred == 1 else -1
        if score >= 2:
            st.success("综合建议：偏多，可适当关注")
        elif score <= -2:
            st.error("综合建议：偏空，注意风险")
        else:
            st.info("综合建议：震荡，观望为主")