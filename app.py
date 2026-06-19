import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI智能选股助手", layout="wide")
st.title("📈 AI 智能选股与估值分析")
st.markdown("基于仿真大数据与 AI 模型，提供技术分析、估值与次日涨跌预测")

st.sidebar.header("🔍 参数设置")
stock_code = st.sidebar.text_input("请输入美股代码（如 AAPL）", value="AAPL").upper()
start_date = st.sidebar.date_input("开始日期", value=pd.to_datetime("2022-01-01"))
end_date = st.sidebar.date_input("结束日期", value=pd.to_datetime("2023-12-31"))

@st.cache_data
def load_stock_data(code, start, end):
    dates = pd.date_range(start=start, end=end, freq='B')
    if len(dates) == 0:
        return None

    # 限制最大数据量，防止卡死（可调整为更大值）
    max_len = 1000
    if len(dates) > max_len:
        dates = dates[-max_len:]  # 取最近1000个交易日

    np.random.seed(42)
    returns = np.random.randn(len(dates)) * 0.02
    close = 100 * np.exp(np.cumsum(returns))

    high_low_range = close * 0.01
    open_price = close * (1 + np.random.uniform(-0.005, 0.005, len(dates)))
    high = close + np.abs(np.random.randn(len(dates)) * high_low_range)
    low  = close - np.abs(np.random.randn(len(dates)) * high_low_range)

    low = np.maximum(low, 0.01)
    high = np.maximum(high, low + 0.01)
    open_price = np.clip(open_price, low, high)

    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': np.random.randint(5_000_000, 20_000_000, len(dates)),
        'amount': np.random.randint(100_000_000, 2_000_000_000, len(dates))
    }, index=dates)
    return df

@st.cache_data
def get_fundamentals(code):
    return {
        "市盈率(PE)": "28.5",
        "市净率(PB)": "9.2",
        "总市值": "2,750,000,000,000"
    }

if st.sidebar.button("开始分析"):
    with st.spinner("正在生成仿真大数据..."):
        df = load_stock_data(stock_code, start_date, end_date)

    if df is None:
        st.error("日期范围无效，请重新选择。")
    else:
        # 1. 数据概览
        st.subheader("📊 数据概览（仿真美股日线大数据）")
        st.info(f"共生成 {len(df)} 条日线记录，{df.index.min().date()} 至 {df.index.max().date()}")
        st.dataframe(df.tail(10))

        # 2. 技术指标计算
        with st.spinner("正在计算技术指标..."):
            df['MA5'] = df['close'].rolling(5).mean()
            df['MA20'] = df['close'].rolling(20).mean()

            delta = df['close'].diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.rolling(14).mean()
            avg_loss = loss.rolling(14).mean()
            rs = avg_gain / avg_loss
            df['RSI'] = 100 - (100 / (1 + rs))

            exp12 = df['close'].ewm(span=12, adjust=False).mean()
            exp26 = df['close'].ewm(span=26, adjust=False).mean()
            df['MACD'] = exp12 - exp26
            df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            df['Histogram'] = df['MACD'] - df['Signal']

            df_clean = df.dropna()

        # 3. 绘图（采样防卡死）
        with st.spinner("正在绘制K线图..."):
            # 如果数据点过多，只展示最近300个点用于绘图
            plot_points = 300
            if len(df_clean) > plot_points:
                plot_df = df_clean.iloc[-plot_points:]
            else:
                plot_df = df_clean

            fig = make_subplots(
                rows=3, cols=1, shared_xaxes=True,
                vertical_spacing=0.02,
                row_heights=[0.5, 0.25, 0.25],
                subplot_titles=("K线图与移动平均线（最近300天）", "成交量", "MACD")
            )
            fig.add_trace(go.Candlestick(
                x=plot_df.index, open=plot_df['open'], high=plot_df['high'],
                low=plot_df['low'], close=plot_df['close'], name="K线"
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MA5'], line=dict(color='orange', width=1), name="MA5"), row=1, col=1)
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MA20'], line=dict(color='blue', width=1), name="MA20"), row=1, col=1)

            colors = ['red' if c >= o else 'green' for c, o in zip(plot_df['close'], plot_df['open'])]
            fig.add_trace(go.Bar(x=plot_df.index, y=plot_df['volume'], marker_color=colors, name="成交量"), row=2, col=1)
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MACD'], line=dict(color='red', width=1), name="MACD"), row=3, col=1)
            fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['Signal'], line=dict(color='blue', width=1), name="Signal"), row=3, col=1)
            fig.add_trace(go.Bar(x=plot_df.index, y=plot_df['Histogram'], marker_color='gray', name="柱"), row=3, col=1)
            fig.update_layout(height=700, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)

        # RSI 图
        with st.spinner("正在绘制RSI..."):
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=plot_df.index, y=plot_df['RSI'], line=dict(color='purple')))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="超买")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="超卖")
            st.plotly_chart(fig_rsi, use_container_width=True)

        # 4. AI 模型训练
        with st.spinner("正在训练 AI 模型..."):
            df_clean['return'] = df_clean['close'].pct_change()
            df_clean['volatility'] = df_clean['return'].rolling(5).std()
            df_clean['volume_ratio'] = df_clean['volume'] / df_clean['volume'].rolling(5).mean()
            df_clean['target'] = (df_clean['close'].shift(-1) > df_clean['close']).astype(int)
            features = ['MA5', 'MA20', 'RSI', 'MACD', 'Signal', 'Histogram', 'return', 'volatility', 'volume_ratio']
            df_model = df_clean.dropna(subset=features + ['target'])

            if len(df_model) < 50:
                st.warning("数据量不足（需至少50条）")
                latest_pred = 0  # 占位
            else:
                X = df_model[features]
                y = df_model['target']
                split = int(len(df_model) * 0.8)
                X_train, X_test = X.iloc[:split], X.iloc[split:]
                y_train, y_test = y.iloc[:split], y.iloc[split:]

                model = LogisticRegression(max_iter=1000)
                model.fit(X_train, y_train)
                acc = accuracy_score(y_test, model.predict(X_test))

                st.subheader("🤖 AI 模型预测（次日涨跌）")
                st.success(f"模型测试准确率：{acc:.2%}（测试集 {len(y_test)} 天）")

                latest_pred = model.predict(X.iloc[-1:])[0]
                latest_proba = model.predict_proba(X.iloc[-1:])[0]
                direction = "📈 上涨" if latest_pred == 1 else "📉 下跌"
                st.metric("下一交易日预测方向", direction, delta=f"置信度 {max(latest_proba):.2%}")

                imp = pd.DataFrame({"特征": features, "权重": model.coef_[0]})
                imp["绝对值"] = imp["权重"].abs()
                st.dataframe(imp.sort_values("绝对值", ascending=False))

        # 5. 估值
        st.subheader("💰 基本面估值（模拟）")
        fundamentals = get_fundamentals(stock_code)
        cols = st.columns(3)
        cols[0].metric("市盈率", fundamentals["市盈率(PE)"])
        cols[1].metric("市净率", fundamentals["市净率(PB)"])
        cols[2].metric("总市值", fundamentals["总市值"])

        # 6. 综合建议
        st.subheader("🎯 综合投资建议")
        latest = df_clean.iloc[-1]
        signals = []
        if latest['MA5'] > latest['MA20']:
            signals.append("✅ MA5 在 MA20 之上（多头）")
        else:
            signals.append("❌ MA5 在 MA20 之下（空头）")
        if 30 <= latest['RSI'] <= 70:
            signals.append("⚪ RSI 中性")
        elif latest['RSI'] > 70:
            signals.append("⚠️ RSI 超买")
        else:
            signals.append("💡 RSI 超卖")
        if latest['MACD'] > latest['Signal']:
            signals.append("✅ MACD 偏多")
        else:
            signals.append("❌ MACD 偏空")
        if 'latest_pred' not in locals():
            latest_pred = 0
        if latest_pred == 1:
            signals.append("🤖 AI 预测上涨")
        else:
            signals.append("🤖 AI 预测下跌")

        for s in signals:
            st.write(s)

        score = 0
        score += 1 if latest['MA5'] > latest['MA20'] else -1
        score += 1 if 30 <= latest['RSI'] <= 70 else (1 if latest['RSI'] < 30 else -1)
        score += 1 if latest['MACD'] > latest['Signal'] else -1
        score += 1 if latest_pred == 1 else -1
        if score >= 2:
            st.success("综合建议：偏多，可适当关注")
        elif score <= -2:
            st.error("综合建议：偏空，注意风险")
        else:
            st.info("综合建议：震荡，观望为主")