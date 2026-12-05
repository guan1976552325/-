# CryptoQuantLab

从零搭建的数字货币短周期量化研究项目。当前版本研究 **BTC/USDT 现货下一根 5 分钟 K 线的方向**，输出上涨/下跌概率估计及方向信号/观望，不预测精确价格，不连接实盘账户，也不会下单。

## 当前研究基线
- 数据：Binance 公共现货 OHLCV，5 分钟
- 特征：历史收益、EMA 差、RSI、波动率、K 线形态、成交量变化、时间周期
- 模型：逻辑回归、直方图梯度提升
- 验证：按时间顺序留出测试集，分割处做一行 purge
- 评估：多数类基线、准确率、平衡准确率、Brier score、ROC AUC
- 信号：上涨概率 >= 0.55 为 UP；<= 0.45 为 DOWN；中间为 NO_CLEAR_EDGE

概率尚未校准，分类准确率不代表扣除交易成本后可以盈利。当前模型没有历史订单簿/逐笔成交特征。

## 安装
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## 下载历史数据
```bash
crypto-quant download --symbol BTC/USDT --timeframe 5m --limit 20000 --output data/BTCUSDT_5m.csv
```

## 训练、测试并预测下一根 5 分钟 K 线
```bash
crypto-quant research --csv data/BTCUSDT_5m.csv --model both --output results/5m_research.json
```

输出包括样本外测试指标、最新一根已完成 K 线对应的下一根 5 分钟方向概率估计，以及模型文件。

历史回测不能保证未来表现。未完成样本外验证、成本模拟和风险审查前，不应用于真实资金交易。
