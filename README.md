# CryptoQuantLab

Binance 现货数字货币 5 分钟方向研究与纸面交易项目。默认研究 BTC/USDT、ETH/USDT、SOL/USDT，不使用 API Key、不连接账户、不发送真实订单。

## 两种预测目标
- `next_candle_color`：下一根 5 分钟 K 线收盘价相对该 K 线开盘价涨跌。
- `forward_5m_return`：下一根 5 分钟 K 线收盘价相对当前已完成 K 线收盘价涨跌。

这两个目标定义不同，可能出现不同标签和预测结果。

## 模型和验证
- 特征：5m 历史收益、EMA、RSI、波动率、K 线结构、成交量，以及已完成的 15m/1h 趋势特征。
- 模型：逻辑回归、直方图梯度提升，概率使用按时间顺序保留的校准段做 sigmoid 校准。
- 验证：扩展窗口 walk-forward，测试集按时间先后排列，边界 purge 一行。
- 指标：accuracy、balanced accuracy、Brier score、ROC AUC、多数类基准。
- 纸面回测：两个目标、模型集成信号一致时才模拟交易，计入每侧手续费和滑点假设。

## 安装
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## 下载数据并研究三种资产
```bash
crypto-quant research --symbols BTC/USDT ETH/USDT SOL/USDT --download --limit 20000 --model both --folds 4
```
默认数据目录为 `data/`，报告写入 `results/multi_5m_research.json`，模型写入 `models/`。

也可先手动下载单个资产数据，再使用本地 CSV；但当前研究命令默认使用三种资产路径。

## 纸面预测
完成训练并生成模型后：
```bash
crypto-quant paper --symbols BTC/USDT ETH/USDT SOL/USDT
```
仅在检测到新的已完成 5m K 线时写入预测日志 `results/paper_signals.csv`。加 `--once` 可只运行一轮。

## 重要限制
纸面模拟采用 OHLCV 收盘价成交和固定成本，无法完全模拟盘口冲击、排队、资金费率或真实滑点。概率校准也需要在独立时间段继续验证。分类准确率不等于可盈利性。请勿将研究结果视为收益保证或直接用于实盘。
