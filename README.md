# CryptoQuantLab

Binance 现货数字货币 5 分钟涨跌预测项目。默认研究 BTC/USDT、ETH/USDT、SOL/USDT。项目只负责行情读取、模型训练、历史预测验证和持续预测记录，不包含交易、模拟成交、持仓、手续费、盈亏台账或下单功能。

## 两种预测目标
- `next_candle_color`：下一根 5 分钟 K 线收盘价相对该 K 线开盘价涨跌。
- `forward_5m_return`：下一根 5 分钟 K 线收盘价相对当前已完成 K 线收盘价涨跌。

两个目标会分别训练和评估。由于它们都使用下一根 K 线收盘价，方向可能高度一致；报告会计算实际同向率，不把它们当成两份独立证据。

## 模型和历史验证
- 特征：5m 历史收益、EMA、RSI、波动率、K 线结构、成交量，以及已完成的 15m/1h 趋势特征。
- 模型：逻辑回归、直方图梯度提升；使用时间顺序保留的校准段做 sigmoid 概率校准。
- 验证：扩展窗口 walk-forward；每折只用过去数据训练和校准，再预测后续时间段。
- 指标：准确率、平衡准确率、Brier 分数、ROC AUC、训练期基准准确率，以及按月表现。
- 历史长度：默认下载 30,000 根 5m K 线，约 104 天。报告明确标注是否达到 90 天建议长度。

## 安装
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## 下载历史数据、训练并验证
```bash
crypto-quant research --symbols BTC/USDT ETH/USDT SOL/USDT --download --limit 30000 --model both --folds 4
```
默认行情缓存位于 `data/`，研究报告写入 `results/direction_research.json`，模型文件写入 `models/`。

## 持续预测
训练完成后：
```bash
crypto-quant predict --symbols BTC/USDT ETH/USDT SOL/USDT
```
程序每当发现新的已完成 5m K 线，就为三个币种分别生成预测，写入 `results/predictions.csv`。加 `--once` 可每个币种只预测一次。

预测记录包含：
- 预测生成时间、输入 K 线时间和目标 K 线时间
- 两个预测目标的上涨概率、方向分类和信号
- 逻辑回归、梯度提升各自的概率
- 目标 K 线收盘后补录的真实方向和预测是否正确

历史结果只在目标 K 线完整收盘后评分。准确率统计按实际已评分样本计算，不把尚未发生的预测计入。

## 重要限制
模型概率不是确定性置信度，历史 walk-forward 成绩也不保证未来表现。需要持续观察不同月份和市场状态下的样本外结果，再判断模型是否有稳定预测优势。
