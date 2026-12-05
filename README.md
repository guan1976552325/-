# CryptoQuantLab

Binance 现货数字货币 5 分钟方向研究与纸面交易项目。默认研究 BTC/USDT、ETH/USDT、SOL/USDT，不使用 API Key、不连接账户、不发送真实订单。

## 两种预测目标
- `next_candle_color`：下一根 5 分钟 K 线收盘价相对该 K 线开盘价涨跌。
- `forward_5m_return`：下一根 5 分钟 K 线收盘价相对当前已完成 K 线收盘价涨跌。

平盘以及绝对变动不超过 `--min-move-bps` 的样本记为中性。涨跌概率以有方向的样本为条件。回测保留测试期的全部 K 线。报告里的 `target_agreement` 给出两种目标在可比较样本上的实际重合率。

## 模型和验证
- 特征：5m 历史收益、EMA、RSI、波动率、K 线结构、成交量，以及已完成的 15m/1h 趋势特征。
- 模型：逻辑回归、直方图梯度提升，概率使用按时间顺序保留的校准段做 sigmoid 校准。
- 各折按照时间顺序训练、校准、测试，两个边界各隔开一根 K 线。每一折的基准方向和上涨概率只用该折训练期的标签确定。
- 报告列出准确率、平衡准确率、Brier 分数、ROC AUC、基准表现，以及测试时段总根数和可评分根数。
- 现货模拟只持有该币或现金。两个目标的集成上涨概率都达到 55% 时持币，否则持有现金。仓位变化按下一根开盘价和每侧成本模拟，连续持有只算一笔，样本末按最后收盘价平仓。收益与回撤从初始资金算起。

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

下载在请求第一页前冻结交易所时间，缓存 CSV 也按同一个研究截点检查。使用 `--as-of` 可以重放历史时刻。时间戳表示开盘时间，5 分钟后该根 K 线才可用于预测。输入必须按 UTC 五分钟对齐且连续。

## 纸面预测
完成训练并生成模型后：
```bash
crypto-quant paper --symbols BTC/USDT ETH/USDT SOL/USDT
```
仅在检测到新的已完成 5m K 线时写入 `results/paper_signals.csv`，重启后按币种与开盘时间去重。加 `--once` 可只运行一轮。预测沿用训练时的历史起点计算 EMA 等递推指标。

`consensus` 记录原始方向。`paper_action` 只在两个目标的样本外准确率均优于各自训练期多数类基准、Brier 分数均低于各自训练期频率基准、候选现货策略至少完成一笔交易且扣费收益为正时，才允许输出 `LONG`。其余情况输出 `NO_TRADE`。旧模型缺少验证记录时标为 `UNVERIFIED`。

`observed_at` 是预测实际生成时间，`target_open_time`、`target_close_time` 是目标 K 线的区间。`seconds_into_target` 显示生成时这根 K 线已经走了多久。已过期的窗口跳过。纸面日志只记录信号，没有成交回报。

## 重要限制
历史回测假设能在下一根开盘时成交。开盘之后生成的纸面预测不能回填该开盘价。手续费和滑点取固定假设值，真实成交还取决于延迟、价差和流动性。样本外筛选通过后仍需独立时段的前向验证。[原报告复核和复现方法](docs/RESEARCH_PLAN.md)
