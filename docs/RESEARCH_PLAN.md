<!-- Historical audit of the previous prototype. Its trading simulation is not part of the active prediction-only project. -->

# 5 分钟纸面预测复核

## 2026-12-05 历史截点重放

原始 CSV 的三行都在 11:31:38 UTC 记录，输入 K 线的开盘时间都是 11:30 UTC。该线到 11:35 才收盘。原运行环境用了 pandas 3.1.2，时间列的整数单位为微秒。旧过滤代码按纳秒换算再与交易所毫秒时钟比较，让未收盘数据通过。原三条概率不能作为已收盘 K 线驱动的前向预测记录。[原运行及产物](https://github.com/guan1976552325/-/actions/runs/47514835646) · [Binance K 线字段](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints#klinecandlestick-data)

重放只使用当时已经结束的行情。每个币种的 5,000 根 K 线从 11 月 18 日 02:50 UTC 开盘至 12 月 5 日 11:30 UTC 收盘，最后开盘时间为 11:25 UTC。目标区间为 11:30 至 11:35 UTC。11:31:38 发布的看法距目标收盘约 3 分 22 秒。以下是事后复算的研究结果。

| 币种 | K 线实体方向准确率 / 训练期基准 | 收盘到收盘方向准确率 / 训练期基准 | 完整现货往返 | 毛收益 | 扣费净收益 | 纸面动作 |
|---|---|---|---:|---:|---:|---|
| BTC/USDT | 46.74% / 52.28% | 47.31% / 52.28% | 0 | 0.00% | 0.00% | NO_TRADE |
| ETH/USDT | 49.62% / 48.28% | 50.06% / 48.20% | 87 | +7.14% | −17.47% | NO_TRADE |
| SOL/USDT | 51.09% / 52.51% | 50.42% / 52.76% | 8 | +0.19% | −2.18% | NO_TRADE |

各币种的三折样本外回测均覆盖 2,476 个五分钟时段。实体方向与收盘到收盘方向均有标签时，BTC 的 2,473 个样本方向全部一致，ETH 的 2,471 个样本中有 2,470 个一致，SOL 的 2,347 个样本方向全部一致。两个目标共用同一根未来 K 线的收盘价，因此双目标同向提供的额外信息在这段样本里很少。

ETH 两项准确率都超过各折训练期的多数类基准，但两项概率的 Brier 分数仍劣于训练期上涨频率，成本也超过毛收益。BTC 和 SOL 的两项准确率与 Brier 分数均未通过。回测交易次数及净收益衡量通过筛选之前的候选规则，纸面动作使用该段历史筛选之后才确定。

## 回测成交假设

原实现把双看跌信号计入空头收益，并把每根有信号的 K 线当作一次完整往返。修订后的现货账户在持有目标币种与持有 USDT 之间切换。双看涨时，在目标 K 线的开盘价基础上加入买入滑点与手续费。连续看涨时保持仓位，退出时计卖出滑点与手续费。测试结束仍有持仓时按最后收盘价模拟卖出。最大回撤包含初始资金，按各根收盘时的权益计算。开盘后才发布的预测无法追溯取得这个开盘成交价。

## 复现

使用 Python 3.12、pandas 3.1.2、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1、joblib 1.6.0 和 ccxt 4.5.96。模型使用项目固定的随机种子。不同依赖版本可能改变树模型边界及接近阈值的成交次数。

```bash
pip install -e ".[dev]" "pandas==3.1.2" "numpy==2.5.5" "scipy==1.18.1" "scikit-learn==1.9.1" "joblib==1.6.0" "ccxt==4.5.96"
crypto-quant research --download --as-of 2026-12-05T11:31:38.135339Z --symbols BTC/USDT ETH/USDT SOL/USDT --limit 5000 --model both --folds 3 --capital 10000 --fee-bps 10 --slippage-bps 5 --data-dir replay/data --model-dir replay/models --output replay/report.json
pytest -q
```

训练和校准的边界、训练和测试的边界均隔开一根 K 线。模型只用当前和更早的已收盘行情计算特征。平盘或未超过给定变动阈值的时段保留在回测中，单独计入不可评分的方向样本。每折的基准仅用当时可知的训练标签确定。本次复核没有测量其后连续多周的前向表现。
