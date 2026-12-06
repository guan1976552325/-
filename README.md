# CryptoQuantLab V0.3.1

本项目只研究 BTC/USDT、ETH/USDT、SOL/USDT 的 5 分钟方向预测。不包含模拟交易、持仓、手续费、盈亏台账或真实下单。

## 验收目标

在模型版本冻结、预测只使用当时已经收盘的行情的前提下，检验下一根 5 分钟 K 线方向预测能否在真实前向样本中，相对预先定义的训练期多数类别基准形成稳定正增量，同时概率评分不退化。结论必须按币种、月份、模型和市场状态审计。

- 主目标：next_candle_color，下一根 5 分钟 K 线收盘价相对该根 K 线开盘价的方向。
- 辅助目标：forward_5m_return，下一根 K 线收盘价相对当前已完成 K 线收盘价的方向。它与主目标共用下一根收盘价，不视为独立证据。
- 基准：模型训练期上涨比例形成的固定多数类别概率和方向。基准与模型一起保存在不可变版本中。
- 预测时点：只使用已经完整收盘的 5 分钟 K 线；如果预测进程错过目标 K 线的有效预测窗口，则跳过，不补造历史预测。
- 真实结果：仅在目标 K 线完整收盘后评分。

## 市场状态

趋势状态使用当时已完成的 1 小时 EMA 差：
- UP：EMA gap > 0.1%
- DOWN：EMA gap < -0.1%
- RANGE：其余情况

波动状态使用过去 48 根 5 分钟收益率的实现波动，并以训练窗口分位点作为冻结阈值：
- LOW：低于或等于训练窗口 1/3 分位点
- MID：高于 1/3、低于或等于 2/3 分位点
- HIGH：高于训练窗口 2/3 分位点

walk-forward 每一折只用该折训练区间拟合波动阈值，再应用到后续测试区间；前向预测使用冻结模型版本的阈值。组合成九种 trend_volatility 市场状态。

## 研究和训练

默认下载 30,000 根 5 分钟 K 线，约 104 天：

    crypto-quant research --symbols BTC/USDT ETH/USDT SOL/USDT --download --limit 30000 --model both --folds 4

每次研究生成新的不可变 model_version。模型文件写入 models/<model_version>/，每个币种另有版本 manifest；models/<symbol>__latest.json 只指向最新版本。旧版本不会被覆盖。

## 持续前向预测

    crypto-quant predict --symbols BTC/USDT ETH/USDT SOL/USDT

预测进程启动时加载并冻结所选模型版本，之后不会自动重训或切换版本。手动长期运行时建议显式指定 `--model-version <版本号>`；Windows 任务安装脚本会自动固定安装时的版本。每个新完成的 K 线周期会保存逻辑回归、梯度提升和集成模型的两个目标概率。默认使用 SQLite WAL 数据库：

    results/predictions.sqlite

数据库持久保存预测时间、输入 K 线、目标 K 线、模型版本、概率、固定基准、市场状态、训练数据哈希、逐次预测数据哈希、代码版本，以及收盘后评分的实际方向。每日报告附带模型 lineage 和预测数据哈希覆盖统计。唯一键防止重启后重复记录；两个目标独立评分，一个目标已评分不会阻止另一个目标补录。

Windows 安装好项目并完成一次研究训练后，可在项目根目录执行以下命令，自动安装登录启动的持续预测任务和每日 00:10 报告任务：

    powershell -ExecutionPolicy Bypass -File .\deploy\windows\install_prediction_tasks.ps1

安装脚本会读取 BTC、ETH、SOL 三个 latest manifest，确认它们属于同一 model_version，并将该版本显式写入任务启动参数；进程异常重启后仍会加载同一个冻结版本，不会因 latest 指针更新而切换模型。需要切换版本时，先停止旧任务，再重新安装任务。任务计划程序会在进程异常退出后尝试重启预测进程。预测进程只在当前 Windows 用户登录期间运行；电脑休眠或关机时不会产生预测。SQLite 数据库保存在本机 results 目录，建议定期备份整个 results 目录。

预测进程应在长期运行的电脑或服务器上持续运行。GitHub Actions 的一次性 runner 不作为长期预测台账，也不用于声称持续前向验证。

## 生成审计报告

    crypto-quant report --db results/predictions.sqlite --output results/forward_report.json

历史 walk-forward 的逐根预测和市场状态保存在 results/walk_forward_predictions.csv；每行包含模型版本、验证折、折内训练数据哈希、全量训练数据哈希、代码版本、实际标签、基准概率和市场状态。报告按 symbol × target × model_version × model × month × regime 分层，不会把不同冻结版本的前向结果混在一起，包含样本数、准确率、平衡准确率、基准准确率、准确率增量、Brier、基准 Brier、Brier 改善、ECE 和 95% 置信区间。准确率增量、Brier 改善和 ECE 改善的区间采用 12 根 K 线区块的 circular moving-block bootstrap，400 次重采样。

## 结论门槛

- 少于 30 个有实际评分记录的 UTC 日期，或每币种少于 1,000 个有效方向样本：INSUFFICIENT_DATA。只计算首尾日期跨度、不计算中间没有预测的日期。
- 达到初步样本量且准确率增量的 95% 区间下界大于零、Brier 改善区间下界不小于零：最多标记为 PROVISIONAL_POSITIVE_INCREMENT。
- 稳定结论优先要求至少 90 天，并且九种市场状态各至少 200 个有效样本；还必须通过准确率增量、Brier 改善和 ECE 改善的置信区间检查。主目标是唯一验收依据，辅助目标不与主目标合并。
- 任何样本不足、置信区间跨零或校准退化，都不能宣布模型具有稳定优势。

模型概率不是保证。历史 walk-forward 结果不等于真实前向结果；工程测试通过也不等于预测优势成立。
