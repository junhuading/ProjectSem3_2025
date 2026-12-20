# 实验报告素材 / 截图清单（中文工作清单，报告正文须用英文）

> 报告要求来自 `Project Assignment.docx` 和 `Tech Report Structure.docx`：
> 英文正文、删除所有红色说明文字、封面严格按模板；提交
> `ProjectSemester3 Report` PDF（含 Cover Page、Table of Contents、Video URL）。

## 0. 已经具备、可直接放进报告的文件

这些都在树莓派 `/home/djh/projects/ProjectSem3_2025/` 下，也同步到了本地同名目录。

| 内容 | 文件 / 数据 |
|---|---|
| 原始仿真数据 337 行，30 min，7 天 | `data/raw/soil_moisture_simulated.csv`、`data/raw/simulation_metadata.json` |
| 清洗后数据 | `data/processed/soil_moisture_processed.csv` |
| 数据质量统计（缺失、异常值、分组、区间） | `results/data_quality.json` |
| 模型指标（线性回归 / LSTM / 持久性） | `results/model_comparison.md`、`results/metrics.json` |
| 线性回归预测 | `results/predictions_linear.csv`、`results/metrics_linear.json` |
| LSTM 预测、训练历史、权重 | `results/predictions_lstm.csv`、`results/lstm_history.csv`、`models/lstm_weights.npz` |
| 7 张报告用图 | `figures/fig01…fig07`（见下表） |
| 树莓派运行记录 | `docs/PI_EXECUTION.md`、`docs/pi_run_log.txt` |
| 说明文档 | `README.md` |

### 7 张图在报告中的用途

| 图 | 建议放的位置 / 作用 |
|---|---|
| `fig01_soil_moisture_raw_vs_clean.png` | Preprocessing：原始 vs 清洗（缺失、尖峰、平滑） |
| `fig02_temperature.png` | Data / EDA：环境温度时间序列 |
| `fig03_humidity.png` | Data / EDA：相对湿度时间序列 |
| `fig04_linear_prediction.png` | Modeling：线性回归测试集预测 vs 实际 vs 基准 |
| `fig05_lstm_loss.png` | Modeling：LSTM 训练/验证损失、早停（best epoch 89） |
| `fig06_model_comparison.png` | Evaluation：三个模型在测试集上的预测对比（主结果图） |
| `fig07_actual_vs_predicted_scatter.png` | Evaluation：actual vs predicted 散点，斜线 y=x |

## 1. 还需要你截图的“树莓派运行证据”

在电脑 PowerShell 里连接：

```powershell
ssh djh@172.20.10.10
cd ~/projects/ProjectSem3_2025
```

每一条都建议截一张图（Windows 截图快捷键 `Win+Shift+S`），保存到
`C:\Users\djh\OneDrive\文档\deepseek-harness\default-workspace\ProjectSem3_2025\docs\screenshots\`。

### 截图 A：硬件与软件环境（证明在树莓派上）

```bash
hostname
cat /proc/device-tree/model; echo
uname -a
python3 --version
python3 -c "import numpy, PIL; print('numpy', numpy.__version__, 'Pillow', PIL.__version__)"
```

预期：`djh`、`Raspberry Pi 5 Model B Rev 1.1`、`aarch64`、Python 3.13.5、numpy 2.2.4、Pillow 11.1.0。
建议放报告 Introduction / Implementation 的 “development environment”。

### 截图 B：项目目录与文件数量

```bash
pwd
ls -la
ls -lh figures
wc -l data/raw/soil_moisture_simulated.csv data/processed/soil_moisture_processed.csv
```

证明项目和数据在树莓派本机。

### 截图 C：在树莓派上跑完整流程

```bash
bash run_all.sh
```

- 建议截第一段（`==> [1/5] simulate data`）和最后一段（`==> [5/5] evaluate...` → `All done.`）两张，或截整屏。
- 对应完整文字日志：`docs/pi_run_log.txt`。
- 可以多截一条：`tail -5 docs/pi_run_log.txt`。

### 截图 D：原始数据长什么样

```bash
head -10 data/raw/soil_moisture_simulated.csv
```

用于 Data Collection 小节（列：timestamp, soil_moisture_pct, soil_raw_adc, air_temperature_c, air_humidity_pct, source）。

### 截图 E：预处理结果（缺失/异常值/分组/归一化）

```bash
python3 src/preprocess.py
```

它会再次打印：`missing ... 5/2/2`、`outliers detected: 4 ...`、normalization ranges、splits、clean stats。
（如果不想重新生成文件，可用 `cat results/data_quality.json`。）

### 截图 F：模型指标与对比表

```bash
cat results/model_comparison.md
cat results/metrics_linear.json
```

线性回归测试集：MAE 0.489、RMSE 0.587、R² 0.694；LSTM：0.610 / 0.731 / 0.525；持久性：1.314 / 1.507 / −1.019。

### 截图 G：Git 历史（报告 Appendix A 的 “own Git command history”）

```bash
git log --oneline --decorate --graph --all
git log --stat --oneline
git status
git remote -v
```

目前本地（Pi 上）有 3 个提交：`92eec75`、`3e1afc2`、`88ea5d3`；`git remote -v` 仍是空的。

### 截图 H：为什么用仿真数据（Challenges 小节）

```bash
ls -l /dev/i2c* /dev/spidev* 2>&1
grep -nE 'i2c|spi' /boot/firmware/config.txt | head
pinctrl get 2>/dev/null | head
```

预期：没有 `/dev/i2c-1`、没有 `/dev/spidev*`，`config.txt` 里 i2c/spi 被注释，引脚未接传感器。
报告中明确写：**no physical sensor was connected → simulated data permitted by the brief**。

### 截图 I：远程开发连接（可选，但很好看）

- VS Code 窗口标题里带 `[SSH: 172.20.10.10]`，左下角 `SSH: 172.20.10.10` 的截图。
- 或浏览器打开 http://172.20.10.10:8000/ 的项目目录截图。

## 2. 尚未制作、但提交必须的素材

| 材料 | 状态 | 说明 |
|---|---|---|
| Agile Excel：Product Backlog / Sprint Plan / Burndown 表+图（单位 Hours，ACTUAL vs ESTIMATED） | **未做** | 需按模板要求建 Excel，截图表放进 Part 1；`Lab.docx` 有 backlog 练习可参考 |
| 英文报告 PDF | 未做 | 含封面、目录、Video URL、Part 1 + Part 2/3；封面填写 Name/NUIST ID/SETU ID/Email/GitHub URL/Demo Video URL |
| GitHub 仓库 + push + 截图 | **未做（网络超时）** | 需要切校园网或 VPN；push 后截 `git remote -v`、仓库 commits、README 页面 |
| Bilibili 视频 (<10 min) + URL | 未做 | 录屏：`bash run_all.sh` 跑一遍、展示 fig04/06/07、`git log`；上传后把 URL 填到封面和报告 |

## 3. 建议的报告插图顺序

1. Cover Page（模板原样）
2. Table of Contents
3. Video URL（可放目录后或封面）
4. Part 1 — The Agile Process（user stories、Sprint 计划、burndown 表/图；截图来自 Excel）
5. Project Introduction（背景、目标）
6. Hardware & Circuit Connection（如果无传感器：照片 + 说明 + 仿真决定）
7. Data Collection（截图 D + 图 01–03）
8. Data Preprocessing（截图 E + fig01）
9. Modeling（线性回归系数、LSTM 结构/损失 fig04–05）
10. Results & Discussion（fig06/07 + `model_comparison` 表）
11. Challenges & Improvements（无传感器/I2C、网络、小数据、LSTM 不稳；截图 H）
12. Conclusion
13. References / Appendices（A: Git history 截图 G；B: Source Code 或 GitHub 链接）
