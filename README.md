# 智联芯流（ZhiLian XinLiu）

智联芯流是一个面向 DNN 神经元分组与 NoC 映射优化的开源工具。  
项目采用 SA-SA 两阶段模拟退火策略：

- 第一阶段：在负载约束下进行神经元分组，降低跨组通信权重
- 第二阶段：在二维 Mesh NoC 上进行组到 PE 的映射，降低通信距离成本

当前仓库核心文件：

- `sasa.py`：算法主实现（神经元分组 + NoC 映射）
- `run_sa_sa.py`：命令行工具入口（参数化运行与结果导出）

## 项目特性

- 两阶段优化流程完整可复现
- 支持网络结构、PE 数、退火参数、剪枝率等自定义
- 支持仅运行分组阶段或运行完整流程
- 自动导出结构化 JSON 结果，便于后续分析与可视化

## 环境准备

1) 创建虚拟环境（推荐）

```bash
python -m venv sa
```

2) 激活虚拟环境（Windows PowerShell）

```powershell
.\sa\Scripts\Activate.ps1
```

3) 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

运行完整流程（分组 + 映射）：

```bash
python run_sa_sa.py --arch 120,84,10 --p 36 --max-iter 5000 --output result.json
```

只运行第一阶段（神经元分组）：

```bash
python run_sa_sa.py --arch 120,84,10 --p 36 --max-iter 5000 --skip-mapping --output result.json
```

## 参数说明

- `--arch`：网络结构，逗号分隔，如 `120,84,10`
- `--p`：目标分组数 / PE 数（必须是完全平方数）
- `--delta`：分组负载放宽参数，默认 `1.0`
- `--alpha`：降温系数，默认 `0.999`
- `--t-min`：最小温度，默认 `1e-3`
- `--pruning`：剪枝率（0~1），默认 `0.0`
- `--max-iter`：固定迭代次数，默认 `5000`
- `--seed`：随机种子（可选）
- `--skip-mapping`：仅执行第一阶段
- `--output`：结果 JSON 输出路径

## 输出结果

程序会将配置和优化结果写入 JSON 文件，主要包括：

- 分组指标：`best_weight`、`initial_weight`、`grouping_time`
- 映射指标（若执行）：`best_cost`、`initial_cost`、`mapping_time`
- 结构化结果：`best_groups`、`best_mapping`、`initial_mapping`

## 适用场景

- 论文算法复现与对比实验
- 挑战杯项目展示与技术说明
- DNN + NoC 映射优化课程设计
- 组合优化与启发式算法教学示例
