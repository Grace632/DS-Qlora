# 基于 DeepSeek 微调的佛教经典问答助手

本包对应 2026 年 12 月 21 日的两轮 QLoRA 实验。以下命令均从解压后的项目根目录执行。

## 主要结果

| 评测项目 | Base | QLoRA |
|---|---:|---:|
| 64 条留出回答的平均负对数似然（按词元加权） | 4.5526 | 2.2773 |
| 自建 52 题的平均回答字符数 | 187.5 | 90.2 |
| 自建 52 题的引用标记率 | 36.5% | 75.0% |
| 自建 52 题含完整书名号的回答数 | 11 | 37 |
| 自建 52 题带引号片段的逐字匹配数 | 0/3 | 1/17 |
| 课程 30 题带引号片段的逐字匹配数 | 0/3 | 0/12 |

引用标记也包含普通引号。微调模型的 17 条显式“《书名》原文”均无法在所标经典中逐字定位。两种提取规则可能重合，不可合并计算。回答未经专家核定。

## 交付内容

- `report/` 含 Word 实验报告、14 页汇报、20 例幻觉分析和 82 题双模型评测明细。
- `data/` 含 CBETA 原卷、来源清单、文本块、种子及候选数据、SFT 数据与题库。保留原卷中的 CBETA 来源说明。
- `src/` 含原典清洗、候选筛选、自动扩充、训练、推理、配对评测、引文审计和作图源码。
- `checkpoints/adapter_final/` 含最终适配器权重和配置，不含基座和优化器状态。
- `outputs/logs/` 含训练、重载、推理与评测日志。E003 的交互复测记录在 live_chat.log 中。两种模式的原始答案均与存档一致。
- `outputs/metrics/` 含训练和数据检查记录。`outputs/evaluation/` 含原始生成、NLL、词面统计与核验重放结果。

## 不加载模型的复核

使用 Python 3.12 标准库即可执行。脚本在临时目录清洗 2,000 条候选，将结果与 V2 三份数据及清洗报告逐项比较，再从已保存的 4,505 条生成记录和 495 条原训练样本重建训练集。脚本核查原卷哈希、问题交集、引文来源、权重文件头、训练记录、评测配对、词面统计和交互日志。GPU 损失取自原始运行记录。复核结果另写入 data_recheck.json、summary_recheck.json 和 guard_replay.json。

```bash
python -X utf8 -B src/verify_results.py
```

## GPU 推理

实测环境为 Linux、Python 3.12.16、RTX PRO 6000 Blackwell、PyTorch 2.8.0+cu128。requirements.txt 记录主要库版本。安装命令供新环境使用，本次运行复用了已有环境。将 [DeepSeek-V2-Lite-Chat](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat) 的完整模型与分词器放入 `models/DeepSeek-V2-Lite-Chat/`，也可以将该目录链接到已有副本。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6
python src/test_model.py --adapter checkpoints/adapter_final
python src/chat.py --mode qlora --temperature 0 --max-new-tokens 128
```

输入 `/clear` 清空历史，`/mode base` 或 `/mode qlora` 切换模式，`/quit` 结束。独立对照时切换前请清空历史。可添加 `--system-prompt-file configs/system_prompt_final.txt`。

交付版默认按卷检查“《书名》原文：……”等显式引文。未匹配时隐藏整个回答，未检测到这种格式时给出未核实提示。加 `--raw` 可观察原始输出。配对评测和服务器交互复测均使用原始输出。新增核验规则已在本地离线重放验证，不能判断义理和相关性，会漏掉其他表达或误拒因版本差异而无法匹配的文本。

## 训练与评测复现

正式配置为 configs/qlora_final.yaml。复现实验使用参数相同且另存权重的 qlora_replay.yaml。脚本拒绝覆盖非空训练目录。以下评测使用随包附带的适配器，对新训练模型评测时将路径改为 checkpoints/adapter_replay。

```bash
python src/train.py --config configs/qlora_replay.yaml --check-data
python src/train.py --config configs/qlora_replay.yaml
python src/evaluate.py --adapter checkpoints/adapter_final --output outputs/evaluation/base_vs_replay.json
python src/analyze_evaluation.py --input outputs/evaluation/base_vs_replay.json --output outputs/evaluation/summary_replay.json
python src/evaluate_official.py --adapter checkpoints/adapter_final --output outputs/evaluation/official30_replay.json
python src/evaluate_official.py --adapter checkpoints/adapter_final --system-prompt-file configs/system_prompt_final.txt --output outputs/evaluation/official30_system_replay.json
python src/heldout_loss.py --adapter checkpoints/adapter_final --output outputs/evaluation/heldout_replay.json
```

数据重做请使用项目副本。依次运行 `python src/preprocess.py`、`python src/clean_qa.py` 和 `python src/expand_sft.py --batch 32`。扩充脚本按 reviewed_5k.jsonl 断点续作；若需从头生成，在副本中将该文件另行备份并改名。扩充使用 BF16 基座，需要比 4-bit 推理更多的显存。硬件、库版本和生成批次会影响结果。核对本次训练使用的数据时优先运行离线复核脚本。

主评测未向模型提供检索结果。验证集与测试集按样本隔离，未实施整部经典留出。模型生成样本经过同模型筛选，可能存在共同偏差。报告中的 20 条案例为 AI 辅助选例分析，不用于推断总体幻觉率。

