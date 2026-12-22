# 佛教经典问答助手 · 2026 年 12 月实验

主模型为 DeepSeek-V2-Lite-Chat，对照模型为 Qwen1.5-MoE-A2.7B-Chat。训练使用 5,000 条问答，验证和留出测试分别为 63、64 条。各训练两轮，固定测试题和解码参数。

- [最新课程汇报 PPT（含讲稿）](slides/BUPT-Buddhist-QA.pptx)
- [主实验报告与复现步骤](deepseek/README.md) · [原版 QLoRA 报告及明细](deepseek/report/)
- [LoRA 与 QLoRA 对比分析](comparison/对比分析.md) · [656 条原始回答](comparison/outputs/answers.csv) · [离线交互评测页](comparison/配对评测.html)
- [数据复核统计](review/统计.json) · [33 条引文待核清单](review/引文待核清单.csv)

## 实测结论

|基座|普通 LoRA 留出 NLL|QLoRA 留出 NLL|QLoRA 节省的峰值分配显存|
|---|---:|---:|---:|
|DeepSeek|2.2470|2.2773|54.1%|
|Qwen-MoE|2.5153|2.5545|56.1%|

NLL 仅限同一模型内比较。四个微调配置共有 114 条可识别书名的显式引文，去除 4 条末尾含替换字符的记录后，余下 110 条仍未整段匹配原书。未匹配不能直接折算为幻觉率。模型输出只供实验研究。

## 本地复核

从本目录开始，使用 Python 3.12 运行。以下两组核查不需要显卡。建议在副本中运行，主实验复核会重建部分统计文件。

~~~bash
cd deepseek
python -X utf8 -B src/verify_results.py
cd ../comparison
python -X utf8 -B src/verify_results.py
~~~

在 Windows 上还可执行 review/check_data.py 重建待核清单和统计文件。PPT 和配对评测页请下载后打开。复核及训练配置分别见 [主实验](deepseek/) 和 [补充实验](comparison/README.md)。仓库保留四份最终适配器，不包含基座模型、优化器状态和服务器连接信息。原典来自 CBETA，版本、原卷链接和使用声明见 [原典清单](deepseek/data/raw/cbeta/sources.json)。代码与数据整理使用了 AI 辅助。人工独立盲评、检索增强和新版数据对照尚未开展。
