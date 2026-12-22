# 佛典问答的 LoRA 与 QLoRA 对比

本次补充实验已完成四种配置、八组模型输出和 656 条回答的核验。先读 [对比分析](对比分析.md)，再打开 [配对评测页](配对评测.html) 逐题查看。网页使用四组在同一时段的复测速度，[初测表](outputs/comparison.md) 保留各自原始时段的测速数据，二者不可混用。

## 离线复核

在本目录中运行下列命令。数据、四份适配器、原典和评测记录均已收录，不含基座权重。复核无需加载模型。使用 Python 3.10 或更新版本，繁简转换一项依赖 Windows 系统函数。已有 CSV 中保留原始生成文本。

```powershell
python -X utf8 -B src/verify_results.py
python -X utf8 -B src/holdout_audit.py
python -X utf8 -B src/normalize_quotes.py
python -X utf8 -B src/analysis.py
python -X utf8 -B src/dashboard.py
```

核验脚本检查原始输入哈希、四个适配器、更新步数、冻结记录、逐题加权损失、回答对应关系及盲评映射。原始 DeepSeek QLoRA 适配器在 archive/checkpoints/adapter_final，另三份在 checkpoints 下。原实验的 data 和 archive 链接在离线包内已替换为必要文件的副本。盲评表为空白评分模板，边界题记录为模型辅助复核。

## 复跑记录

Qwen QLoRA 首次训练在结束校验时触发异常。bitsandbytes 的 Linear4bit 首次前向会转换普通偏置的数据类型。原脚本对这些偏置按字节比较，无法区分存储格式与数值变化。首次记录和短跑诊断保存在 audit 中，不计入正式结果。修订后对 72 个偏置张量的 147,456 个元素在 FP32 下逐一精确比较，对其余 4,587 个基座张量分别抽查前 128 字节。两轮完整复跑通过检查。两个检查点与原运行的对应权重文件均有相同的 SHA256，详见 [复跑校验](outputs/metrics/qwen_nf4_repeat.json)。训练耗时以通过检查的那次为准。

## 服务器运行记录

打开 [结束时的进度快照](进度.md) 查看上次同步时间和各组完成情况。[配对评测页](配对评测.html) 在浏览器本地打开，选择题目和两列模型即可并排查看原始回答。网页不向外部发送内容。

[数据重叠与留出集复核](outputs/sensitivity.md) 记录了训练数据的生成来源。留出集中有 5 条记录的引文在训练回答中出现过，均属 C02 题组。主结果仍使用全部 64 条。补充分析去掉 C02 整组 6 条，在余下 58 条上复算回答损失。每组完成留出评测后，src/holdout_audit.py 自动更新。原 DeepSeek QLoRA 只记录了总损失，首次评测 Qwen 前会使用原权重补测逐条损失并核对总值。

## 实验分组

|配置|冻结基座|微调方法|运行方式|
|---|---|---|---|
|deepseek_nf4|DeepSeek-V2-Lite-Chat，NF4|QLoRA|沿用 20261221-final 原始两轮实验，补测速度和权重重载|
|deepseek_bf16|DeepSeek-V2-Lite-Chat，BF16|LoRA|独立训练|
|qwen_nf4|Qwen1.5-MoE-A2.7B-Chat，NF4|QLoRA|独立训练|
|qwen_bf16|Qwen1.5-MoE-A2.7B-Chat，BF16|LoRA|独立训练|

每一行各评测关闭和开启适配器两种状态。共四对、八组。DeepSeek 仍是课程指定主模型，Qwen 为对照。所有结果取第 2 轮末权重，测试集不参与选模。普通 LoRA 的基座矩阵保持 BF16，沿用 8 位分页 AdamW 优化器。优化器状态的精度与基座权重的精度是两个独立设置。

- 同一份 5,000 / 63 / 64 数据，固定随机种子 42、批量 4、梯度累积 2、学习率 0.0001、余弦调度、LoRA 秩 8、缩放参数 16、dropout 0.05。每次完整训练 1,250 步。
- DeepSeek 使用 q_proj、kv_a_proj_with_mqa、kv_b_proj、o_proj。Qwen 使用 q_proj、k_proj、v_proj、o_proj。两者均冻结主干及专家，实际适配器参数量分别记录。
- 使用各自原生聊天模板。Qwen1.5-MoE 原生模板会加入默认英文系统消息，DeepSeek 模板不添加该消息。没有额外提供原文或检索结果。52 道自建题和 30 道课程题分别采用 128、192 的最大生成长度，贪心解码，重复惩罚 1.08。按题写入，保留截断和错误。
- 64 条参考答案的 NLL 按各模型原生模板中回答部分的词元数加权，包含结束标记及模板可能附加的换行。困惑度为 exp(NLL)。不同分词器、聊天模板之间不能用这个数直接排名。
- 区分引号片段逐字匹配、书名号出现次数、显式原文归属和保留措辞。保留措辞命中无法直接衡量正确拒答。主观质量、语义性幻觉、说明的相关性需回查原卷并逐题判断。完整八组结果齐备时另生成打乱顺序的 review_blind.csv 和对应的 review_key.csv，未做独立人工评分。
- 速度在每个模型加载后先预热，选 E003、E017、E052，单条生成最多 32 个词元，按生成词元总数除以总耗时。GPU 负载会改变速度和训练时长，不据此单独判定哪种方法更快。

## 运行和复核

本目录已收录核验所需的数据和适配器。运行日志中的用户路径已脱敏。configs/inputs.json 记录两套题目、数据集、原典清单、原适配器及评测文件的 SHA256。Qwen 从 [ModelScope 的 Qwen 仓库](https://modelscope.cn/models/Qwen/Qwen1.5-MoE-A2.7B-Chat) 下载，文件大小和哈希清单位于 outputs/metrics/qwen_files.json。

1. src/fetch_moe.py 断点下载并逐文件验证，src/train.py --check-data 核实模板、长度和答案标签。src/smoke.py 使用临时小型随机模型排查软件兼容性，结果不计入任何模型实验。
2. src/run_pairs.py 以文件锁串行调度。DeepSeek 和 Qwen 普通 LoRA 分别预留 44、41 GiB 的启动空间，Qwen QLoRA 预留 18.5 GiB。这些是队列采用的预估值，实际峰值以训练日志为准。条件不足时每分钟重新检查。若有非空训练目录，程序拒绝覆盖。
3. src/pair_eval.py 对照重新加载的张量，执行 NLL、速度和问答测评。src/compare.py 在一对结果齐全后更新 comparison.md、comparison.csv、citation_details.json 与 answers.csv。答案文件包含原始模型内容。
4. 服务器任务已结束。新的训练应使用单独的工作目录，避免覆盖已有记录。
