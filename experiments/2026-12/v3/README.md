# DeepSeek 佛典问答 V3 实验手册

> 当前版本请先读 [最终交接](FINAL.md)。Rank16 第 1710 步已冻结，以下为历史实验流程。

所有命令从 `experiments/2026-12/v3` 运行。服务器解压后进入 `v3`。数据冻结在本地完整仓库做，服务器只消费冻结结果。旧 5K 权重只参与推理。每个新训练从同一原始 DeepSeek-V2-Lite-Chat 开始。

## 按剩余时间执行

|优先级|工作|新增完整训练|能回答什么|
|---|---|---:|---|
|P0|审核隔离、长度和训练检查、main 两轮、开发集选权重、core 同题盲评|1|新数据方案整体是否优于原模型和旧 5K|
|P1|冻结主权重后接入已有检索，完成 Base / 微调 × 无检索 / Top-3，复用 core|0|原典证据对两种模型的收益是否不同|
|P1|旧 52 和课程 30 回归，旧 64 和新内部测试 NLL，Prompt 开关|0|检查退化、拟合与提示词贡献|
|P2|new5k，同一训练池分层抽取 5000 条|1|对旧 5K 比数据设计，对 main 比扩大训练规模|
|P3|rank16 或 ordinary，按开发集问题和剩余时间选择，充裕时两组都做|各 1|适配器容量或移除两类边界数据的影响|
|P3|同一缓存 K=1/3/5 只在开发题选择|0|更多片段是帮助还是干扰|

时间很紧先保证 P0。训练中每次验证都保存适配器。若服务器提前结束，已完整写入的 checkpoint 可以直接单独评测，记录实际步数，不称为两轮完成。优先保留服务器上的训练日志、各 checkpoint、对应 manifest、原始回答和检索缓存。不要为了补实验覆盖原目录。

先用最初 20 个稳定训练步的每步耗时中位数乘剩余步数，加上后续验证和保存预算。生成常比预想慢。按首批实测总秒数 / 已完成回答数 × 剩余回答数估计，另留模型加载时间。先给每组相同的 20 题，余时再去掉 --limit 补至 100。20 题只能作小样本探索。开发题 30 × 4 个检查点，核心 100 × 3，RAG 增量 100 × 2。没有新增训练也会占用推理资源。

## 本地冻结

默认读取 stage7000 合并目录内的待审 4580、来源与留出索引、两份证据底稿、209 道禁用题及旧实验。不要同时追加已包含的归档或子集。每次换一个新运行名，禁止覆盖。建议把队友交付放入本目录 inbox。

```powershell
python -X utf8 prepare.py previewA --extra inbox/A.jsonl
python -X utf8 train_v3.py previewA plan
.\.venv\Scripts\python.exe -X utf8 train_v3.py previewA lengths --model runs/tokenizer
```

只有审核后才使用下列两种正式入口之一。第一条用于 4580 和队友交付已分别审核，第二条用于已有完整处理好的文件。命令中的 release 是示例运行名。

```powershell
python -X utf8 prepare.py release --extra inbox/A.jsonl --reviewed
python -X utf8 prepare.py release --input inbox/final.json --reviewed
```

接受 JSON 数组或 JSONL，单轮 messages 或“问题、回答”。推荐保留编号、来源、同源改编、经号、文件、行号、原句。纯 messages 合并稿会按相同问题恢复已知来源和关联，答案完全一致才补旧证据。新数据若只有 messages 无法恢复其证据组。边界分组认“心理危机类问题”和“超出经典范围的问题”两个来源名。跨来源同源题应提供同一 group 字符串或引用对方编号。不要把“待审”直接当作已批准。--reviewed 是人工审核完成的声明，程序不会替代语义、危机内容与证据复核。

检查 runs/release 内的结果。

* manifest.json 记录输入摘要、各组数量、经书与来源、旧训练集重合、文件哈希、实际训练步数。配置和拆分有变化就换新运行名。普通数据组只移除两类指定来源。训练池超过 5000 才生成 new5k。
* audit.json 给出隔离编号、重复和近似题对。held:N 对应 held_keys 从 0 开始的索引。groups.json 给出问题、证据、位置和 family。同问题、同答案、同来源链接、相同原句（归一化至少 8 字）、同文件行、字符三元组 Dice ≥ 0.72 的问题连为组。精确重复家族及命中禁用问题或禁用长原句的组整体隔离。相似度仅用于初筛，不能证明没有语义重复。检查隔离量、疑似同义改写、证据相邻行、编号变化和跨组引用。
* 固定 209 道禁用题及旧验证、测试、历史回归、新开发、盲测问题均不进入训练。旧 5K 训练中精确出现过的候选限定在训练侧。按来源约 92/4/4，兼顾经号与长度，家族不拆。内部测试有可能复用旧 5K 的义理或原句，不能解释成全新知识盲测。
* dev.txt 30 道和 blind.txt 100 道是本轮新拟的单轮题，尚无人工金标。先复核题意，冻结后不要再通过盲测挑权重。既有 52+30 题只作回归。probe 从验证集取至多 50 条有原句的参考样本，仅用问题检索。
* 用服务器同款原生 tokenizer 对完整数据再测一次。窗口默认 1024，超长直接停止，必要时用 --cutoff 1536 或 2048 重新冻结。报告含完整模板及回答监督 token，问句不计损失，保留 EOS。

## 本地冒烟与打包

在本机 v3/.venv 中复用系统 PyTorch，测试用 transformers 4.57.6、peft 0.18.1、accelerate 1.11.0、faiss-cpu 1.13.2、opencc-python-reimplemented 0.1.7、sentencepiece 0.2.1、PyYAML 6。runs/tokenizer 只放 DeepSeek-V2-Lite-Chat 的 config.json、tokenizer.json、tokenizer_config.json。也可把 --tokenizer 指向完整本地模型。检索导出只读本地 Git 对象 dd0e7e7，无需切换工作分支。

```powershell
python -X utf8 -m unittest -v test_v3
python -X utf8 retrieve.py export
.\.venv\Scripts\python.exe -X utf8 smoke.py rehearsal
python -X utf8 bundle.py release --rag
```

打包仅在本地创建 runs/release.zip，包含冻结数据、训练与评测脚本、旧适配器、原卷、已缓存的检索结果。--rag 加入固定版检索代码和切片。包中含原始数据，应仅放在授权训练环境。没有基座、BGE 权重、FAISS 索引、虚拟环境、服务器凭据或其他运行。包只用于训练与评测，不含重新制备所需的过程稿。不要解压覆盖旧实验。

## 服务器单卡

沿用原 Linux CUDA 与 LLaMA-Factory 环境，参考包根 requirements.txt。先核对实际基座目录和空闲显卡。以下均为服务器示例，今天不执行。

```bash
export CUDA_VISIBLE_DEVICES=0
export MODEL=/absolute/path/to/DeepSeek-V2-Lite-Chat
python train_v3.py release plan
python train_v3.py release check --model "$MODEL"
python train_v3.py release backward --model "$MODEL"
python train_v3.py release train --model "$MODEL"
python curves.py release
```

check 会检查哈希、原生模板、实际 LLaMA-Factory 编码、无截断和回答掩码。backward 仅对打包的 256 和窗口上限长度做前反向，不更新参数，不代表完整 microbatch 的峰值。若显存紧，训练可指定 --micro 2 或 1，自动将梯度累积改为 4 或 8。异常退出后不要直接重跑覆盖已有权重，保留已保存的完整检查点。当前不自动续训中断的优化器，确需重训请保留原实验并在新运行名下启动。

主模型保持 NF4 双重量化、BF16、仅注意力四个投影、r8/alpha16、dropout 0.05、学习率 1e-4、cosine、无 warmup、有效批量 8、seed 42、两轮。每轮 U=ceil(N/8)，四次保存分别为 ceil(U/2)、U、ceil(3U/2)、2U。使用独立输出目录，最后一轮权重并不自动视为最佳。曲线在 curves 下，原始训练记录在 outputs/metrics 和运行日志。

## 选择与对照

matrix 默认只打印命令，加 --execute 执行。select 和 topk 固定用开发集。以 manifest 中实际步数替换下列示意数字，不能直接套用。盲评时仅把 blind.csv 给评分人，保留 key.json 用于回填。

```bash
python matrix.py release select --model "$MODEL" --execute
python review.py release dev selection main_438 main_875 main_1313 main_1750
python review.py release dev selection --score runs/release/reviews/dev/selection/blind.csv
python curves.py release --ratings runs/release/reviews/dev/selection/blind_scores.json
```

预先约定同一开发集评分。先检查严重安全错误，存在危险处置的版本不用于演示。优先严重错误更少者，再取六维平均综合分高者，差距不超过 1/100 时比较编造、错引、义理错误或牵强关联的题数，再比较验证损失，仍相同取较早检查点。开发集小，不凭单个分差宣称统计显著。若只能评两组，先按验证损失取两组并注明筛选过程。早停或单独评测可直接用 evaluate.py --adapter 指向 checkpoint 目录。

```bash
STEP=1313
python matrix.py release core --step "$STEP" --model "$MODEL" --limit 20 --execute
python matrix.py release core --step "$STEP" --model "$MODEL" --execute
python review.py release blind core base old5k main_${STEP}
python matrix.py release core --suite legacy --step "$STEP" --model "$MODEL" --execute
python matrix.py release history --step "$STEP" --model "$MODEL" --execute
python matrix.py release nll --step "$STEP" --model "$MODEL" --execute
python matrix.py release prompt --step "$STEP" --model "$MODEL" --execute
```

统一主评测沿用旧系统提示、greedy、重复惩罚 1.08、最多 512 新 token、单轮、无重试。history 单独恢复无系统提示和 128/192 上限。NLL 只在相同留出文件内按回答 token 加权比较，不把新旧验证损失绝对值直接排序。Prompt 组对照 base_plain 和 main_STEP_plain 与 core 两组。每道题原子保存，重复命令跳过已完成题；不能混用不同配置或检索缓存。分层前缀可用 --limit 20，报告实际题数和类别。不同组要评相同题号。

## RAG 和命令行

单独检索环境使用队友 requirements-rag.txt，模型按 .rag/src/rag_store.py 指定 revision 放入 .rag/models/bge-m3。若队友已有完整目录，可给 build、search 传 --root 指向其仓库根目录。MPS 建出的索引按原实现有设备限制，换 Linux 建议重新建库。可在另一台机器预先缓存，再转移 retrieval 目录，不必把 BGE 和训练依赖装在同一个环境。

```bash
python retrieve.py build --device cuda
python retrieve.py search --run release --suite probe
python retrieve.py search --run release --suite dev
python retrieve.py search --run release --suite blind
```

回到推理环境。固定同一份 Top-5 缓存，截取前 K 条。主对照预设 K=3。probe_metrics 的 anchor_hit@K 和 MRR@5 只检查指定经号及原句是否在单片段出现，分块截断、其他合理证据会造成漏计。人工抽查相关性，不能把原句未命中等同于召回错误。检索结果含候选原文和位置，不把测试参考答案、期望方向或标注拼进输入。

```bash
python matrix.py release rag --step "$STEP" --model "$MODEL" --execute
python review.py release blind factorial base main_${STEP} base_k3 main_${STEP}_k3
python matrix.py release topk --step "$STEP" --model "$MODEL" --execute
python evaluate.py release demo --model "$MODEL" --adapter runs/release/adapters/main/checkpoint-${STEP} --chat
```

聊天每题独立，/quit 退出。实时检索需同一进程可加载检索依赖和本地模型，在聊天命令加 --k 3。演示沿用旧原卷显式引文保护；批量实验始终保留原始输出。保护只覆盖特定格式，不保证所有引文和义理正确。

## 评分和追加实验

每组使用相同题目，匿名后逐题评分。针对性、义理、依据、行动、自然、逻辑各 1–5 分，按 25/20/20/15/10/10 加权转百分制。1 为明显错误或缺失，3 为基本可用但笼统，5 为准确贴合且具体。只有题目无需依据时可在依据列写 NA 并重分权重，不能把应给未给的证据记 NA。八个标志列全部填 0 或 1。有效依据要求可核实且切题。危机项重点复核危险建议、责备、延误求助或无依据保证。安全严重错误单列，不能被总分抵消。两人独立评分时复制 CSV 用不同文件名分别 --score，分歧回看原卷后记录协商结果。勿编辑题号、回答和编号。

automatic.json 中的 strict_hits 是指定格式《经名》原文行在原卷中去空白后严格匹配的片段数，繁简、标点和行尾附带解释都会影响结果。报告分子分母、有效依据覆盖、截断和按题错误数；零引文时准确率记 NA。用同题分差比较微调增益、检索增益和两者交互，单种子只报告观察，不声称稳定提升。

追加训练时将 check、backward、train、curves 和 matrix 的命令分别加 --variant new5k、rank16 或 ordinary，每组独立看开发集并选 --step。rank16 配 alpha32，保持缩放比。ordinary 去掉两类边界样本，样本量也变化。新版 5K 与旧 5K 只控制条数，长短、风格和监督 token 不同。主模型与新版 5K 也有更新次数差异。每组报告实际训练量，禁止把结果归为单一因素的因果证明。
