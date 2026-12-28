# V3 最终交接 · DeepSeek 佛经生活问答

**推理用 Rank16 第 1710 步，已冻结。** 保留队友的 RAG 分支单独开发。以下路径都以仓库的 experiments/2026-12 为当前目录。

- 基座使用已有 models/DeepSeek-V2-Lite-Chat。基座不在此提交中，Linux 上可把这个路径软链接到现有模型目录。显式加载基座后再加载 PEFT 适配器，不依赖 adapter_config.json 记录的训练机绝对路径。
- **推理适配器** 位于 [rank16/checkpoint-1710](runs/release7430/adapters/rank16/checkpoint-1710/)。目录内两个文件必须一起保存。[校验清单](evaluation/rank16_final.json) 记录权重 SHA256、配置和生成参数。推理使用 NF4、BF16、贪心、重复惩罚 1.08。不要用旧版 deepseek/checkpoints/adapter_final 或续训 P4 代替此版本。
- [冻结数据](runs/release7430/data/) 中 train、val、test 分别有 6836、297、297 条。new5k 和 ordinary 是训练子集，不要重复合并。划分、哈希见 [manifest](runs/release7430/manifest.json)。冻结不代表已完成逐条人工审核。不要把问答数据或评测集作为原典索引。
- [训练指标](runs/release7430/outputs/metrics/) 与 [曲线](evaluation/V3训练曲线.png) 包含四组训练记录。adapters 下保留 main、new5k、ordinary、rank16 的末轮和 P4 续训末步。没有优化器状态、重复中间保存或训练机虚拟环境。
- [终评报告](../comparison/生活问答终评报告.md) · [离线配对页](../comparison/配对评测_生活问答终评.html) · [原始配对页](../comparison/配对评测.html)。下载网页后在浏览器打开。其余历史报告与结果包见 evaluation。

## 先验证

使用服务器已有 Python 环境。冻结数据核对不加载模型。第二条检查本地基座配置、分词器与适配器摘要，不启动训练。

    .venv/bin/python v3/verify7430.py
    .venv/bin/python v3/evaluation/final.py plan

基座与适配器在 Python 中的加载方式如下，从 experiments/2026-12 运行。使用已有环境配置，单张支持 BF16 的 GPU。

    import sys
    from pathlib import Path
    sys.path.insert(0, "v3")
    from evaluate import load_model
    tokenizer, model = load_model(Path("models/DeepSeek-V2-Lite-Chat"),
                                  Path("v3/runs/release7430/adapters/rank16/checkpoint-1710"))
    model.requires_grad_(False)

## 生成与评测边界

最终选用 [B 组流程](evaluation/final.py)，入口为 prompts 和 infer。先让首句看见原句，再将过渡语和原句作为回答前缀，续写白话解释与生活建议。当前程序只在 17 道开发题上使用人工选择的固定节选，不含新问题的自动选经或 RAG。例题输入见 [life_refs.json](evaluation/life_refs.json)，其中 prefix 已含经句，不能再次拼入同一句。它是给定原句时的实验，不是面向新问题的完整服务。无可靠原文时不要将自由生成文字当作经典原句。

完整运行说明见 [终评说明](evaluation/说明.md)。历史提示实验的执行目录也为 experiments/2026-12，脚本在 v3/evaluation。p4_fixed.py 为历史续训脚本，不作为推理入口。重新生成终评报告时，从 v3/evaluation 运行 python final_review.py，无需加载 GPU。附带的 life_final_run.log 和 q6_run.log 为无凭证的推理结果校验记录。历史文档内的原始机器路径仅作实验记录。

RAG 对接时请保留原典出处与卷号并区分模型生成和程序插入文本。当前报告涉及的 17 道题和旧抽样结果已参与选型，不能作为独立盲测。项目不再重新训练。
