# 7430 正式冻结包

在 /home/dongxuan/deepseek_buddha_qa/runs/20261228-v3-7430/ 下解压，保持 deepseek/ 和 v3/ 同级。已有 .venv/ 和 models/ 原样保留。以下命令均在实验根目录执行，不安装依赖、不下载、不启动训练。

```bash
cd /home/dongxuan/deepseek_buddha_qa/runs/20261228-v3-7430/
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -B v3/verify7430.py --server
.venv/bin/python -B v3/train_v3.py release7430 plan
```

可选的真实编码检查需仅暴露一张支持 BF16 的空闲 GPU。执行 .venv/bin/python v3/train_v3.py release7430 check 会读取本地 tokenizer 并校验 LLaMA-Factory 模板及标签，不进行模型优化。不要单独用 YAML 直接启动，四次同步验证与保存由 train_v3.py 传入的步数回调控制。

本包固定运行名 release7430，优先使用本说明。README 的 release 和示例步数为通用示例。正式冻结字段 frozen7430 为 true，reviewed 为 false 保留未逐条人工审阅事实。四组输出位于 v3/runs/release7430/adapters/ 各自子目录。模型路径从实验根目录读取 models/DeepSeek-V2-Lite-Chat。旧 5K 适配器仅用于回归。RAG 切片及代码随包提供，无 BGE 模型和索引，检索在独立环境处理，不修改训练环境。
