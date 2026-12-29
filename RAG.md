# V3 生活问答与原典检索

从仓库根目录运行下列命令。检索使用项目已有的 8 部经典、172 卷原文和 10,197 个片段。生成使用 [V3 冻结的 Rank16 适配器](experiments/2026-12/v3/FINAL.md)。已有模型和索引时，可以直接跳到预览或问答。

## 准备检索环境

仓库已含原卷、分块和覆盖报告。首次使用需要下载指定版本的 BGE-M3，并在本机建立 FAISS 索引。检索环境与生成环境分开，避免更改已有 CUDA 依赖。

```bash
python3.12 -m venv .venv-rag
.venv-rag/bin/python -m pip install -r requirements-rag.txt
.venv-rag/bin/hf download BAAI/bge-m3 \
  --revision 5617a9f61b028005a4858fdac845db406aefb181 \
  --local-dir models/bge-m3 \
  --include '*.json' pytorch_model.bin sentencepiece.bpe.model
.venv-rag/bin/python src/rag_store.py --device cpu build
```

索引和清单写入 `data/rag/index.faiss` 和 `data/rag/manifest.json`，均由本地生成。更新原典后先运行 `.venv-rag/bin/python src/prepare_rag.py` 重新分块，再执行上述建库命令。

## 预览与测试

预览只返回候选原文，无需 GPU 或 DeepSeek 基座。自动化测试还需 PyYAML，使用微型随机网络验证生成接口。

```bash
bash run-rag.sh --preview -q '我开会说错了一句话，事后反复想怎么办？'
.venv-rag/bin/python -m pip install PyYAML
.venv-rag/bin/python -m unittest discover -s tests -v
```

## 在已有 V3 GPU 环境启动问答

将 `V3_HOME` 设为已有 V3 实验根目录，其中应有 `.venv/bin/python` 和 `models/DeepSeek-V2-Lite-Chat/`。若仓库位于该目录下一级，脚本默认使用父目录。基座另存时可以添加 `--model /path/to/base`。选择一张可用且支持 BF16 的 GPU。

```bash
export V3_HOME=/path/to/v3
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
bash run-rag.sh --check
bash run-rag.sh -q '我开会时说错了一句话，晚上反复回想，怎么办？' --json
bash run-rag.sh
```

预检核对环境、基座配置、分词器、适配器以及一次实际检索。第二条问答命令加载模型并返回 JSON。交互模式下每题独立，输入 `/quit` 退出。添加 `--no-rag` 可关闭检索并切换到白话提示。

## 怎么看回答中的引文

1. CPU 上的 BGE-M3 从全库召回 3 个片段。生活问题默认采用语义检索，保留全库首选，最多补入一条同时匹配生活场景与适用问题的出处。项目的 75 条场景辅助定位。训练问答和人工评测答案不会进入提示。
2. 程序核对书名、文件摘要和字符位置，回读连续原句。模型可放弃选句。若有多条候选，正序和逆序选择不一致时回退到白话。检索故障和原卷校验失败会报错。
3. 选句后，模型生成开场，程序插入核实过的原句，模型续写解释和建议。推理使用 NF4 双重量化、BF16、贪心解码和 1.08 重复惩罚。开场和续写分别最多生成 96 和 512 个 token。

| JSON 中的 mode | 含义 |
| --- | --- |
| `rag` | 程序插入经文。`opening`、`continuation` 为生成内容，`inserted` 为程序插入内容 |
| `plain` | 白话回答。`reason` 标记关闭检索、安全分流、选择不稳定等原因 |
| `withheld` | 白话输出也未通过检查，只返回提示 |
| `preview` | 仅查看候选原句 |

`retrieved` 记录召回的片段，`citation` 记录最终使用的经名、卷号、行号、片段 ID、摘要及原句。字符位置按 UTF-8-SIG 解码，区间为左闭右开。逐字核验仅证明原句有出处。语境、释义和建议仍需人工复核，安全检查也可能漏判。

[查看两轮评测和 B 组复现方法](experiments/2026-12/v3/evaluation/rag/)。强制引用仅用于独立的 B 组实验。
