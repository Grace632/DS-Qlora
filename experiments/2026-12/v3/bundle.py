"""Create a local Linux transfer archive from an allowlist. No network or weights download."""
import argparse
import zipfile

from common import DS, HERE, RUNS, check_name
from train_v3 import verify


def pack(run, out, rag=False):
    m = verify(run)
    files = list(HERE.glob("*.py")) + [HERE/"README.md", HERE/"blind.txt", HERE/"dev.txt"]
    files += [run/"manifest.json", *(run/p for p in m["files"])]
    files += list((run/"retrieval").glob("*.json"))
    files += [DS / f"src/{s}.py" for s in ("train","checkpoint_steps","test_model","heldout_loss",
                                          "citation_guard","summarize_final")]
    files += [DS/"configs/system_prompt_final.txt",DS/"data/sft/sft_v2_test.json",
              DS/"checkpoints/adapter_final/adapter_config.json",
              DS/"checkpoints/adapter_final/adapter_model.safetensors"]
    volumes = sorted((DS/"data/raw/cbeta").glob("T*.txt"))
    if len(volumes) != 172:
        raise ValueError("原卷不完整")
    files.extend(volumes)
    if rag:
        files += [HERE/".rag"/p for p in ("requirements-rag.txt","src/rag_store.py",
                  "src/rag_faiss.py","data/rag/chunks.jsonl","data/rag/coverage.json")]
    release = m.get("frozen7430")
    if release:
        files.extend([run/"lengths.json", HERE/"DEPLOY7430.md"])
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(HERE.parent))
        if not release:
            z.write(HERE.parents[2]/"requirements.txt","requirements.txt")
    with zipfile.ZipFile(out) as z:
        if z.testzip():
            raise ValueError("archive CRC")
        print("verified",out,len(z.namelist()),"files; reviewed =",m["reviewed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=check_name)
    p.add_argument("--rag",action="store_true")
    a = p.parse_args()
    pack(RUNS/a.run, RUNS/f"{a.run}.zip", a.rag)
