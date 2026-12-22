"""Integration check only. Use disposable reduced-width random MoE models, never included in evaluation."""
from pathlib import Path
import tempfile,sys,subprocess,os,json,yaml
import torch
from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM

root=Path.cwd()
os.environ.update(OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
torch.manual_seed(42)
for key in (sys.argv[1:] or ['deepseek_bf16','qwen_bf16','qwen_nf4']):
    print('BEGIN INTEGRATION ONLY',key,flush=True)
    with tempfile.TemporaryDirectory(prefix='moe_smoke_') as work:
        work=Path(work)
        cfg=yaml.safe_load((root/f'configs/{key}.yaml').read_text())
        model=root/cfg['model_name_or_path']
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
        config=AutoConfig.from_pretrained(model,local_files_only=True)
        config.update(dict(hidden_size=128,intermediate_size=256,moe_intermediate_size=128,
                           num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,
                           num_experts_per_tok=2,max_position_embeddings=1024))
        if key.startswith('qwen'):
            config.update(dict(shared_expert_intermediate_size=128,num_experts=4))
        else:
            config.update(dict(n_routed_experts=4,n_shared_experts=1,kv_lora_rank=32,
                               qk_nope_head_dim=16,qk_rope_head_dim=16,v_head_dim=32,rope_scaling=None))
        tiny=AutoModelForCausalLM.from_config(config,trust_remote_code=False,dtype=torch.bfloat16)
        tiny.save_pretrained(work/'toy')
        tok.save_pretrained(work/'toy')
        del tiny
        sft=work/'data/sft'
        sft.mkdir(parents=True)
        reg=json.loads((root/'data/sft/dataset_info.json').read_text())
        (sft/'dataset_info.json').write_text(json.dumps(reg))
        for key2,n in [(cfg['dataset'],40),(cfg['eval_dataset'],4)]:
            file=reg[key2]['file_name']
            data=json.loads((root/'data/sft'/file).read_text())
            (sft/file).write_text(json.dumps(data[:n],ensure_ascii=False))
        cfg.update(model_name_or_path='toy',output_dir='temp_adapter',per_device_train_batch_size=2,
                   gradient_accumulation_steps=2,num_train_epochs=1.0,per_device_eval_batch_size=2)
        (work/'toy.yaml').write_text(yaml.safe_dump(cfg))
        p=subprocess.run([sys.executable,'-u',str(root/'src/train.py'),'--config','toy.yaml'],
                         cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(p.stdout[-2000:],flush=True)
        if p.returncode:
            print('CHECK FAILED',key,flush=True)
            continue
        sys.path.insert(0,str(root/'src'))
        from pair_eval import load
        (work/'outputs/metrics').mkdir(parents=True,exist_ok=True)
        (work/'configs').mkdir()
        (work/'configs'/f'{key}.yaml').write_text(yaml.safe_dump(cfg))
        os.chdir(work)
        try:
            tok,check,info=load(key)
            del check
            torch.cuda.empty_cache()
            print('PASS INTEGRATION ONLY',key,flush=True)
        finally:os.chdir(root)

