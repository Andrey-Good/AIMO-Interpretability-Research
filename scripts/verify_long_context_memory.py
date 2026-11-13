"""Bounded DynamicCache memory proof for the pinned T4x2 collector runtime."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
import torch

MODEL='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
REVISION='6e8885a6ff5c1dc5201574c8fd700323f23c25fa'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

def grow_cache(cache, target: int) -> None:
    """Grow actual DynamicCache KV tensors through cat; never fabricate a cache class."""
    for layer in cache.layers:
        old=layer.keys
        if old.shape[-2] >= target: continue
        n=target-old.shape[-2]
        zeros=torch.zeros((*old.shape[:-2],n,old.shape[-1]),device=old.device,dtype=old.dtype)
        layer.keys=torch.cat((old,zeros),dim=-2)
        oldv=layer.values
        layer.values=torch.cat((oldv,torch.zeros((*oldv.shape[:-2],n,oldv.shape[-1]),device=oldv.device,dtype=oldv.dtype)),dim=-2)
        assert layer.keys.shape[-2]==target and layer.values.shape[-2]==target

def cache_lengths(cache): return [int(x.keys.shape[-2]) for x in cache.layers]

def self_test() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from research._collector import HookCapture, _generated_rows, _output_row
    cfg=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=36,num_attention_heads=4,num_key_value_heads=2)
    model=Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    with torch.inference_mode(), HookCapture(model) as hooks:
        first=model(input_ids=torch.tensor([[1,2,3]]),use_cache=True,return_dict=True); hooks.take()
        cache=first.past_key_values; grow_cache(cache,35)
        token=torch.tensor([[4]])
        for _ in range(32):
            out=model(input_ids=token,past_key_values=cache,use_cache=True,return_dict=True)
            capture=hooks.take(); _generated_rows(capture,0); _output_row(out.logits[0,-1],int(out.logits[0,-1].argmax()),True,1.0)
            token=out.logits[:,-1].argmax(-1,keepdim=True)
    assert cache_lengths(cache)==[67]*36 and torch.isfinite(out.logits).all()

def run(args) -> dict:
    from transformers import __version__ as transformers_version
    from research import _support as io
    from research._collector import HookCapture, _generated_rows, _output_row, render_prompt
    from research._activation_store import plan_cases, select_cases
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2: raise RuntimeError('requires exactly two CUDA devices')
    original=json.loads(args.originals.read_text()); variations=json.loads(args.variations.read_text()); cases=select_cases(plan_cases(original,variations),json.loads(args.selection.read_text()))
    model_args=argparse.Namespace(model=MODEL,revision=REVISION,dtype='float16',device='cuda',template='chat',layers=None,max_length=None,placement='balanced_two_gpu',two_gpu_shard=True,allow_download=args.allow_download,cpu_offload=False,gpu_memory_gib=None,offload_folder=None)
    tokenizer,spec=io.model_context(model_args); rendered=[render_prompt(tokenizer,c['text']) for c in cases]; pmax=max(len(x[0]) for x in rendered); pilot=max(rendered,key=lambda x:len(x[0]))[0].unsqueeze(0).to('cuda:0')
    model=io.load_backbone(spec,'cuda',causal=True,allow_download=args.allow_download,cpu_offload=False,gpu_memory_gib=None,offload_folder=None,two_gpu_shard=True); io.verify_two_gpu_collection_model(model)
    deadline=time.monotonic()+args.seconds
    try:
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        with torch.inference_mode(), HookCapture(model) as hooks:
            prefill=model(input_ids=pilot,use_cache=True,return_dict=True); hooks.take()
            # The Pmax prefill proves the real prompt route, but its logits/KV must
            # not inflate the following cache-pressure measurement.
            del prefill
            torch.cuda.empty_cache()
            short=model(input_ids=pilot[:,:1],use_cache=True,return_dict=True); hooks.take(); cache=short.past_key_values
            target=pmax+12288-32; grow_cache(cache,target)
            assert len(cache.layers)==36
            cache_dtypes=sorted({str(layer.keys.dtype) for layer in cache.layers})
            cache_devices=sorted({str(layer.keys.device) for layer in cache.layers})
            assert cache_dtypes==['torch.float16'] and all(device.startswith('cuda:') for device in cache_devices)
            token=short.logits[:,-1].argmax(-1,keepdim=True).to('cuda:0')
            for _ in range(32):
                assert time.monotonic()<deadline, 'synthetic cache proof exceeded deadline'
                out=model(input_ids=token,past_key_values=cache,use_cache=True,return_dict=True); cap=hooks.take(); _generated_rows(cap,0); _output_row(out.logits[0,-1],int(out.logits[0,-1].argmax()),True,1.0); token=out.logits[:,-1].argmax(-1,keepdim=True).to('cuda:0')
            lengths=cache_lengths(cache); final_expected=target+32; assert len(lengths)==36 and lengths==[final_expected]*36 and torch.isfinite(out.logits).all()
        memory=[]
        for i in range(2):
            torch.cuda.synchronize(i); torch.cuda.empty_cache(); torch.cuda.synchronize(i)
            total=torch.cuda.get_device_properties(i).total_memory; reserved=torch.cuda.memory_reserved(i); allocated=torch.cuda.memory_allocated(i); peak=torch.cuda.max_memory_allocated(i); free,total_reported=torch.cuda.mem_get_info(i); usable=min(free,total-allocated)
            assert usable>=1024**3,{'gpu':i,'free':free,'allocated':allocated,'reserved_after_empty_cache':reserved,'usable':usable}
            memory.append({'index':i,'total_bytes':total,'mem_get_info_free_bytes':free,'allocated_after_empty_cache_bytes':allocated,'reserved_after_empty_cache_bytes':reserved,'peak_allocated_bytes':peak,'peak_reserved_bytes':torch.cuda.max_memory_reserved(i),'usable_headroom_bytes':usable,'reclaimable_reserved_before_empty_cache_bytes':max(torch.cuda.max_memory_reserved(i)-peak,0),'reported_total_bytes':total_reported})
        return {'schema':1,'status':'passed','kind':'synthetic_memory_only_not_research_archive','model':spec,'transformers':transformers_version,'Pmax':pmax,'Ppilot':int(pilot.shape[1]),'target_cache_length':target,'final_cache_expected':final_expected,'final_cache_lengths':lengths,'cache_dtypes':cache_dtypes,'cache_devices':cache_devices,'memory':memory,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    finally:
        del model; torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--out',type=Path); p.add_argument('--originals',type=Path); p.add_argument('--variations',type=Path); p.add_argument('--selection',type=Path); p.add_argument('--seconds',type=int,default=180); p.add_argument('--allow-download',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); print('self-test: passed'); return
    if not all((a.out,a.originals,a.variations,a.selection)) or a.seconds<=0: p.error('out, inputs, and positive seconds required')
    report=run(a); a.out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
if __name__=='__main__': main()
