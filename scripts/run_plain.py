import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rtcore.engine.worker_rpc import ServeWorkerClient
from rtcore.engine.dyn_rpc import DynWorkerClient
from rtcore.gpu_info import gpu_status
from rtcore.seeds import sample_seed
from rtcore.dup_guard import REPETITION_DETECTION

SIZES = {'bbh':(1024,4,135), 'bbh270':(1024,4,270), 'math':(8192,1,500), 'dev':(2048,1,32)}
BLOCKS = {'long4': (16384, 4), 'long1': (16384, 1), 'code': (8192, 1)}


def block_shape(suite, inputs, expected, actual):
    if suite not in BLOCKS:
        return SIZES[suite]
    if not expected or actual != expected or not inputs:
        raise ValueError('Expected a nonempty, fingerprinted input block')
    if any(set(x) != {'id','prompt','prompt_sha256'} for x in inputs):
        raise ValueError('Only label-free prompts may be used in a benchmark block')
    return (*BLOCKS[suite], len(inputs))


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20), b''):
            value.update(block)
    return value.hexdigest()


def run(args):
    from transformers import AutoTokenizer
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    model=args.model.resolve()
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    inputs=list(map(json.loads,args.data.read_text().splitlines()))
    data_hash=digest(args.data)
    cap,samples,n=block_shape(args.suite,inputs,getattr(args,'sha256',None),data_hash)
    if args.suite=='bbh270':
        assert args.mode=='r20' and digest(args.data)=='b1b1c6a7327da8541c1abacea17985a6edc82211803bfba69844bce0e6ad19d4'
    assert len(inputs)==n and len(set(x['id'] for x in inputs))==n
    mode=args.mode
    fixed=mode in ('f2','f4')
    loops=int(mode[-1]) if fixed else 4
    tau=1. if fixed else int(mode[1:])/100
    files=['config.json','tokenizer_config.json','tokenizer.json',*sorted(p.name for p in model.glob('*.safetensors'))]
    assert len(files)>3
    settings=dict(model_hashes={f:digest(model/f) for f in files},mode=mode,loops=loops,threshold=tau,
                  data_sha256=data_hash,suite=args.suite,samples=samples,cap=cap,seed=42,
                  temperature=1.,top_p=.7,stop=['\nQ:'],repetition=REPETITION_DETECTION,dtype='bfloat16')
    manifest=dest/'eval_cfg.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=settings:
            raise ValueError('Refusing to mix two configurations')
    else:
        manifest.write_text(json.dumps(settings,indent=2)+'\n')
    output=dest/'answers.jsonl'
    done={}
    if output.exists():
        with output.open('rb+') as stream:
            offset=0
            for line in stream:
                if not line.endswith(b'\n'):
                    (dest/f'partial_{time.time_ns()}').write_bytes(line)
                    stream.truncate(offset)
                    break
                row=json.loads(line)
                key=row['id'],row['sample']
                assert key not in done
                done[key]=row
                offset+=len(line)
    jobs=[]
    for x in inputs:
        ids=tok.encode(x['prompt'],add_special_tokens=False)
        assert hashlib.sha256(x['prompt'].encode()).hexdigest()==x['prompt_sha256']
        for i in range(samples):
            seed=sample_seed(42,x['prompt_sha256'],i)
            if (x['id'],i) in done:
                assert done[x['id'],i]['seed']==seed
                continue
            req=dict(input_ids=ids,temperature=1.,top_p=.7,max_new_tokens=cap,seed=seed,
                     min_loops=1,exit_threshold=tau,stop=settings['stop'])
            jobs.append((x,i,req))
    assert len(jobs)+len(done)==n*samples
    if not jobs:
        return
    limit=max(4096,cap+max(len(j[2]['input_ids']) for j in jobs))
    gpu_index=args.gpu
    if os.environ.get('SLURM_JOB_ID'):
        from scripts.run_bench import select_gpus
        gpu_index,=select_gpus(None)
    gpu=next(g for g in gpu_status(timeout=15) if g['index']==gpu_index)
    if gpu['processes'] or gpu['memory_used_MiB']>64:
        raise RuntimeError('GPU in use')
    if not os.environ.get('SLURM_JOB_ID'):
        util=subprocess.check_output(['nvidia-smi','-i',gpu['uuid'],'--query-gpu=utilization.gpu',
                                     '--format=csv,noheader,nounits'],text=True,timeout=15).strip()
        if util!='0':
            raise RuntimeError('GPU in use')
    print(time.strftime('%FT%T'),mode,gpu['index'],len(jobs),'pending',flush=True)
    base=dict(model=model,gpu=gpu['uuid'],log_path=dest/'actor.log',loops=loops,
              max_model_len=limit,dtype='bfloat16')
    if fixed:
        actor=ServeWorkerClient(**base,policy='fixed',python_bin=ROOT/'runtime_envs/vllm026/bin/python',
                        memory_fraction=.9,attention_backend='FLASHINFER')
    else:
        actor=DynWorkerClient.from_release(**base,max_num_batched_tokens=4096,prefill_chunk_size=128,kv_block_size=64)
    with actor,output.open('a',buffering=1) as out:
        with (dest/'runtime.jsonl').open('a') as log:
            print(json.dumps(dict(runtime=actor.runtime,gpu=gpu,started=time.time(),pending=len(jobs))),file=log)
        assert actor.runtime['weight_dtype']=='bfloat16'
        if not fixed:
            assert actor.runtime['kv_layout']=='last_exited'
            if args.suite in BLOCKS:
                assert actor.runtime['kv_tokens']>=4*((limit+63)//64)*64
        start=time.monotonic()
        reqs=[j[2] for j in jobs]
        if fixed:
            stream=actor.iter_fixed_responses(reqs)
        else:
            stream=((start_idx+idx,r) for start_idx in range(0,len(reqs),540)
                    for idx,r,_ in actor.iter_responses(reqs[start_idx:start_idx+540]))
        for idx,r in stream:
            x,i,req=jobs[idx]
            tokens=r['token_ids']
            depths=[loops]*len(tokens) if fixed else r['exit_depths']
            cost=loops*len(req['input_ids'])+sum(depths[1:])
            assert 0<len(tokens)==len(depths)<=cap and depths[0]==loops and all(1<=d<=loops for d in depths)
            assert r.get('executed_token_loops',cost)==cost
            text=tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            finish=r['finish_reason']
            if '\nQ:' in text:
                assert '\nQ:' not in tok.decode(tokens[:-1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                finish='boundary'
            assert finish in ('boundary','stop','length','repetition')
            assert finish!='length' or len(tokens)==cap
            assert finish!='stop' or tokens[-1]==tok.eos_token_id
            row=dict(id=x['id'],sample=i,seed=req['seed'],prompt_sha256=x['prompt_sha256'],
                     prompt_tokens=len(req['input_ids']),token_ids=tokens,text=text,exit_depths=depths,
                     finish_reason=finish,executed_token_loops=cost)
            print(json.dumps(row,ensure_ascii=False),file=out)
            done[x['id'],i]=row
            if len(done)%25==0 or len(done)==n*samples:
                print(mode,len(done),'of',n*samples,round(time.monotonic()-start,1),'s',flush=True)
    assert len(done)==n*samples


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--gpu',default='0')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=[*SIZES,*BLOCKS],required=True)
    p.add_argument('--sha256',help='Required digest for a label-free benchmark block')
    p.add_argument('--mode',choices=['f2','f4','r10','r20','r30','r40'],required=True)
    run(p.parse_args())
