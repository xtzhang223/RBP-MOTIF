"""HERODesign candidate UTRs -> fitted M1/M2/native-Transformer functional scores.

HERODesign is not imported: this module consumes its exported UTR CSV.
Prediction requires a complete, fitted task checkpoint. PyTorch and the local
rbp_fusion.py are the only model-code dependencies; no UTR-LM/HF downloads.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from rbp_fusion import FORMAT as UPSTREAM_FORMAT, RBPFeatures, clean, kmer_ids, window_starts
from utr_input import add_input_arguments, prepare_inputs

TASK_FORMAT='rbp-native-transformer-complete-task-v1'
ARCHITECTURE='native64x2_m1m2_bidirectional24_v2_valid_length_pool'
TASKS={
 'k562_3utr_half_life':{'cell':'K562','region':'3UTR','targets':['half_life'],'log_target':True},
 'hek293t_3utr_protein':{'cell':'HEK293T','region':'3UTR','targets':['PGK','CAG'],'log_target':False},
 'hek293t_5utr_variable_mrl':{'cell':'HEK293T','region':'5UTR','targets':['MRL'],'log_target':False},
 'hepg2_5utr_mrl':{'cell':'HepG2','region':'5UTR','targets':['MRL'],'log_target':False}}


class SequenceEncoder(nn.Module):
    """Original 64-wide CNN + two Transformer layers; pool valid length only."""
    def __init__(self,width=64,positions=128):
        super().__init__()
        self.positions=positions
        self.embedding=nn.Embedding(6,width,padding_idx=0)
        self.local=nn.Conv1d(width,width,7,padding=3)
        self.compress=nn.Linear(width*2,width)
        self.position=nn.Embedding(positions,width)
        layer=nn.TransformerEncoderLayer(width,4,128,.1,'gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)

    def forward(self,tokens):
        mask=tokens.ne(0)
        lengths=mask.sum(1)
        if not (lengths>0).all(): raise ValueError('Empty UTR')
        local=F.gelu(self.local(self.embedding(tokens).transpose(1,2)))
        local=local.masked_fill(~mask[:,None],0)
        maximum_positions=min(tokens.shape[1],self.positions)
        if tokens.shape[1]<=self.positions:
            # At p=L, both adaptive avg/max are the uncompressed residue.
            mean=peak=local
            valid=mask
        elif bool((lengths==lengths[0]).all()):
            cropped=local[:,:,:int(lengths[0])]
            mean=F.adaptive_avg_pool1d(cropped,maximum_positions)
            peak=F.adaptive_max_pool1d(cropped,maximum_positions)
            valid=torch.ones((len(tokens),maximum_positions),dtype=torch.bool,device=tokens.device)
        else:
            # Long mixed-length UTRs: each sequence has its own pooling grid.
            means=[]; peaks=[]; masks=[]
            for row,length in enumerate(lengths.tolist()):
                p=min(length,self.positions)
                values=local[row:row+1,:,:length]
                means.append(F.pad(F.adaptive_avg_pool1d(values,p),(0,maximum_positions-p)))
                peaks.append(F.pad(F.adaptive_max_pool1d(values,p),(0,maximum_positions-p)))
                masks.append(torch.arange(maximum_positions,device=tokens.device)<p)
            mean,peak=torch.cat(means),torch.cat(peaks)
            valid=torch.stack(masks)
        z=self.compress(torch.cat([mean,peak],1).transpose(1,2))
        z=z+self.position(torch.arange(maximum_positions,device=tokens.device))[None]
        z=self.encoder(z,src_key_padding_mask=~valid).masked_fill(~valid[:,:,None],0)
        return torch.cat([z.sum(1)/valid.sum(1,keepdim=True),
                          z.masked_fill(~valid[:,:,None],-1e4).amax(1),
                          torch.log1p(lengths.float())[:,None]],1)


class FusionModel(nn.Module):
    def __init__(self,outputs):
        super().__init__()
        self.seq=SequenceEncoder()
        self.identity=nn.Embedding(163,6)
        self.m1=nn.Sequential(nn.Linear(9,24),nn.GELU(),nn.LayerNorm(24))
        self.m2=nn.Sequential(nn.Linear(9,24),nn.GELU(),nn.LayerNorm(24))
        self.a12=nn.MultiheadAttention(24,4,.1,batch_first=True)
        self.a21=nn.MultiheadAttention(24,4,.1,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(225),nn.Linear(225,96),nn.GELU(),
                                nn.Dropout(.15),nn.Linear(96,outputs))

    def forward(self,tokens,m1,m2):
        identity=self.identity.weight[None].expand(len(tokens),-1,-1)
        x1=self.m1(torch.cat([m1,identity],2)); x2=self.m2(torch.cat([m2,identity],2))
        valid1,valid2=m1[:,:,2]>0,m2[:,:,2]>0
        if not valid1.any(1).all() or not valid2.any(1).all(): raise ValueError('No valid RBP features')
        c1,_=self.a12(x1,x2,x2,key_padding_mask=~valid2,need_weights=False)
        c2,_=self.a21(x2,x1,x1,key_padding_mask=~valid1,need_weights=False)
        def pool(c,valid):
            mean=c.masked_fill(~valid[:,:,None],0).sum(1)/valid.sum(1,keepdim=True)
            peak=c.masked_fill(~valid[:,:,None],-1e4).amax(1)
            return torch.cat([mean,peak],1)
        value=self.head(torch.cat([pool(c1,valid1),pool(c2,valid2),self.seq(tokens)],1))
        return value


def encode_inputs(sequences,device):
    sequences=[clean(s) for s in sequences]
    tokens=torch.zeros((len(sequences),max(map(len,sequences))),dtype=torch.long,device=device)
    windows=[]; owners=[]
    for row,s in enumerate(sequences):
        encoded=[{'A':1,'C':2,'G':3,'T':4}.get(c,5) for c in s]
        tokens[row,:len(s)]=torch.tensor(encoded,device=device)
        for start in window_starts(len(s),150,25):
            values=encoded[start:start+150]
            windows.append(values+[0]*(150-len(values))); owners.append(row)
    return tokens,kmer_ids(sequences,device),torch.tensor(windows,device=device),torch.tensor(owners,device=device)


class NativePredictor(nn.Module):
    def __init__(self,upstream,outputs):
        super().__init__()
        self.upstream=upstream
        self.fusion=FusionModel(outputs)

    def raw_encoded(self,ids,windows,owners,count,cell):
        m1=self.upstream.module1(ids)
        scores=self.upstream.module2(windows,self.upstream.cell_to_id[cell])
        if len(scores)==count:
            m2=torch.stack([scores,scores],2)
        else:
            # Differentiable window aggregation; no detached feature caches.
            sums=scores.new_zeros((count,163)).index_add(0,owners,scores)
            counts=torch.bincount(owners,minlength=count).clamp_min(1)[:,None]
            peaks=scores.new_full((count,163),-torch.inf).scatter_reduce(
                0,owners[:,None].expand_as(scores),scores,reduce='amax',include_self=True)
            m2=torch.stack([sums/counts,peaks],2)
        return m1,m2

    def forward_encoded(self,tokens,ids,windows,owners,cell):
        m1,m2=self.raw_encoded(ids,windows,owners,len(tokens),cell)
        up=self.upstream
        m1=(m1-up.m1_mean)/up.m1_std
        m2=(m2-up.m2_mean)/up.m2_std
        m1=torch.cat([m1,up.module1.coverage[None,:,None].expand(len(tokens),-1,-1)],2)
        m2=torch.cat([m2,up.m2_valid[None,:,None].expand(len(tokens),-1,-1)],2)
        return self.fusion(tokens,m1,m2)

    def forward(self,sequences,cell):
        return self.forward_encoded(*encode_inputs(sequences,next(self.parameters()).device),cell)

    def groups(self):
        final=[]; backbone=[]
        for name,p in self.upstream.module2.named_parameters():
            (final if name.startswith(('rbp_attention.','guided_norm.','classifier.')) else backbone).append(p)
        return [{'name':'fusion_and_M3','params':list(self.fusion.parameters()),'lr':3e-4,'clip':1.},
                {'name':'M1','params':list(self.upstream.module1.parameters()),'lr':1e-6,'clip':.1},
                {'name':'M2_final','params':final,'lr':1e-5,'clip':.25},
                {'name':'M2_backbone','params':backbone,'lr':1e-6,'clip':.1}]


def validate_task(saved):
    if not isinstance(saved,dict) or saved.get('format')!=TASK_FORMAT:
        raise ValueError('A fitted native-Transformer task checkpoint is required, not pretrained_rbp.pt')
    for field in ('architecture','model_state','upstream_spec','task','cell','target_columns',
                  'center','scale','log_target','training','length_range'):
        if field not in saved: raise ValueError(f'Incomplete task checkpoint: {field}')
    if saved['architecture']!=ARCHITECTURE: raise ValueError('Unsupported architecture version')
    if saved['training'].get('best_epoch',0)<1 or saved['training'].get('fit_records',0)<1:
        raise ValueError('No completed labeled training')
    state=saved['model_state']
    for prefix in ('upstream.module1.','upstream.module2.','fusion.seq.','fusion.a12.','fusion.a21.','fusion.head.'):
        if not any(k.startswith(prefix) for k in state): raise ValueError(f'Missing fitted weights: {prefix}')
    if not bool(state.get('upstream.normalization_fitted',False)): raise ValueError('Unfitted feature normalization')
    count=len(saved['target_columns'])
    if saved['center'].numel()!=count or saved['scale'].numel()!=count: raise ValueError('Output/scale mismatch')
    if not torch.isfinite(saved['center']).all() or not torch.isfinite(saved['scale']).all() or not (saved['scale']>0).all():
        raise ValueError('Invalid target scaling')


def load_task(path,device='cpu'):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f'No trained task weights: {path}; random prediction is disabled')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    validate_task(saved)
    state=saved['model_state']
    spec=saved['upstream_spec']
    bundle={'format':UPSTREAM_FORMAT,**spec,
            'm1_profiles':state['upstream.module1.profile'],
            'm1_coverage':state['upstream.module1.coverage'],
            'm2_valid':state['upstream.m2_valid'],
            'm2_state':{k.removeprefix('upstream.module2.'):v for k,v in state.items() if k.startswith('upstream.module2.')}}
    model=NativePredictor(RBPFeatures(bundle,25),len(saved['target_columns']))
    model.load_state_dict(state,strict=True)
    return model.to(device).eval(),saved


@torch.inference_mode()
def predict_sequences(model,saved,sequences,batch_size=32):
    model.eval(); output=[]
    for start in range(0,len(sequences),batch_size):
        scaled=model(sequences[start:start+batch_size],saved['cell']).float().cpu()
        value=saved['center']+saved['scale']*scaled
        output.append(value.exp() if saved['log_target'] else value)
    if not output: raise ValueError('Empty sequence list')
    result=torch.cat(output)
    if not torch.isfinite(result).all(): raise FloatingPointError('Nonfinite predictions')
    return result


def score_csv(args):
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device
    model,saved=load_task(args.task_checkpoint,device)
    with Path(args.data).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); header=list(reader.fieldnames or []); rows=list(reader)
    if len(header)!=len(set(header)): raise ValueError('Duplicate CSV column names')
    sequences,extraction=prepare_inputs(rows,header,args,TASKS[saved['task']]['region'])
    targets=saved['target_columns']
    columns=list(extraction[0])+['predicted_'+c for c in targets]+['predicted_consensus','score_rank','within_training_length_range']
    if any(c in header for c in columns): raise ValueError('Prediction columns already exist in input')
    if args.rank_by!='consensus' and args.rank_by not in targets: raise ValueError(f'Unknown rank target: {args.rank_by}; choose consensus or {targets}')
    predictions=predict_sequences(model,saved,sequences,args.batch_size)
    score=predictions.mean(1) if args.rank_by=='consensus' else predictions[:,targets.index(args.rank_by)]
    order=torch.argsort(score,descending=True,stable=True).tolist()
    ranks={row:rank+1 for rank,row in enumerate(order)}
    lo,hi=saved['length_range']
    for i,row in enumerate(rows):
        row.update(extraction[i])
        row.update({'predicted_'+c:float(predictions[i,j]) for j,c in enumerate(targets)})
        row.update(predicted_consensus=float(predictions[i].mean()),score_rank=ranks[i],
                   within_training_length_range=lo<=len(sequences[i])<=hi)
    if args.top_k: order=order[:args.top_k]
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with Path(args.output).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=header+columns); writer.writeheader()
        writer.writerows(rows[i] for i in order)
    print(json.dumps({'task':saved['task'],'cell':saved['cell'],'region':TASKS[saved['task']]['region'],
                      'input_records':len(rows),'output_records':len(order),'rank_by':args.rank_by,
                      'input_kind':getattr(args,'input_kind','utr'),
                      'output':str(args.output),'task_weights_sha256':hashlib.sha256(Path(args.task_checkpoint).read_bytes()).hexdigest()},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    predict=sub.add_parser('predict')
    predict.add_argument('--task-checkpoint',type=Path,required=True)
    predict.add_argument('--data',type=Path,required=True)
    add_input_arguments(predict)
    predict.add_argument('--output',type=Path,required=True)
    predict.add_argument('--rank-by',default='consensus',help='consensus or an exact target column name')
    predict.add_argument('--top-k',type=int)
    predict.add_argument('--batch-size',type=int,default=32)
    predict.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    inspect=sub.add_parser('inspect')
    inspect.add_argument('--task-checkpoint',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.command=='predict':
        if args.batch_size<1 or (args.top_k is not None and args.top_k<1): p.error('Sizes must be positive')
        score_csv(args)
    else:
        _,saved=load_task(args.task_checkpoint)
        print(json.dumps({k:saved[k] for k in ('format','architecture','task','cell','target_columns','log_target','training','length_range')},indent=2))


if __name__=='__main__': main()
