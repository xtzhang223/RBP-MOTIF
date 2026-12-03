"""Score HERODesign UTRs or annotated full mRNAs using four fitted tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import rbp_predictor as p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=list(p.TASKS),required=True)
    parser.add_argument('--weights',type=Path,default=Path(__file__).resolve().parent/'weights')
    parser.add_argument('--data',type=Path,required=True)
    p.add_input_arguments(parser)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank-by',default='consensus')
    parser.add_argument('--top-k',type=int)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args()
    manifest_path=args.weights/'manifest.json'
    if not manifest_path.is_file(): raise FileNotFoundError('No fitted-task release manifest; real supervised training must complete first')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format')!='rbp-native-transformer-release-v1': raise ValueError('Unsupported weight release')
    if args.task not in manifest['tasks']: raise FileNotFoundError(f'Trained task not available: {args.task}')
    task=manifest['tasks'][args.task]
    if not task.get('fitted'): raise ValueError('Task is not marked fitted')
    checkpoint=args.weights/task['file']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=task['sha256']: raise ValueError('Task checkpoint SHA256 mismatch')
    if args.batch_size<1 or (args.top_k is not None and args.top_k<1): parser.error('Sizes must be positive')
    args.task_checkpoint=checkpoint
    torch.set_num_threads(4)
    p.score_csv(args)


if __name__=='__main__': main()
