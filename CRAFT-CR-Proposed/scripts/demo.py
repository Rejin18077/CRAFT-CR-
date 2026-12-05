"""Run the proposed architecture on synthetic tensors; no training occurs."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from craft_cr import CraftCR

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',help='Optional path to the pilot model weights')
    parser.add_argument('--size',type=int,default=16)
    args=parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(42)
    policy='none'
    if args.checkpoint:
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        policy=checkpoint.get('input_mask_policy','none')
        if policy not in ('none','attention_v1'):raise ValueError(f'Unknown checkpoint input mask policy: {policy}')
        model=CraftCR(**checkpoint.get('model_config',{}))
        model.load_state_dict(checkpoint['model'],strict=True)
    else:
        model=CraftCR(channels=8,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,))
    model.eval()
    optical=torch.rand(1,13,args.size,args.size); sar=torch.rand(1,2,args.size,args.size)
    mask=torch.ones(1,1,args.size,args.size,dtype=torch.bool) if policy=='attention_v1' else None
    with torch.no_grad(): prediction,diagnostics=model(optical,sar,input_valid_mask=mask)
    print('Optical:',tuple(optical.shape),'SAR:',tuple(sar.shape),'prediction:',tuple(prediction.shape))
    print('Visibility:',tuple(diagnostics['M'].shape),'fusion shapes:',[tuple(x.shape) for x in diagnostics['fused']])
    print('Synthetic inputs; this is not a performance evaluation.')
if __name__=='__main__': main()
