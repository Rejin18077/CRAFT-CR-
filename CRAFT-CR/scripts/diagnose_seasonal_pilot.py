#!/usr/bin/env python3
"""Visualize uncalibrated C3 scores on the held-out pilot scenes."""
import csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from craft_cr.experiment import make_model,make_loader,to_device,forward_model
from craft_cr.train import load_checkpoint

out=Path('outputs/seasonal_pilot'); checkpoint=out/'C3/best.pt';cfg=torch.load(checkpoint,map_location='cpu',weights_only=False)['config'];device=torch.device('cuda');torch.set_num_threads(2);model=make_model(cfg).to(device);load_checkpoint(checkpoint,model);model.eval();rows=[]
with torch.no_grad():
    for batch in make_loader(cfg,'val'):
        batch=to_device(batch,device);prediction,aux=forward_model(model,batch)
        for i in range(len(prediction)):
            row={'sample_id':batch['sample_id'][i],'roi':batch['roi'][i],'visibility_mean':float(aux['M'][i].mean())}
            for level in range(3):
                row[f'reliability_{level+1}_mean']=float(aux['R'][level][i].mean());row[f'gate_{level+1}_mean']=float(aux['G'][level][i].mean())
            rows.append(row)
            if len(rows)==1:
                rgb=lambda x:x[[3,2,1]].detach().cpu().permute(1,2,0).clamp(0,1)
                images=[('Cloudy S2',rgb(batch['s2_cloudy'][i])),('SAR VV',batch['s1_sar'][i,0].cpu()),('Clear target',rgb(batch['s2_clear'][i])),('C3 prediction',rgb(prediction[i])),('Visibility score',aux['M'][i,0].cpu())]
                for level in range(3):images += [(f'Reliability {level+1}',aux['R'][level][i,0].cpu()),(f'Gate {level+1}',aux['G'][level][i].mean(0).cpu())]
                fig,axs=plt.subplots(3,4,figsize=(12,9));
                for ax,(title,image) in zip(axs.ravel(),images):ax.imshow(image,cmap='viridis' if image.ndim==2 else None);ax.set_title(title);ax.axis('off')
                for ax in axs.ravel()[len(images):]:ax.axis('off')
                fig.suptitle('C3 diagnostics: single pilot validation sample; scores uncalibrated');fig.tight_layout();fig.savefig(out/'diagnostics_C3.png',dpi=140);plt.close(fig)
with (out/'diagnostic_scores.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
print('Saved score diagnostics for',len(rows),'held-out samples. No independent cloud mask was used.')
