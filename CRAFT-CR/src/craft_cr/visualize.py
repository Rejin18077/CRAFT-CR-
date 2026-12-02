import matplotlib.pyplot as plt
from .preprocessing import RGB_INDICES

def show_example(sample,pred=None,diagnostics=None):
    columns=[('Cloudy',sample['s2_cloudy'][list(RGB_INDICES)].permute(1,2,0).clamp(0,1)),('SAR VV',sample['s1_sar'][0]),('Clear target',sample['s2_clear'][list(RGB_INDICES)].permute(1,2,0).clamp(0,1))]
    if pred is not None: columns.append(('Prediction',pred[0,list(RGB_INDICES)].detach().permute(1,2,0).clamp(0,1)))
    if diagnostics is not None: columns.append(('Visibility score',diagnostics['M'][0,0].detach()))
    fig,axs=plt.subplots(1,len(columns),figsize=(3*len(columns),3))
    for ax,(title,img) in zip(axs,columns): ax.imshow(img,cmap='gray' if img.ndim==2 else None); ax.set_title(title); ax.axis('off')
    fig.tight_layout(); return fig
