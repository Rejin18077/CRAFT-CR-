import json
from .metrics import metrics
from .experiment import forward_model
import torch

def evaluate(model,loader,output=None):
    model.eval(); rows=[]
    with torch.no_grad():
        for batch in loader:
            pred,_=forward_model(model,batch)
            for i in range(pred.shape[0]):
                row=metrics(pred[i:i+1],batch['s2_clear'][i:i+1],batch['valid_mask'][i:i+1]); row['sample_id']=batch['sample_id'][i]; rows.append(row)
    if output:
        with open(output,'w') as f: json.dump(rows,f,indent=2,allow_nan=True)
    return rows
