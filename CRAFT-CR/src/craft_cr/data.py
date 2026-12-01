"""Synthetic fixtures and explicit-manifest GeoTIFF reader."""
import csv
import logging
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .preprocessing import normalize_s1, normalize_s2

class SyntheticDataset(Dataset):
    def __init__(self,length=4,size=16,seed=42): self.length=length; self.size=size; self.seed=seed
    def __len__(self): return self.length
    def __getitem__(self,i):
        if not 0<=i<self.length: raise IndexError(i)
        gen=torch.Generator().manual_seed(self.seed+i); clear=torch.rand(13,self.size,self.size,generator=gen); sar=torch.rand(2,self.size,self.size,generator=gen)*2
        mask=(torch.rand(1,self.size,self.size,generator=gen)>.7).float(); cloudy=clear*(1-mask)+mask*.9
        return {'s2_cloudy':cloudy,'s1_sar':sar,'s2_clear':clear,'input_valid_mask':torch.ones_like(mask),'valid_mask':torch.ones_like(mask),'mask_for_training':mask,'mask_for_evaluation':mask,'sample_id':f'synthetic-{i}','roi':f'synthetic-{i}'}

class ManifestDataset(Dataset):
    """Manifest columns id, roi, s1, cloudy, clear; paths explicit and matched.

    Only use a manifest constructed and checked against official ROI split files.
    """
    def __init__(self,manifest,split):
        with open(manifest,newline='') as f: rows=list(csv.DictReader(f))
        seen_roi={}
        for row in rows:
            roi=row['roi']; part=row['split']
            if part not in ('train','val','test'): raise ValueError('invalid split')
            if roi in seen_roi and seen_roi[roi]!=part: raise ValueError(f'ROI leakage: {roi}')
            seen_roi[roi]=part
        self.rows=[r for r in rows if r['split']==split]
        if not self.rows: raise ValueError('manifest has no rows for requested split')
        ids=[r['id'] for r in self.rows]
        if len(ids)!=len(set(ids)): raise ValueError('duplicate sample IDs')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        import rasterio
        row=self.rows[i]; arrays=[]; metadata=[]
        for key,count in [('s1',2),('cloudy',13),('clear',13)]:
            with rasterio.open(Path(row[key])) as ds:
                if ds.count!=count: raise ValueError(f'{key}: expected {count} bands, got {ds.count}')
                arr=ds.read(masked=True).astype("float32"); arrays.append(arr); metadata.append((ds.crs,ds.transform,ds.width,ds.height))
        if metadata[0][0] is None: raise ValueError('CRS is missing')
        if metadata[0]!=metadata[1] or metadata[1]!=metadata[2]: raise ValueError('CRS, transform or dimensions do not match')
        import numpy as np
        masks=[~np.ma.getmaskarray(arr).any(axis=0) & np.isfinite(arr.filled(np.nan)).all(axis=0) for arr in arrays]
        input_valid=masks[0]&masks[1]
        valid=input_valid&masks[2]
        invalid_count=int((~valid).sum())
        if invalid_count: logging.warning('%s: %d invalid pixels excluded',row['id'],invalid_count)
        for name,array,lo,hi in (('VV',arrays[0][0],-25,0),('VH',arrays[0][1],-35,0),('cloudy',arrays[1],0,10000),('clear',arrays[2],0,10000)):
            values=array.compressed(); extreme=int(((values<lo)|(values>hi)).sum())
            if extreme: logging.warning('%s: %s has %d values outside clipping range',row['id'],name,extreme)
        a,b,c=[torch.from_numpy(np.nan_to_num(x.filled(0),nan=0.,posinf=0.,neginf=0.).astype('float32')) for x in arrays]
        result={'s1_sar':normalize_s1(a),'s2_cloudy':normalize_s2(b),'s2_clear':normalize_s2(c),'input_valid_mask':torch.from_numpy(input_valid[None].astype('float32')),'valid_mask':torch.from_numpy(valid[None].astype('float32')),'sample_id':row['id'],'roi':row['roi']}
        for column,key in (('training_mask','mask_for_training'),('evaluation_mask','mask_for_evaluation')):
            if row.get(column):
                if not row.get(column+'_provenance'): raise ValueError(f'{column} requires provenance')
                with rasterio.open(Path(row[column])) as ds:
                    if (ds.crs,ds.transform,ds.width,ds.height)!=metadata[0] or ds.count!=1: raise ValueError(f'{column} is not aligned')
                    mask=ds.read(1,masked=True)
                    if np.ma.getmaskarray(mask).any() or not np.isfinite(mask).all() or np.any(mask<0) or np.any(mask>1): raise ValueError(f'{column} must be valid in [0,1]')
                    result[key]=torch.from_numpy(np.asarray(mask,dtype='float32')[None])
        return result

class AlignedAugmentation(Dataset):
    """Identical flips and quarter-turns for all spatial fields, training only."""
    def __init__(self,dataset): self.dataset=dataset
    def __len__(self): return len(self.dataset)
    def __getitem__(self,i):
        sample=self.dataset[i]; flip_x=bool(torch.randint(2,()).item()); flip_y=bool(torch.randint(2,()).item()); k=int(torch.randint(4,()).item())
        spatial=('s1_sar','s2_cloudy','s2_clear','input_valid_mask','valid_mask','mask_for_training','mask_for_evaluation')
        for key in spatial:
            if key in sample:
                x=sample[key]
                if flip_x: x=x.flip(-1)
                if flip_y: x=x.flip(-2)
                sample[key]=torch.rot90(x,k,(-2,-1)).contiguous()
        return sample

class MirrorPilotDataset(Dataset):
    """Small HF viewer subset: per-sample arrays without CRS or verified ROI."""
    def __init__(self,manifest,split,crop_size=64):
        with open(manifest,newline='') as f: rows=list(csv.DictReader(f))
        self.rows=[r for r in rows if r['split']==split]; self.crop_size=crop_size
        if not self.rows: raise ValueError(f'no {split} records in mirror pilot')
        if crop_size<1 or crop_size>256: raise ValueError('crop_size must be in [1,256]')
        if {r['roi'] for r in rows if r['split']=='train'} & {r['roi'] for r in rows if r['split']=='val'}: raise ValueError('scene overlap')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        import numpy as np
        row=self.rows[i]
        with np.load(row['path'],allow_pickle=False) as d:
            s=np.asarray(d['sar'],dtype='float32'); o=np.asarray(d['cloudy'],dtype='float32'); t=np.asarray(d['target'],dtype='float32')
        if s.shape!=(2,256,256) or o.shape!=(13,256,256) or t.shape!=(13,256,256): raise ValueError('invalid mirror array shape')
        k=self.crop_size; start=(256-k)//2
        s,o,t=[x[:,start:start+k,start:start+k] for x in (s,o,t)]
        input_valid=np.isfinite(s).all(0)&np.isfinite(o).all(0)
        valid=input_valid&np.isfinite(t).all(0)
        s,o,t=[torch.from_numpy(np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).copy()) for x in (s,o,t)]
        return {'s1_sar':normalize_s1(s),'s2_cloudy':normalize_s2(o),'s2_clear':normalize_s2(t),'input_valid_mask':torch.from_numpy(input_valid[None].astype('float32')),'valid_mask':torch.from_numpy(valid[None].astype('float32')),'sample_id':row['id'],'roi':row['roi']}
