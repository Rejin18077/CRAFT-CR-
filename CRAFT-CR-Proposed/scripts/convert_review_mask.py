#!/usr/bin/env python3
"""Convert a manually painted 64x64 grayscale PNG to 0/1/255 NPY labels."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def read_labels(path):
    image=Image.open(path)
    if image.mode=='L':
        x=np.asarray(image)
    elif image.mode in ('RGB','RGBA'):
        data=np.asarray(image)
        if not (np.array_equal(data[:,:,0],data[:,:,1]) and np.array_equal(data[:,:,1],data[:,:,2])):
            raise ValueError('RGB mask channels must be identical grayscale values')
        if image.mode=='RGBA' and not np.all(data[:,:,3]==255):raise ValueError('Mask transparency is not allowed')
        x=data[:,:,0]
    else:raise ValueError('Expected an opaque grayscale PNG')
    if x.shape!=(64,64):raise ValueError('Mask must be exactly 64x64, without resizing')
    if not np.isin(x,[0,127,255]).all():raise ValueError('Use only grayscale values 0=clear, 255=cloud, 127=unknown; disable antialiasing')
    return np.where(x==255,1,np.where(x==127,255,0)).astype('uint8')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('png');p.add_argument('npy');a=p.parse_args()
    labels=read_labels(a.png)
    dest=Path(a.npy)
    if dest.suffix!='.npy':raise ValueError('Output must end with .npy')
    dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,labels)
    print(f'Saved {dest}: clear={(labels==0).sum()}, cloud={(labels==1).sum()}, unknown={(labels==255).sum()}')
if __name__=='__main__':main()
