"""LaRS semantic maskeleri: en/boy oranı korunur, padding ignore=255 olur."""
from pathlib import Path
import random
import numpy as np
from PIL import Image,ImageEnhance,ImageOps
import torch
from torch.utils.data import Dataset


def letterbox(image,mask=None,size=(384,640)):
    height,width = size
    iw,ih = image.size
    scale = min(width/iw,height/ih)
    nw,nh = max(1,round(iw*scale)),max(1,round(ih*scale))
    left,top = (width-nw)//2,(height-nh)//2
    canvas = Image.new('RGB',(width,height),(114,114,114))
    canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    tensor = torch.from_numpy(np.asarray(canvas).copy()).permute(2,0,1).float()/255
    geometry = {'left':left,'top':top,'width':nw,'height':nh,'original_size':[iw,ih]}
    target = None
    if mask is not None:
        padded = Image.new('L',(width,height),255)
        padded.paste(mask.resize((nw,nh),Image.Resampling.NEAREST),(left,top))
        target = torch.from_numpy(np.asarray(padded).copy()).long()
    return tensor,target,geometry


class LaRSSegmentation(Dataset):
    def __init__(self,data_root,split,size=(384,640),augment=False,limit=None,seed=42):
        if split not in ('train','val'):
            raise ValueError('Yerelde etiketli train veya val kullanılmalı.')
        if min(size)<8 or any(v%8 for v in size):
            raise ValueError('Giriş yüksekliği/genişliği en az 8 ve 8’in katı olmalı.')
        if augment and split!='train':
            raise ValueError('Doğrulamada augmentation uygulanamaz.')
        root = Path(data_root)
        masks = root/'lars_v1.0.0_annotations'/split/'semantic_masks'
        images = root/'lars_v1.0.0_images'/split/'images'
        self.pairs = [(p,images/(p.stem+'.jpg')) for p in sorted(masks.glob('*.png'))]
        if not self.pairs or any(not image.is_file() for _,image in self.pairs):
            raise ValueError(f'{split}: maske/görüntü eşleşmesi eksik.')
        listed = set((root/'lars_v1.0.0_images'/split/'image_list.txt').read_text().split())
        if listed!={p.stem for p,_ in self.pairs}:
            raise ValueError(f'{split}: görüntü listesiyle maskeler eşleşmiyor.')
        if limit is not None:
            if limit<1:
                raise ValueError('Örnek sınırı pozitif olmalı.')
            self.pairs = random.Random(seed).sample(self.pairs,min(limit,len(self.pairs)))
        self.size,self.augment = size,augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self,index):
        mask_path,image_path = self.pairs[index]
        with Image.open(image_path) as handle:
            image = handle.convert('RGB')
        with Image.open(mask_path) as handle:
            mask = handle.convert('L')
        if image.size!=mask.size or not set(np.unique(np.asarray(mask))).issubset({0,1,2,255}):
            raise ValueError(f'Geçersiz maske veya boyut: {mask_path}')
        if self.augment:
            if random.random()<0.5:
                image,mask = ImageOps.mirror(image),ImageOps.mirror(mask)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8,1.2))
        tensor,target,_ = letterbox(image,mask,self.size)
        return tensor,target
