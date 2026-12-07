"""Ağın çıktısını orijinal görüntü koordinatlarına geri taşır."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from maritime.seg_data import letterbox

PALETTE=np.array([[235,70,70],[30,135,240],[175,135,230]],dtype=np.uint8)


@torch.inference_mode()
def predict_probabilities(model,image,size,device):
    tensor,_,geometry=letterbox(image,size=size)
    logits=model(tensor[None].to(device))
    x,y,w,h=[geometry[k] for k in ('left','top','width','height')]
    logits=logits[:,:,y:y+h,x:x+w]
    logits=F.interpolate(logits,size=(image.height,image.width),mode='bilinear',align_corners=False)
    return logits.softmax(1)[0].cpu().numpy()


def overlay(image,prediction,alpha=0.4):
    rgb=np.asarray(image.convert('RGB'))
    return Image.fromarray((rgb*(1-alpha)+PALETTE[prediction]*alpha).astype(np.uint8))
