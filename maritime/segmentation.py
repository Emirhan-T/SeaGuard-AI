"""Hazır ağırlık kullanmayan, standart encoder-decoder ilkeleriyle kurulan ağ.

Üç havuzlama, üç skip bağlantısı ve tam çözünürlükte üç sınıflı çıkış.
Bu tasarım yeni bir bilimsel mimari iddiası değildir.
"""
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ['obstacle', 'water', 'sky']
IGNORE = 255
ARCHITECTURE = 'MarineSegNet-v1'


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels,out_channels,3,padding=1,bias=False),
            nn.GroupNorm(4,out_channels),nn.ReLU(),
            nn.Conv2d(out_channels,out_channels,3,padding=1,bias=False),
            nn.GroupNorm(4,out_channels),nn.ReLU())


class MarineSegNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        if base_channels < 4 or base_channels % 4:
            raise ValueError('base_channels pozitif ve 4’ün katı olmalı.')
        c = base_channels
        self.encoder1 = ConvBlock(3,c)
        self.encoder2 = ConvBlock(c,c*2)
        self.encoder3 = ConvBlock(c*2,c*4)
        self.bottleneck = ConvBlock(c*4,c*8)
        self.decoder3 = ConvBlock(c*12,c*4)
        self.decoder2 = ConvBlock(c*6,c*2)
        self.decoder1 = ConvBlock(c*3,c)
        self.head = nn.Conv2d(c,3,1)
        self.pool = nn.MaxPool2d(2)

    def forward(self,x):
        a = self.encoder1(x)
        b = self.encoder2(self.pool(a))
        c = self.encoder3(self.pool(b))
        z = self.bottleneck(self.pool(c))
        z = self.decoder3(torch.cat([F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c],dim=1))
        z = self.decoder2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],dim=1))
        z = self.decoder1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],dim=1))
        return self.head(z)


def segmentation_loss(logits,targets):
    """Engel ağırlıklı CE + soft Dice. Ignore piksellerin gradyanı sıfırdır."""
    valid = targets != IGNORE
    if not valid.any():
        return logits.sum()*0
    ce = F.cross_entropy(logits,targets,weight=logits.new_tensor([2.,1.,1.]),ignore_index=IGNORE)
    safe = targets.masked_fill(~valid,0)
    truth = F.one_hot(safe,3).permute(0,3,1,2).to(logits.dtype)*valid[:,None]
    probabilities = logits.softmax(dim=1)*valid[:,None]
    intersection = (probabilities*truth).sum((0,2,3))
    denominator = (probabilities+truth).sum((0,2,3))
    present = truth.sum((0,2,3)) > 0
    dice = ((2*intersection+1e-6)/(denominator+1e-6))[present].mean()
    return ce + (1-dice)*0.5


def choose_device(requested='auto'):
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA bu oturumda kullanılamıyor.')
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS bu oturumda kullanılamıyor; normal Terminal veya --device cpu kullanın.')
    return requested


def load_checkpoint(path,device='cpu'):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('architecture') != ARCHITECTURE or checkpoint.get('classes') != CLASSES:
        raise ValueError('Bu dosya MarineSegNet-v1 / LaRS üç sınıf checkpoint’i değil.')
    model = MarineSegNet(checkpoint['base_channels'])
    model.load_state_dict(checkpoint['model_state'],strict=True)
    return model.to(device).eval(),checkpoint
