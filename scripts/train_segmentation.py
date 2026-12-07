"""MarineSegNet'i LaRS maskeleriyle rastgele başlangıçtan eğitir."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from maritime.segmentation import MarineSegNet,segmentation_loss,choose_device,CLASSES,ARCHITECTURE
from maritime.seg_data import LaRSSegmentation
from maritime.seg_metrics import confusion_matrix,summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'Data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--height',type=int,default=384)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--base-channels',type=int,default=16)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto')
    p.add_argument('--train-limit',type=int)
    p.add_argument('--val-limit',type=int)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    if min(args.epochs,args.batch)<1 or args.lr<=0:
        p.error('Epoch, batch ve öğrenme hızı pozitif olmalı.')
    if (args.train_limit or args.val_limit or args.epochs<2) and not args.smoke:
        p.error('Kısa/sınırlı koşuda --smoke verin; tam eğitimle karıştırılmasın.')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device = choose_device(args.device)
    size = (args.height,args.width)
    train = LaRSSegmentation(args.data_root,'train',size,True,args.train_limit,args.seed)
    val = LaRSSegmentation(args.data_root,'val',size,False,args.val_limit,args.seed+1)
    model = MarineSegNet(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.0001)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train,batch_size=args.batch,shuffle=True,generator=generator,num_workers=0)
    val_loader = DataLoader(val,batch_size=args.batch,num_workers=0)
    args.output.mkdir(parents=True,exist_ok=False)
    configuration = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    configuration.update(architecture=ARCHITECTURE,classes=CLASSES,device_used=device,
                         initialization='random; no pretrained weights',torch_version=str(torch.__version__),
                         parameters=sum(v.numel() for v in model.parameters()),
                         train_images=[im.name for _,im in train.pairs],val_images=[im.name for _,im in val.pairs])
    (args.output/'config.json').write_text(json.dumps(configuration,indent=2)+'\n')
    print(f'{ARCHITECTURE}: {configuration["parameters"]:,} parametre; {device}; train={len(train)}, val={len(val)}; pretrained=False',flush=True)
    best = -1.0
    started = time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.
        for step,(images,targets) in enumerate(train_loader,1):
            images,targets = images.to(device),targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images),targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Eğitim kaybı sonlu değil.')
            loss.backward();optimizer.step()
            loss_sum += loss.item()*len(images)
            if step%25==0:
                print(f'epoch {epoch}/{args.epochs}, batch {step}/{len(train_loader)}, loss={loss.item():.4f}',flush=True)
        model.eval();matrix=np.zeros((3,3),dtype=np.int64);val_loss=0.
        with torch.inference_mode():
            for images,targets in val_loader:
                images,targets = images.to(device),targets.to(device)
                logits = model(images)
                val_loss += segmentation_loss(logits,targets).item()*len(images)
                matrix += confusion_matrix(logits.argmax(1).cpu().numpy(),targets.cpu().numpy())
        metrics = summarize(matrix)
        row = {'epoch':epoch,'train_loss':loss_sum/len(train),'val_loss':val_loss/len(val),
               'elapsed_s':time.perf_counter()-started,**metrics}
        with (args.output/'history.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        checkpoint = {'architecture':ARCHITECTURE,'classes':CLASSES,'base_channels':args.base_channels,
                      'input_size':list(size),'integration_only':args.smoke,'epoch':epoch,
                      'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                      'optimizer_state':optimizer.state_dict(),'metrics':metrics,'seed':args.seed,
                      'initialization':'random'}
        torch.save(checkpoint,args.output/'last.pt')
        score = metrics['mean_iou'] if metrics['mean_iou'] is not None else -1
        if score>best:
            best=score;torch.save(checkpoint,args.output/'best.pt')
        print(f'epoch={epoch} train_loss={row["train_loss"]:.4f} val_loss={row["val_loss"]:.4f} mIoU={score:.4f}',flush=True)
    print('Tamamlandı:',args.output,'TEKNİK KONTROL' if args.smoke else 'Tam eğitim')


if __name__=='__main__':
    main()
