"""Prepare reviewed existing-label hard examples and a fixed-quota plan. No training."""
from pathlib import Path
import json
import math
import shutil
import sys
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from maritime.manifest_data import ManifestSegmentation, QuotaSampler, sha256, validate_split_separation, sampling_distribution

# Visual shortlist review: retain visible buoys; omit ambiguous white blobs, tiny
# uncertain targets, clipped target and redundant neighbours. Existing LaRS masks
# are reused, not contours derived from model predictions.


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def main():
    audit = ROOT/'runs/data_audit/hard_buoys_v3_01'
    mined = json.loads((audit/'candidates.json').read_text())
    specification = json.loads((ROOT/'configs/hard_buoy_v3.json').read_text())
    assert mined['checkpoint_sha256'] == specification['frozen_checkpoint_sha256']
    assert mined['train_manifest_sha256'] == specification['selection_train_manifest_sha256']
    candidates = {r['id']:r for r in mined['candidates']}
    selected = [dict(candidates[identifier], review_index=mined['shortlist'].index(identifier),
                     review='assistant visual review: visible buoy, existing LaRS label retained; not independent expert validation') for identifier in specification['selected_candidate_ids']]
    old = ROOT/'datasets/buoy_finetune_v2'; out = ROOT/'datasets/buoy_finetune_v3'
    if out.exists(): raise FileExistsError(out)
    assert sha256(old/'train_manifest.json')==mined['train_manifest_sha256']
    train = json.loads((old/'train_manifest.json').read_text())
    parents = {r['parent_image'] for r in selected}
    assert len(parents)==len(selected)
    full = {r['parent_image']:r for r in train['samples'] if r['kind']=='full'}
    # Existing crop files remain untouched. Replace selected-parent crop views in
    # this new manifest so the hard pool always depicts the reviewed target.
    retained = [r for r in train['samples'] if r['kind']=='full' or r['parent_image'] not in parents]
    out.mkdir(parents=True)
    for row in selected:
        source = full[row['parent_image']]
        assert source['source_group']==row['source_group'] and source['source_image_sha256']==row['source_image_sha256']
        assert sha256(ROOT/row['panoptic_path'])==row['panoptic_sha256']
        image = Image.open(ROOT/source['image']).convert('RGB'); mask = Image.open(ROOT/source['mask']).convert('L')
        x,y,w,h=map(int,row['bbox']); side=max(96,math.ceil(max(w,h)*4));cx=x+w/2;cy=y+h/2
        box=[max(0,math.floor(cx-side/2)),max(0,math.floor(cy-side/2)),min(image.width,math.ceil(cx+side/2)),min(image.height,math.ceil(cy+side/2))]
        imagepath=out/'hard/images'/f'{row["id"]}.png';maskpath=out/'hard/masks'/f'{row["id"]}.png'
        for p,value in [(imagepath,image.crop(box)),(maskpath,mask.crop(box))]:
            p.parent.mkdir(parents=True,exist_ok=True);value.save(p)
        assert np.array_equal(Image.open(maskpath),np.asarray(mask)[box[1]:box[3],box[0]:box[2]])
        retained.append({**source,'kind':'buoy_crop','image':imagepath.relative_to(ROOT).as_posix(),
                         'mask':maskpath.relative_to(ROOT).as_posix(),'image_sha256':sha256(imagepath),'mask_sha256':sha256(maskpath),
                         'instance_id':row['instance_id'],'crop_xyxy':box,'native_bbox':row['bbox'],
                         'hard_example':True,'hard_example_id':row['id']})
    train.update(samples=retained,note='V2 full membership retained; reviewed hard-parent crop views replaced by one target-centred context crop per parent. Original files untouched.',hard_examples=selected)
    write(out/'train_manifest.json',train)
    for name in ('val_manifest.json','diagnostic_manifest.json'):
        shutil.copy2(old/name,out/name)
        assert (old/name).read_bytes()==(out/name).read_bytes()
    plan={'schema_version':1,'status':'prepared_not_trained','train_manifest_sha256':sha256(out/'train_manifest.json'),
          'hard_parent_images':sorted(parents),'pool_probabilities':specification['pool_probabilities'],
          'unit':'parent_image; equal balanced cycles within each pool; uniform view if multiple views; shuffle all selected indices',
          'note':'Exact pool quotas per epoch by largest remainder. At least floor(pool quota / parent count) exposures for each hard parent per view per epoch. Exposure is not an accuracy guarantee.'}
    write(out/'sampling_plan.json',plan)
    tr=ManifestSegmentation(out/'train_manifest.json','train',(512,896))
    va=ManifestSegmentation(out/'val_manifest.json','val',(512,896));di=ManifestSegmentation(out/'diagnostic_manifest.json','val',(512,896))
    validate_split_separation(tr,va,di)
    sampler=QuotaSampler(tr,plan,42); draws=list(sampler); assert len(draws)==len(tr)
    counts=Counter(draws);exposure=[]
    for parent in sorted(parents):
        entry={'parent_image':parent}
        for kind in ('full','buoy_crop'):
            indices=[i for i,r in enumerate(tr.records) if r['parent_image']==parent and r['kind']==kind]
            entry[kind+'_draws']=sum(counts[i] for i in indices)
            for i in indices:
                tensor,target=tr[i];assert 0 in target.unique().tolist()
        exposure.append(entry)
    report={'training_started':False,'optimizer_created':False,'push_performed':False,
            'selected_parents':len(parents),'selected_source_groups':len({r['source_group'] for r in selected}),
            'counts':dict(Counter(r['kind'] for r in tr.records)),'pool_quotas':sampler.quotas,
            'minimum_hard_full_draws_per_parent_per_epoch':sampler.quotas['hard_full']//len(parents),
            'minimum_hard_crop_draws_per_parent_per_epoch':sampler.quotas['hard_crop']//len(parents),
            'seed42_one_epoch_index_simulation':exposure,'expected_distribution':sampling_distribution(tr,sampler.weights),
            'validation_and_diagnostic_unchanged':True,'split_separation_passed':True,
            'limitations':['Selected from known training data: harder examples, not new independent source images.',
                          'Most targets have 16-38px short side, unlike the large ribbed demo buoy. This improves failure coverage but is not a direct replacement for larger dark ribbed examples.',
                          'Existing official labels reused; candidate core metric erodes 1px boundary, and is distinct from previous manual four-frame metric.',
                          'Source family IDs are conservative filename groups, not verified independent scenes.',
                          'A fixed 20% hard pool is an experiment proposal, not demonstrated model improvement.']}
    write(out/'preparation_report.json',report)
    write(audit/'reviewed_selection.json',{'selection':selected,'excluded_shortlist_indices':sorted(set(range(len(mined['shortlist'])))-{r['review_index'] for r in selected}),
                                          'exclusion_reason':'Visual uncertainty, clipping, or redundant neighbour. No validation samples promoted to train.'})
    html='<meta charset="utf-8"><title>Hard buoy selection</title><style>body{font:17px system-ui;max-width:1200px;margin:30px auto}img{max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,1fr)}</style><h1>Reviewed hard training buoys</h1><p>Original crop / frozen baseline body coverage. Green: detected core; red: missed core. Existing TRAIN-only labels. These are mostly small buoys, not additional large ribbed buoys.</p><div class="grid">'
    for r in selected: html+=f'<div><p>{r["parent_image"]}<br>Missed core: {r["missed_core_fraction"]:.1%}</p><img src="previews/{r["id"]}.png"></div>'
    html+='</div><p>Pool shares: 70% base full, 10% base crop, 15% hard full, 5% hard crop. No training or push.</p>'
    (audit/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('expected_distribution','seed42_one_epoch_index_simulation')},indent=2))


if __name__=='__main__': main()
