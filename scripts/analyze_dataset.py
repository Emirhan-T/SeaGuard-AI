"""Kullanılan verinin sınıf dengesini ve yüzücü boyutlarını çiz."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runs/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    audit = json.loads((ROOT/'reports/data_audit.json').read_text())
    labels = audit['classes']
    fig,axes = plt.subplots(1,2,figsize=(14,5),layout='constrained')
    x = np.arange(len(labels))
    sizes,groups = {},{}
    for index,split in enumerate(('train','val')):
        values = [audit['splits'][split]['instances'].get(name,0) for name in labels]
        bars = axes[0].bar(x+(index-0.5)*0.38,values,width=0.38,label=split)
        axes[0].bar_label(bars,padding=3,fontsize=8)
        data = json.loads((ROOT/f'Data/lars_v1.0.0_annotations/{split}/panoptic_annotations.json').read_text())
        images = {im['id']:im for im in data['images']}
        kept = {p.stem for p in (ROOT/f'datasets/lars_detection/images/{split}').glob('*.jpg')}
        groups[split] = {name.rsplit('_',1)[0] for name in kept}
        sizes[split] = [min(s['bbox'][2:]) for a in data['annotations']
                        if Path(images[a['image_id']]['file_name']).stem in kept
                        for s in a['segments_info'] if s['category_id']==15]
    bins = [0,4,8,16,32,64,128,float('inf')]
    names = ['<4','4–7','8–15','16–31','32–63','64–127','128+']
    counts = {split:np.histogram(values,bins=bins)[0] for split,values in sizes.items()}
    for index,split in enumerate(('train','val')):
        bars = axes[1].bar(np.arange(len(names))+(index-0.5)*0.38,counts[split],width=0.38,label=split)
        axes[1].bar_label(bars,padding=3,fontsize=8)
    axes[0].set(xticks=x,xticklabels=labels,yscale='log',ylabel='Instance count (log scale)',title='Filtered LaRS: class distribution')
    axes[0].tick_params(axis='x',rotation=40)
    axes[0].set_ylim(1,12000)
    axes[1].set(xticks=np.arange(len(names)),xticklabels=names,ylabel='Swimmer instances',xlabel='Shortest box side in original image (pixels)',title='Swimmer object size')
    for ax in axes:
        ax.legend()
        ax.grid(axis='y',alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(ROOT/'reports/dataset_analysis.png',dpi=160)
    plt.close(fig)
    overlap = sorted(groups['train'] & groups['val'])
    payload = {'filename_prefix_overlap':overlap,
               'prefix_rule':'Image stem without last underscore-separated frame number; heuristic only, not verified scene IDs.',
               'warning':'No identical images does not establish independent filming sources. Keep a separate real video for final demo/evaluation.',
               'swimmer_short_side_bins':names,
               'swimmer_counts':{split:[int(v) for v in values] for split,values in counts.items()}}
    (ROOT/'reports/dataset_analysis.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('Grafik: reports/dataset_analysis.png')
    print('Train/val dosya öneki kesişimi:',len(overlap),'(çekim bağımsızlığı kanıtı değildir)')


if __name__ == '__main__':
    main()
