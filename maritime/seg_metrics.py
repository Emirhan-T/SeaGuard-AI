"""Piksel karışıklık matrisi. Satırlar gerçek, sütunlar tahmin sınıfları."""
import numpy as np
from maritime.segmentation import CLASSES


def confusion_matrix(prediction,target):
    prediction,target = np.asarray(prediction),np.asarray(target)
    if prediction.shape!=target.shape:
        raise ValueError('Tahmin ve etiket boyutu aynı olmalı.')
    valid = target!=255
    p,t = prediction[valid].astype(np.int64),target[valid].astype(np.int64)
    if np.any((p<0)|(p>2)|(t<0)|(t>2)):
        raise ValueError('Sınıf ID’si 0/1/2 olmalı; etikette 255 ignore olabilir.')
    return np.bincount(t*3+p,minlength=9).reshape(3,3)


def summarize(matrix):
    matrix = np.asarray(matrix,dtype=np.float64)
    rows = []
    for i,name in enumerate(CLASSES):
        tp = matrix[i,i]
        gt,pred = matrix[i].sum(),matrix[:,i].sum()
        union = gt+pred-tp
        rows.append({'class':name,'pixels':int(gt),'iou':float(tp/union) if union else None,
                     'precision':float(tp/pred) if pred else None,'recall':float(tp/gt) if gt else None})
    ious = [r['iou'] for r in rows if r['iou'] is not None]
    return {'confusion_matrix':matrix.astype(np.int64).tolist(),'per_class':rows,
            'mean_iou':float(np.mean(ious)) if ious else None,
            'pixel_accuracy':float(np.trace(matrix)/matrix.sum()) if matrix.sum() else None}
