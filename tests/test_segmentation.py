import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
import torch
from maritime.segmentation import MarineSegNet,segmentation_loss,load_checkpoint,ARCHITECTURE,CLASSES
from maritime.seg_data import letterbox
from maritime.seg_metrics import confusion_matrix,summarize
from maritime.seg_inference import predict_probabilities


class SegmentationTests(unittest.TestCase):
    def test_output_keeps_spatial_resolution_and_backward_works(self):
        model=MarineSegNet(4)
        output=model(torch.rand(2,3,33,49))
        self.assertEqual(tuple(output.shape),(2,3,33,49))
        segmentation_loss(output,torch.randint(0,3,(2,33,49))).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_ignore_pixels_have_zero_gradient(self):
        logits=torch.randn(1,3,2,2,requires_grad=True)
        targets=torch.tensor([[[0,255],[1,2]]])
        segmentation_loss(logits,targets).backward()
        self.assertTrue(torch.equal(logits.grad[0,:,0,1],torch.zeros(3)))

    def test_all_ignore_is_finite_zero(self):
        logits=torch.randn(1,3,2,2,requires_grad=True)
        loss=segmentation_loss(logits,torch.full((1,2,2),255,dtype=torch.long))
        loss.backward()
        self.assertEqual(loss.item(),0)
        self.assertEqual(logits.grad.abs().sum().item(),0)

    def test_letterbox_preserves_labels_and_ignore_padding(self):
        image=Image.new('RGB',(40,20))
        mask=Image.fromarray(np.tile(np.array([0,1,2,255],dtype=np.uint8),(20,10)))
        tensor,target,geometry=letterbox(image,mask,(32,32))
        self.assertEqual(tuple(tensor.shape),(3,32,32))
        self.assertEqual(geometry['top'],8)
        self.assertTrue((target[:8]==255).all())
        self.assertEqual(set(target.unique().tolist()),{0,1,2,255})

    def test_metrics_exclude_ignore_and_use_correct_axes(self):
        matrix=confusion_matrix(np.array([0,1,1,2]),np.array([0,0,1,255]))
        self.assertEqual(matrix.tolist(),[[1,1,0],[0,1,0],[0,0,0]])
        metrics=summarize(matrix)
        self.assertEqual(metrics['per_class'][0]['recall'],0.5)
        self.assertIsNone(metrics['per_class'][2]['iou'])
        self.assertEqual(metrics['mean_iou'],0.5)

    def test_checkpoint_roundtrip_and_incompatible_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt'
            model=MarineSegNet(4).eval()
            torch.save({'architecture':ARCHITECTURE,'classes':CLASSES,'base_channels':4,'model_state':model.state_dict()},path)
            restored,_=load_checkpoint(path)
            image=torch.rand(1,3,16,24)
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(image),restored(image)))
            torch.save({'architecture':'other'},path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_inference_removes_letterbox_before_restoring_original_size(self):
        class Stub(torch.nn.Module):
            def forward(self,x):
                result=torch.zeros(1,3,32,32)
                result[:,0]=10
                result[:,0,8:24]=0
                result[:,1,8:24]=10
                return result
        probabilities=predict_probabilities(Stub(),Image.new('RGB',(40,20)),(32,32),'cpu')
        self.assertEqual(probabilities.shape,(3,20,40))
        self.assertTrue((probabilities.argmax(0)==1).all())


if __name__=='__main__':
    unittest.main()
