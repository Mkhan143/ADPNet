import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import torch
from models.adpnet import ADPNet, DCTM
from losses import HistoricalLoss, PaperEquationLoss
from data import paired_files, PolypDataset
from metrics import per_image_metrics

class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)
    def test_historical_model(self):
        model=ADPNet().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),61787915)
        with torch.inference_mode():
            self.assertEqual(tuple(model(torch.rand(1,3,256,256)).shape),(1,1,256,256))
        with self.assertRaises(ValueError): model(torch.rand(1,3,64,64))
    def test_spatial_independence(self):
        model=DCTM(16,256,'spatial').eval()
        x=torch.randn(1,16,4,4); y=torch.randn_like(x)
        with torch.inference_mode():
            torch.testing.assert_close(model(x),model(torch.cat([x,y]))[:1],rtol=1e-4,atol=1e-5)
    def test_losses(self):
        for fn in (HistoricalLoss(),PaperEquationLoss()):
            x=torch.randn(2,1,32,32,requires_grad=True); y=(torch.rand_like(x)>.5).float()
            loss=fn(x,y); loss.backward(); self.assertTrue(torch.isfinite(x.grad).all())
    def test_metrics(self):
        x=torch.tensor([[[[.1,-.1]]]]); y=torch.tensor([[[[1.,0.]]]])
        self.assertAlmostEqual(per_image_metrics(x,y)[0,0].item(),1.)
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'x').mkdir(); (p/'y').mkdir()
            cv2.imwrite(str(p/'x/a.png'),np.zeros((32,32,3),np.uint8)); cv2.imwrite(str(p/'y/a.png'),np.ones((32,32),np.uint8)*255)
            x,y,n=PolypDataset(p/'x',p/'y',32)[0]; self.assertEqual(tuple(x.shape),(3,32,32)); self.assertTrue((y==1).all())
            (p/'y/a.png').rename(p/'y/b.png')
            with self.assertRaises(ValueError): paired_files(p/'x',p/'y')
    def test_candidate_ablations(self):
        for variant in ('baseline','without_asapm','without_dctm'):
            model=ADPNet(variant=variant,attention_mode='spatial').eval()
            with torch.inference_mode(): self.assertEqual(tuple(model(torch.rand(1,3,32,32)).shape),(1,1,32,32))
            del model
if __name__=='__main__': unittest.main()
