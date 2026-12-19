import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from model import UNet,probabilities
from data import counts,metrics,normalize
from predict import viewer
from small_filaments import refine
from scipy import ndimage as ndi


class NeuralChecks(unittest.TestCase):
    def test_metrics_and_empty(self):
        self.assertEqual(metrics(counts([[1,0]],[[1,0]]))['dice'],1.)
        self.assertEqual(metrics(counts([[1,0]],[[0,1]]))['dice'],0.)
        self.assertEqual(metrics(counts([[0]],[[0]]))['dice'],1.)

    def test_shape_and_gradients(self):
        torch.set_num_threads(2);m=UNet();x=torch.rand(2,1,39,41);z=m(x)
        self.assertEqual(z.shape,x.shape)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.zeros_like(z));loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_tiled_large_image(self):
        class Constant(torch.nn.Module):
            def forward(self,x):return x*0
        p=probabilities(Constant(),np.zeros((519,601),dtype='float32'),torch.device('cpu'))
        self.assertEqual(p.shape,(519,601));np.testing.assert_allclose(p,.5,atol=1e-6)

    def test_constant_and_viewer(self):
        x,_=normalize(np.ones((2,32,32),dtype='uint16'));self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.dtype,np.float32)
        varied,_=normalize(np.arange(1024,dtype='uint16').reshape(1,32,32))
        self.assertEqual(varied.dtype,np.float32)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'view.html';viewer(p,x,np.zeros_like(x,dtype='uint8'),np.zeros_like(x,dtype='uint8'))
            html=p.read_text(encoding='utf-8');self.assertIn('data:image/png;base64,',html);self.assertNotIn('FRAMES_DATA',html)

    def test_short_stationary_line_and_preserve_base(self):
        rng=np.random.default_rng(7);x=rng.normal(.1,.005,(3,96,96)).astype('float32')
        for t in range(3):
            signal=np.zeros((96,96),dtype='float32');signal[45:48,35:43]=.8
            x[t]+=ndi.gaussian_filter(signal,.7)
        base=np.zeros_like(x,dtype='uint8');base[:,5:8,5:25]=1
        enhanced,accepted,uncertain,report=refine(x,np.zeros_like(x),base)
        self.assertTrue(np.all(enhanced[base>0]))
        self.assertTrue(accepted[:,45:48,35:43].any())
        self.assertTrue(any(r['shape_supported'] for r in report['objects']))

    def test_stationary_compact_point_remains_uncertain(self):
        yy,xx=np.mgrid[:96,:96];blob=np.exp(-((yy-48)**2+(xx-40)**2)/(2*1.3**2)).astype('float32')
        rng=np.random.default_rng(8);x=rng.normal(.1,.005,(3,96,96)).astype('float32')+blob
        base=np.zeros_like(x,dtype='uint8')
        enhanced,accepted,uncertain,report=refine(x,np.zeros_like(x),base)
        self.assertTrue(uncertain[:,46:51,38:43].any())
        self.assertFalse(accepted[:,46:51,38:43].any())

    def test_moving_compact_point_uses_both_time_directions(self):
        yy,xx=np.mgrid[:96,:96];rng=np.random.default_rng(9);x=rng.normal(.1,.005,(3,96,96)).astype('float32')
        for t in range(3):x[t]+=np.exp(-((yy-48)**2+(xx-(30+t*4))**2)/(2*1.3**2)).astype('float32')
        base=np.zeros_like(x,dtype='uint8');enhanced,accepted,uncertain,report=refine(x,np.zeros_like(x),base)
        supported={r['frame'] for r in report['objects'] if r['motion_supported']}
        self.assertEqual(supported,{0,1,2})
        self.assertTrue(all(accepted[t,46:51,28+t*4:33+t*4].any() for t in range(3)))

    def test_no_halo_growth_on_already_detected_filament(self):
        x=np.zeros((1,64,64),dtype='float32');x[0,30:33,15:45]=1
        base=(x>0).astype('uint8');blur=ndi.gaussian_filter(x,(0,1,1))
        enhanced,accepted,uncertain,report=refine(blur,np.zeros_like(x),base)
        np.testing.assert_array_equal(enhanced,base)

    def test_stationary_clutter_does_not_fabricate_motion(self):
        yy,xx=np.mgrid[:96,:96];rng=np.random.default_rng(10);x=rng.normal(.1,.003,(3,96,96)).astype('float32')
        for cx in [25,40,55]:x+=np.exp(-((yy-48)**2+(xx-cx)**2)/(2*1.1**2)).astype('float32')
        base=np.zeros_like(x,dtype='uint8');enhanced,accepted,uncertain,report=refine(x,np.zeros_like(x),base)
        self.assertFalse(any(r['motion_supported'] for r in report['objects']))
        self.assertFalse(accepted[:,44:53,20:61].any())

    def test_sensitive_viewer_contains_comparison_modes(self):
        x=np.zeros((1,16,16),dtype='float32');base=np.zeros_like(x,dtype='uint8');enhanced=base.copy();enhanced[0,5,5]=1
        uncertain=base.copy();uncertain[0,10,10]=1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'view.html';viewer(p,x,enhanced,base,base,uncertain)
            html=p.read_text(encoding='utf-8')
            for key in ['base_mask','all_mask','base_errors','value="all"']:self.assertIn(key,html)


if __name__=='__main__':unittest.main()
