import unittest
from unittest.mock import patch
import numpy as np
from rim_tracing import RimTrace
from yolo_validation import check,validate

def rim(y, weak=False):
    return RimTrace(y,((0,y),(199,y)),8 if weak else 10,weak)

def region(a,b):
    mask=np.zeros((220,200),bool)
    mask[a:b]=True
    return mask,.92,0

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.im=np.full((220,200,3),210,np.uint8)
        self.lines=[rim(40),rim(60,True)]
        self.masks=[region(30,70)]

    def test_duplicate_only(self):
        kept,info=validate(self.im,self.lines,self.masks)
        self.assertEqual(kept,self.lines[:1])
        self.assertEqual(info['suppressed'][0]['row'],60)
        self.im[48:53]=0
        self.assertEqual(validate(self.im,self.lines,self.masks)[0],self.lines)

    def test_distinct_masks_and_extra_mask(self):
        kept,info=validate(self.im,self.lines,[region(30,50),region(51,70),region(110,130)])
        self.assertEqual(kept,self.lines)
        self.assertEqual(len(info['matches']),2)

    def test_dark_edge_and_dim_rim(self):
        lines=[rim(40),rim(80),rim(120),rim(170,True)]
        masks=[region(y-10,y+10) for y in (40,80,120)]
        self.im[140:]=55
        self.assertEqual(validate(self.im,lines,masks)[0],lines[:3])
        self.im[140:]=0
        self.im[166:175]=80
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_fallback(self):
        for value in ([],RuntimeError('offline')):
            with patch('yolo_validation.predict',side_effect=[value]):
                self.assertEqual(check(self.im,self.lines,None)[0],self.lines)

    def test_recover_only_independent_ridge(self):
        self.im[:] = 15
        for y in (40,80,120):
            self.im[y-5:y+6]=165
        masks=[region(y-10,y+11) for y in (40,80,120)]
        lines=[rim(40),rim(120)]
        kept,info=validate(self.im,lines,masks)
        self.assertEqual([t.row for t in kept],[40,80,120])
        self.assertTrue(kept[1].uncertain)
        self.assertEqual(info['recovered'][0]['instance'],2)
        self.assertEqual(validate(self.im,lines,masks,41)[0],lines)
        self.assertEqual(validate(self.im,lines,[masks[0],masks[2]])[0],lines)
        self.im[80:121]=165
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_do_not_add_between_uncertain_anchors_or_on_partial_texture(self):
        self.im[:]=10
        self.im[76:86]=200
        masks=[region(y-10,y+11) for y in (40,80,120)]
        lines=[rim(40),rim(120,True)]
        self.assertEqual(validate(self.im,lines,masks)[0],lines)
        self.im[:,100:]=10
        lines=[rim(40),rim(120)]
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_interior_grain_and_confident_protection(self):
        self.im[:]=35
        masks=[region(y-7,y+8) for y in (20,60,100,140,180)]
        lines=[rim(y) for y in (20,60,100,140,180)]
        for t in lines:
            self.im[t.row-4:t.row+5]=170
        trial=lines[:2]+[rim(80,True)]+lines[2:]
        self.assertEqual(validate(self.im,trial,masks)[0],lines)
        trial[2]=rim(80)
        kept,info=validate(self.im,trial,masks)
        self.assertEqual(kept,trial)
        self.assertEqual(info['review'],[80])
        trial[2]=rim(80,True)
        self.im[76:85]=70
        self.assertEqual(validate(self.im,trial,masks)[0],trial)

    def test_textured_mask_between_bright_rims(self):
        masks=[region(y-12,y+13) for y in (40,110,180)]
        lines=[rim(40),rim(110,True),rim(180)]
        self.im[:]=125
        self.im[36:45]=self.im[176:185]=245
        self.im[117:122]=155
        kept,info=validate(self.im,lines,masks)
        self.assertEqual(kept,[lines[0],lines[2]])
        self.assertEqual(info['suppressed'][0]['row'],110)
        weak_top=[rim(40,True),rim(110,True),rim(180)]
        self.assertEqual(validate(self.im,weak_top,masks[1:])[0],[weak_top[0],weak_top[2]])
        strong=[rim(40),rim(110),rim(180)]
        self.assertEqual(validate(self.im,strong,masks)[0],strong)
        self.im[96:103]=self.im[116:123]=10
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_unmatched_outer_face(self):
        self.im[:]=150
        self.im[29:34]=178
        lines=[rim(40,True),rim(90),rim(140),rim(190)]
        masks=[region(y-9,y+9) for y in (90,140,190)]
        self.assertEqual(validate(self.im,lines,masks)[0],lines[1:])
        self.im[34:37]=self.im[44:49]=10
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_two_bright_omissions_and_flat_plateau(self):
        rows=[20,50,80,110,140,170,200]
        masks=[region(y-10,y+11) for y in rows]
        self.im[:]=20
        for y in rows:
            self.im[y-8:y+9]=255
        lines=[rim(y,y==50) for y in rows if y not in (80,110)]
        kept,info=validate(self.im,lines,masks)
        self.assertEqual([t.row for t in kept],rows)
        self.assertEqual(len(info['recovered']),2)
        self.im[40:150]=255
        self.assertEqual(validate(self.im,lines,masks)[0],lines)

    def test_timed_frame_gap(self):
        from live import recover_camera_step
        im=np.random.default_rng(42).integers(0,255,(540,200),dtype=np.uint8)
        shifted=np.roll(im,60,axis=0)
        start=dict(clock='camera_capture',timestamp_ms=0,id=1)
        end=dict(clock='camera_capture',timestamp_ms=200,id=7)
        args=(im,shifted,0,200,[0,10,20,30,40,50],start)
        self.assertEqual(recover_camera_step(*args,end),60)
        self.assertIsNone(recover_camera_step(*args,dict(end,id=2)))
        self.assertIsNone(recover_camera_step(im,im,*args[2:],end))

    def test_offset_rim_with_one_occluded_column(self):
        self.im[:]=5
        for y in (40,140):
            self.im[y-8:y+9]=250
        self.im[91:106,:97]=245
        self.im[73:88,103:]=245
        masks=[region(25,55),(region(65,115)[0],.74,0),region(120,155)]
        lines=[rim(40),rim(140)]
        kept,info=validate(self.im,lines,masks)
        self.assertEqual(kept[::2],lines)
        self.assertTrue(kept[1].uncertain)
        self.assertEqual(len(info['recovered']),1)
        self.im[:,103:]=5
        self.assertEqual(validate(self.im,lines,masks)[0],lines)
