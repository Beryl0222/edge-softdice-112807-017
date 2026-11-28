"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(events["pixel_rows"][1][:2] == events["pixel_rows"][5][:2])
        self.assertTrue(any(r[-1]=="unknown" for r in events["pixel_rows"]))
        self.assertTrue(all(r[-1]=="neg" for r in events["pixel_rows"] if r[-2]=="R"))
