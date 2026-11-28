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

    def test_comparison_request_matches_capture_layout(self):
        capture = manifest()
        compared = [event for event in capture["events"] if event[0] == "compare"]
        for _, _, owner, threshold in compared:
            self.assertIn(owner, capture["role"])
            self.assertIn(threshold, read("thresholds"))
        for _, *names in capture["compare_heads"]:
            self.assertEqual(len(names), len(capture["blocks"]))
            for name, (_, _, start, end) in zip(names, capture["blocks"], strict=True):
                self.assertEqual(read(name).shape, (end - start,))
