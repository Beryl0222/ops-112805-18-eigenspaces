"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        a = {(i,j): v for i,j,v in d["components"]}
        self.assertEqual(a[0,0]/d["mass"][0], a[1,1]/d["mass"][1])
        self.assertLess(a[1,2], d["limits"]["separation"])
        self.assertLess(d["requests"][0]["max_dim"], d["requests"][1]["max_dim"])
        self.assertEqual(np.shape(d["probe_vectors"]), np.shape(d["projector_upstream"]))
