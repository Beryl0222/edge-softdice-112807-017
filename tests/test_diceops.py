"""Dice/Tversky 算子的语义测试。"""
import math
import types
import unittest

import numpy

import diceops
from diceops import Capture, Status


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def make_capture(*, rows, blocks, tensors, roles, alpha=0.7, beta=0.3,
                 miss_upper=0.21, counts=None, pins=None, heads=None,
                 events=None, active_samples=None):
    """用内存中的清单与张量构造一份合成采集。"""
    if heads is None:
        heads = [["incumbent"] + [b[1] for b in blocks]]
    manifest = {
        "pixel_rows": [list(r) for r in rows],
        "blocks": [list(b) for b in blocks],
        "alpha": alpha,
        "beta": beta,
        "miss_upper": miss_upper,
        "role": dict(roles),
        "compare_heads": heads,
        "unknown_positive_counts": counts or {},
        "additional_completion": pins or [],
        "events": events or [],
    }
    if active_samples is not None:
        manifest["active_samples"] = active_samples
    return Capture(manifest, lambda name: numpy.asarray(tensors[name], dtype=float))


class SampleCaptureTest(unittest.TestCase):
    """样例采集上的端到端语义。"""

    @classmethod
    def setUpClass(cls):
        cls.capture = Capture.load()

    def test_effective_pixels_dedup_overlap(self):
        # 重叠像素 (0,2) 只算一份，取公布顺序在后的 right 块及其像素权
        pixels, governing = self.capture._effective(1, "incumbent")
        self.assertEqual(len(pixels), 9)
        by_xy = {p.yx: p for p in pixels}
        self.assertEqual(governing[(0, 2)], "right")
        self.assertAlmostEqual(by_xy[(0, 2)].prob, sigmoid(-1.5))
        self.assertAlmostEqual(by_xy[(0, 2)].weight, 3.0)   # weights 从首项读
        # 跨块同一对象上的各有效像素都参与
        self.assertEqual(sum(1 for p in pixels if p.owner == "Q"), 4)

    def test_soft_object_values(self):
        p = self.capture.soft_object(1, "P")
        self.assertEqual(p.status, Status.OK)
        self.assertAlmostEqual(p.tp, 1.5)
        self.assertAlmostEqual(p.fp, sigmoid(0.8))
        self.assertAlmostEqual(p.fn, 1.5)
        self.assertAlmostEqual(p.value, 1.5 / (1.5 + 0.7 * sigmoid(0.8) + 0.45))
        q = self.capture.soft_object(1, "Q")
        self.assertAlmostEqual(q.tp, 4 * sigmoid(12) + 4 * sigmoid(-4))
        self.assertAlmostEqual(q.fn, 4 * (1 - sigmoid(12)) + 4 * (1 - sigmoid(-4)))

    def test_soft_status_semantics(self):
        # 零相似度：R 无正例但有假正
        r = self.capture.soft_object(1, "R")
        self.assertEqual(r.status, Status.ZERO_SIMILARITY)
        self.assertEqual(r.value, 0.0)
        # 缺类
        ghost = self.capture.soft_object(1, "ghost")
        self.assertEqual(ghost.status, Status.MISSING_CLASS)
        self.assertIsNone(ghost.value)
        self.assertEqual(self.capture.soft_class(1, "ghost").status,
                         Status.MISSING_CLASS)

    def test_soft_class_weighted_total(self):
        rim = self.capture.soft_class(1, "rim")
        lp = 1 - 1.5 / (1.5 + 0.7 * sigmoid(0.8) + 0.45)
        tq = 4 * sigmoid(12) + 4 * sigmoid(-4)
        fq = 4 * (1 - sigmoid(12)) + 4 * (1 - sigmoid(-4))
        lq = 1 - tq / (tq + 0.3 * fq)
        self.assertAlmostEqual(rim.value, 1 - (4 * lp + 8 * lq) / 12)
        self.assertAlmostEqual(rim.mass, 12.0)

    def test_train_gradient_matches_finite_difference(self):
        upstream = numpy.asarray(self.capture.loader("grad"), dtype=float)

        def total_loss(logits_a):
            tensors = {"logits_a": logits_a, "logits_b": [-1.5, 0, 9, -4, 0.3],
                       "weights": [3, 2, 1, 4, 0.25]}
            cap = make_capture(
                rows=self.capture.manifest["pixel_rows"],
                blocks=self.capture.manifest["blocks"],
                tensors=tensors, roles=self.capture.roles,
                counts=self.capture.manifest["unknown_positive_counts"])
            prof = cap._soft(1, "incumbent")
            return sum(upstream[i] * (1 - cap._soft_score(o, prof.get(o)).value)
                       for i, o in enumerate(cap.object_order))

        result = self.capture.train(1, "left", upstream=upstream)
        self.assertEqual(result.status, Status.OK)
        base = [0, 1.3, 0.8, 12, 0.24]
        eps = 1e-6
        for i in (0, 2, 3):          # 已知且生效的行
            plus = list(base); plus[i] += eps
            minus = list(base); minus[i] -= eps
            fd = (total_loss(plus) - total_loss(minus)) / (2 * eps)
            self.assertAlmostEqual(result.gradient[i], fd, places=6)

    def test_train_shadowed_and_unknown_rows_have_zero_gradient(self):
        result = self.capture.train(1, "left")
        # (0,2) 在 left 中的 occurrence 被 right 遮蔽且无标注
        self.assertEqual(result.gradient[1], 0.0)
        # R 的 T=0，Tversky 在该处平坦，负类行梯度为零
        self.assertEqual(result.gradient[4], 0.0)

    def test_train_partial_block_uses_full_object_range(self):
        # v2：只请求 right 的梯度，但 Q 的归一化用其完整已知范围
        cap = Capture.load()
        cap.supersede(1, 0, "P", "pos")
        upstream = numpy.asarray(cap.loader("grad"), dtype=float)
        result = cap.train(2, "right", upstream=upstream)
        self.assertEqual(result.status, Status.OK)
        q = result.losses["Q"]
        self.assertAlmostEqual(q.tp, 4 * sigmoid(-4))       # (1,0) 已归属 P
        self.assertAlmostEqual(q.fn, 4 * (1 - sigmoid(-4)))
        self.assertEqual(result.gradient.shape, (5,))
        self.assertEqual(result.gradient[0], 0.0)           # 未知行
        self.assertNotEqual(result.gradient[3], 0.0)        # Q 的正例行
        self.assertEqual(result.gradient[4], 0.0)           # R 平坦
        p = cap.soft_object(2, "P")
        self.assertAlmostEqual(p.mass, 8.0)                 # 归属更正后质量随像素走

    def test_hard_bounds_with_count_ranges(self):
        # rim v1 @0.5：四种合法补标的精确界（手工核算）
        b = self.capture.hard_class_bounds(1, "rim", 0.5)
        self.assertEqual(b.status, Status.OK)
        self.assertAlmostEqual(b.lower, 8 / 12.2)           # P 补正、Q 的 (1,5) 补正
        self.assertAlmostEqual(b.upper, 9 / 11.6)
        self.assertAlmostEqual(b.miss_high, 7 / 15)
        self.assertEqual(b.miss_status, Status.OK)
        # 达成下界的补标满足正例数范围
        self.assertEqual(b.lower_completion["P"], {(0, 2): "pos"})
        self.assertEqual(sum(1 for v in b.lower_completion["Q"].values()
                             if v == "pos"), 1)
        # 正在标注的像素不默认判真负：全补负的点估计 7/11 不是合法下界
        self.assertNotAlmostEqual(b.lower, 7 / 11)
        self.assertLess(b.lower, b.upper)

    def test_perfect_empty_and_zero_similarity(self):
        # seal 是闭合空类别：0.6 以上无正预测记 perfect-empty
        b = self.capture.hard_class_bounds(1, "seal", 0.6)
        self.assertEqual(b.status, Status.PERFECT_EMPTY)
        self.assertEqual(b.lower, 1.0)
        self.assertEqual(b.upper, 1.0)
        self.assertEqual(b.miss_status, Status.NO_POSITIVES)  # 无正例单列
        # 0.5 时有假正，是零相似度而不是 perfect-empty
        b = self.capture.hard_class_bounds(1, "seal", 0.5)
        self.assertEqual(b.status, Status.ZERO_SIMILARITY)
        self.assertEqual(b.lower, 0.0)
        # 缺类
        b = self.capture.hard_class_bounds(1, "ghost", 0.5)
        self.assertEqual(b.status, Status.MISSING_CLASS)

    def test_threshold_hit_includes_equality(self):
        # p == threshold 记命中：(0,1) 的 p=0.5 在 0.5 处算 TP
        b = self.capture.hard_object_bounds(1, "P", 0.5)
        self.assertAlmostEqual(b.upper, 3 / 3.7)            # (0,2) 补负时
        self.assertAlmostEqual(b.lower, 3 / (3.7 + 0.9))    # (0,2) 补正时 FN+3

    def test_evaluate_selects_and_rejects(self):
        ev = self.capture.evaluate(1)
        rim = ev.per_class["rim"]
        self.assertIsNone(rim.selected)                     # 全部候选最坏漏检超限
        self.assertTrue(any("漏检" in r for r in rim.reasons))
        seal = ev.per_class["seal"]
        self.assertEqual(seal.selected, 0.6)                # 0.6 与 0.9 同分取较小
        self.assertEqual(seal.candidates[0.6].status, Status.PERFECT_EMPTY)

    def test_compare_shared_completion(self):
        r = self.capture.compare(1, "P", 0.5)
        self.assertEqual(r.status, Status.OK)
        self.assertEqual(r.completions, 1)                  # 补标已被钉死
        self.assertEqual(r.verdict, "challenger-strictly-better")
        self.assertAlmostEqual(r.min_diff, 1.0 - 3 / 3.7)
        self.assertAlmostEqual(r.witness_min["incumbent"], 3 / 3.7)
        self.assertAlmostEqual(r.witness_min["probe"], 1.0)

    def test_replay_and_registry(self):
        cap = Capture.load()
        log = cap.replay()
        kinds = [k for k, _ in log]
        self.assertEqual(kinds, ["evaluate", "compare", "train", "supersede",
                                 "evaluate", "compare", "adopt", "train"])
        # 旧阈值可复用在先前承认的验收包
        self.assertTrue(cap.registry.approve("seal", 2).ok)
        self.assertEqual(cap.registry.approve("seal", 2).threshold, 0.6)
        # 不能据此批准新配方
        stale = cap.registry.approve("seal", 3)
        self.assertFalse(stale.ok)
        self.assertIn("新配方", stale.reason)
        # 未发布的类别给出拒绝原因
        rim = cap.registry.approve("rim", 2)
        self.assertFalse(rim.ok)
        self.assertIn("漏检", rim.reason)

    def test_report_missing_ranges(self):
        cap = Capture.load()
        cap.replay()
        report = cap.report("rim")
        self.assertEqual(report["adoptions"], {})
        self.assertEqual(report["missing"]["P"]["unknown"], 1)
        self.assertEqual(report["missing"]["P"]["positive_range"], (0, 1))
        self.assertEqual(report["missing"]["Q"]["positive_range"], (1, 1))
        self.assertTrue(report["rejections"])
        seal = cap.report("seal")
        self.assertEqual(seal["adoptions"], {2: 0.6})       # 真实适用的类别与版本
        self.assertEqual(seal["missing"]["R"]["unknown"], 0)

    def test_sweep_is_streaming(self):
        gen = self.capture.sweep_hard_class(1, "rim", [0.31, 0.5, 0.6, 0.9])
        self.assertIsInstance(gen, types.GeneratorType)
        swept = dict(gen)
        for t, b in swept.items():
            direct = self.capture.hard_class_bounds(1, "rim", t)
            self.assertAlmostEqual(b.lower, direct.lower)
            self.assertAlmostEqual(b.upper, direct.upper)

    def test_check_capture(self):
        self.assertTrue(self.capture.check_capture())

    def test_version_guard(self):
        with self.assertRaises(ValueError):
            self.capture.soft_object(99, "P")


class SyntheticSemanticsTest(unittest.TestCase):
    """合成采集上的专项语义。"""

    def test_untrainable_block(self):
        cap = make_capture(
            rows=[[0, 0, "P", "unknown"], [0, 1, "P", "unknown"]],
            blocks=[["only", "logits", 0, 2]],
            tensors={"logits": [1.0, 2.0], "weights": [1.0, 1.0]},
            roles={"P": "rim"})
        result = cap.train(1, "only")
        self.assertEqual(result.status, Status.UNTRAINABLE)  # 整块不可训练
        self.assertIsNone(result.gradient)
        self.assertEqual(result.losses["P"].status, Status.UNTRAINABLE)

    def test_unqualified_object_excluded(self):
        # 正例数范围与当前标注不相容：只有 1 个未知像素却要至少 2 个正例
        cap = make_capture(
            rows=[[0, 0, "P", "pos"], [0, 1, "P", "unknown"],
                  [1, 0, "Q", "neg"]],
            blocks=[["only", "logits", 0, 3]],
            tensors={"logits": [2.0, -1.0, -2.0], "weights": [1.0, 1.0, 1.0]},
            roles={"P": "rim", "Q": "seal"},
            counts={"P": [2, 3], "Q": [0, 0]})
        b = cap.hard_object_bounds(1, "P", 0.5)
        self.assertEqual(b.status, Status.UNQUALIFIED)
        ev = cap.evaluate(1, thresholds=[0.5])
        self.assertEqual(ev.per_class["rim"].unqualified, ("P",))
        self.assertFalse(ev.per_class["rim"].missing["P"]["qualified"])
        # Q 仍有校准资格并参与计量
        self.assertIsNotNone(ev.per_class["seal"].selected)

    def test_compare_intervals_overlap_but_strict(self):
        # 两头区间有交叠，但所有合法补标下挑战头严格领先
        cap = make_capture(
            rows=[[0, 0, "X", "pos"], [0, 1, "X", "neg"], [0, 2, "X", "unknown"]],
            blocks=[["only", "inc", 0, 3]],
            tensors={"inc": [4.0, 4.0, 4.0], "chal": [4.0, -4.0, 4.0],
                     "weights": [1.0, 1.0, 1.0]},
            roles={"X": "rim"}, counts={"X": [0, 1]},
            heads=[["incumbent", "inc"], ["probe", "chal"]])
        r = cap.compare(1, "X", 0.5)
        self.assertEqual(r.verdict, "challenger-strictly-better")
        # 区间确实交叠：[0.4167, 0.7407] 与 [0.5882, 1.0]
        self.assertLess(r.incumbent_interval[0], r.challenger_interval[1])
        self.assertGreater(r.incumbent_interval[1], r.challenger_interval[0])
        self.assertGreater(r.min_diff, 0.0)

    def test_compare_reversal_possible(self):
        # 存在合法补标让两头换序，复检方需要看到见证
        cap = make_capture(
            rows=[[0, 0, "X", "pos"], [0, 1, "X", "unknown"]],
            blocks=[["only", "inc", 0, 2]],
            tensors={"inc": [4.0, 4.0], "chal": [4.0, -4.0],
                     "weights": [1.0, 1.0]},
            roles={"X": "rim"}, counts={"X": [0, 1]},
            heads=[["incumbent", "inc"], ["probe", "chal"]])
        r = cap.compare(1, "X", 0.5)
        self.assertEqual(r.verdict, "undecided")
        self.assertLess(r.min_diff, 0.0)                    # 换序的补标存在
        self.assertGreater(r.max_diff, 0.0)
        self.assertEqual(r.witness_min["completion"], {(0, 1): "pos"})
        self.assertEqual(r.witness_max["completion"], {(0, 1): "neg"})

    def test_compare_respects_count_range(self):
        # 两个未知像素恰需一个正例：只有两种合法补标
        cap = make_capture(
            rows=[[0, 0, "X", "unknown"], [0, 1, "X", "unknown"]],
            blocks=[["only", "inc", 0, 2]],
            tensors={"inc": [4.0, -4.0], "chal": [-4.0, 4.0],
                     "weights": [1.0, 1.0]},
            roles={"X": "rim"}, counts={"X": [1, 1]},
            heads=[["incumbent", "inc"], ["probe", "chal"]])
        r = cap.compare(1, "X", 0.5)
        self.assertEqual(r.completions, 2)
        # 两种补标下两头各胜一次
        self.assertEqual(r.verdict, "undecided")

    def test_compare_pins_contradicting_counts(self):
        # 钉死的补标与正例数范围矛盾：没有合法补标
        cap = make_capture(
            rows=[[0, 0, "X", "unknown"]],
            blocks=[["only", "inc", 0, 1]],
            tensors={"inc": [4.0], "chal": [-4.0], "weights": [1.0]},
            roles={"X": "rim"}, counts={"X": [0, 0]},
            pins=[["only", 0, 0, "positive"]],
            heads=[["incumbent", "inc"], ["probe", "chal"]])
        r = cap.compare(1, "X", 0.5)
        self.assertEqual(r.status, Status.UNQUALIFIED)

    def test_dice_is_tversky_half(self):
        self.assertAlmostEqual(diceops.dice_index(2, 1, 1), 4 / 6)
        self.assertAlmostEqual(diceops.tversky_index(2, 1, 1, 0.5, 0.5), 4 / 6)

    def test_supersede_moves_mass_between_objects(self):
        cap = make_capture(
            rows=[[0, 0, "A", "pos"], [0, 1, "B", "pos"]],
            blocks=[["only", "inc", 0, 2]],
            tensors={"inc": [4.0, 4.0], "weights": [2.0, 3.0]},
            roles={"A": "rim", "B": "rim"})
        self.assertAlmostEqual(cap.soft_object(1, "A").mass, 2.0)
        cap.supersede(0, 1, "A", "pos")
        # 更正后两个对象的质量一起改变，类别总质量不变
        self.assertAlmostEqual(cap.soft_object(2, "A").mass, 5.0)
        self.assertEqual(cap.soft_object(2, "B").status, Status.MISSING_CLASS)
        self.assertAlmostEqual(cap.soft_class(2, "rim").mass, 5.0)

    def test_event_version_mismatch_rejected(self):
        cap = make_capture(
            rows=[[0, 0, "A", "pos"]],
            blocks=[["only", "inc", 0, 1]],
            tensors={"inc": [4.0], "weights": [1.0]},
            roles={"A": "rim"},
            events=[["evaluate", 2]])
        with self.assertRaises(ValueError):
            cap.replay()


class RandomizedCrossCheckTest(unittest.TestCase):
    """随机小采集上，用暴力枚举交叉验证上下界引擎。"""

    def test_bounds_match_brute_force(self):
        rng = numpy.random.default_rng(20261201)
        for trial in range(30):
            n_obj = int(rng.integers(1, 4))
            rows, counts = [], {}
            logits, weights = [], []
            for oi in range(n_obj):
                owner = f"O{oi}"
                n_unk = int(rng.integers(0, 4))
                counts[owner] = [int(rng.integers(0, n_unk + 1)),
                                 n_unk]
                for _ in range(int(rng.integers(0, 4))):
                    rows.append([oi, len(rows), owner,
                                 str(rng.choice(["pos", "neg"]))])
                    logits.append(float(rng.normal()))
                    weights.append(float(rng.uniform(0.5, 3)))
                for _ in range(n_unk):
                    rows.append([oi, len(rows), owner, "unknown"])
                    logits.append(float(rng.normal()))
                    weights.append(float(rng.uniform(0.5, 3)))
            if not rows:
                continue
            cap = make_capture(
                rows=rows, blocks=[["only", "inc", 0, len(rows)]],
                tensors={"inc": logits, "weights": weights},
                roles={f"O{i}": "rim" for i in range(n_obj)},
                counts=counts)
            for t in (0.3, 0.5, 0.8):
                b = cap.hard_class_bounds(1, "rim", t)
                # 暴力枚举所有合法补标
                pixels, _ = cap._effective(1, "incumbent")
                per_object = {}
                for p in pixels:
                    per_object.setdefault(p.owner, []).append(p)
                import itertools
                best_lo, best_hi = math.inf, -math.inf
                worst_miss = -math.inf
                options = []
                for owner, ps in per_object.items():
                    lo, hi = cap._range_for(owner, sum(
                        1 for p in ps if p.label == "unknown"))
                    options.append((ps, lo, hi))
                for draws in itertools.product(
                        *[range(lo, hi + 1) for _ps, lo, hi in options]):
                    pools = []
                    for (ps, _lo, _hi), k in zip(options, draws):
                        unks = [p for p in ps if p.label == "unknown"]
                        pools.append([{id(u) for u in c}
                                      for c in itertools.combinations(unks, k)]
                                     or [set()])
                    for chosen in itertools.product(*pools):
                        tp = fp = fn = 0.0
                        for (ps, _l, _h), ch in zip(options, chosen):
                            for p in ps:
                                label = p.label
                                if label == "unknown":
                                    label = "pos" if id(p) in ch else "neg"
                                hit = p.prob >= t
                                if label == "pos":
                                    tp += p.weight if hit else 0.0
                                    fn += 0.0 if hit else p.weight
                                elif hit:
                                    fp += p.weight
                        score = diceops.tversky_index(tp, fp, fn, 0.7, 0.3)
                        best_lo = min(best_lo, score)
                        best_hi = max(best_hi, score)
                        if tp + fn > 0:
                            worst_miss = max(worst_miss, fn / (tp + fn))
                self.assertAlmostEqual(b.lower, best_lo, places=9, msg=f"trial {trial} t={t}")
                self.assertAlmostEqual(b.upper, best_hi, places=9, msg=f"trial {trial} t={t}")
                if worst_miss >= 0:
                    self.assertAlmostEqual(b.miss_high, worst_miss, places=9,
                                           msg=f"trial {trial} t={t}")
                else:
                    self.assertEqual(b.miss_status, Status.NO_POSITIVES)


if __name__ == "__main__":
    unittest.main()
