"""可校准的 Dice/Tversky 算子：一头接训练，一头接验收。

语义约定
========

* 有效像素：同一物理像素 (y, x) 在重叠块中只算一份，预测与像素权取自
  公布顺序在后的块；跨块同一对象上的各有效像素都参与该对象的计量。
* 权数组在每块各自从首项读取，即块内第 local 行对应 weights[local]。
* 标注版本：pixel_rows 是版本 1；supersede 事件按物理坐标更正 owner 与
  annotation，并产生新版本。训练、验收、比较都显式指定版本；同一遮罩里
  的像素更正到另一个对象后，两个对象及全局权随像素身份一起变化。
* 软计量（训练端）：logits 经 sigmoid 得概率 p。TP=Σw·p（正类），
  FP=Σw·p（负类），FN=Σw·(1−p)（正类）。得分为 TP/(TP+α·FP+β·FN)，
  损失为 1−得分；α=β=0.5 时退化为 Dice。未知标注不进入训练值。
  train 只对请求的块输出对 logits 的伴随梯度，归一化与合并仍使用该
  对象的完整已知范围。
* 硬计量（验收端）：p ≥ threshold 记命中（等于也算）。未知像素可在对象
  的正例数范围 [lo, hi] 内补成正类或负类；算子对线性分式比值用
  Dinkelbach 迭代在合法补标上求精确保守上下界，工作内存与候选阈值数
  无关（sweep 以生成器逐个产出）。范围与当前标注不相容的对象没有校准
  资格。正在标注的像素不默认判真负。
* 阈值选择：候选中最坏漏检（上界）不超过 miss_upper 者可行；可行者取
  最坏 Tversky（下界）最高者，同分取较小阈值；不可行时记录拒绝原因。
* 双头比较：在同一对象上，每种合法补标都在同一批像素上同时评价两个头。
  所有合法补标下挑战头严格领先才确认更好（哪怕两头的分数区间各自看来
  有交叠）；存在打平或换序的合法补标时，把见证补标一并报告。补标须满足
  正例数范围，不能各取有利的不一致补标。
* 阈值注册表：发布的阈值只对当时承认的验收包有效；旧阈值可复用在先前
  承认的包上，不能据此批准新配方。report 给出真实适用的类别、版本、
  还缺的标注范围与拒绝原因。
* 返回语义：空目标且无正预测 PERFECT_EMPTY（约定 1.0）、缺类
  MISSING_CLASS、整块不可训练 UNTRAINABLE、零相似度 ZERO_SIMILARITY
  互不相同；漏检分母无真实正例时单列 NO_POSITIVES。
"""
from __future__ import annotations

import enum
import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy

import materials


# ---------------------------------------------------------------- 返回语义

class Status(enum.Enum):
    """算子返回值的不同语义，禁止互相混用。"""
    OK = "ok"                        # 正常有限值
    PERFECT_EMPTY = "perfect-empty"  # 空目标且无正预测，约定记 1.0
    ZERO_SIMILARITY = "zero"         # 分子为零而分母非零，值 0.0
    MISSING_CLASS = "missing-class"  # 缺类：类别没有任何有效像素
    UNTRAINABLE = "untrainable"      # 范围内没有已知标注（如整块不可训练）
    NO_POSITIVES = "no-positives"    # 漏检分母无真实正例，单列
    UNQUALIFIED = "unqualified"      # 正例数范围与当前标注不相容，无校准资格


@dataclass
class Score:
    """软计量或单点硬计量的结果。"""
    value: float | None
    status: Status
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    mass: float = 0.0
    detail: str = ""

    @property
    def loss(self) -> float | None:
        return None if self.value is None else 1.0 - self.value


@dataclass
class Bounds:
    """硬指标在合法补标上的保守上下界。"""
    lower: float | None
    upper: float | None
    miss_low: float | None
    miss_high: float | None
    status: Status
    lower_completion: dict | None = None   # 达成下界的补标 {owner: {(y, x): label}}
    upper_completion: dict | None = None
    miss_status: Status = Status.OK
    unqualified: tuple = ()                # 无校准资格而被排除的对象


@dataclass
class TrainResult:
    """训练端结果：各对象软计量（完整已知范围）+ 请求块的 logits 伴随。"""
    status: Status
    losses: dict                 # owner -> Score
    gradient: object             # numpy 数组；整块不可训练时为 None
    block: str


@dataclass
class CompareResult:
    """双头比较结果。verdict 取 challenger-strictly-better /
    incumbent-strictly-better / undecided。"""
    status: Status
    verdict: str
    min_diff: float | None
    max_diff: float | None
    incumbent_interval: tuple
    challenger_interval: tuple
    witness_min: dict | None     # 令差距最小的合法补标及两头得分
    witness_max: dict | None
    completions: int = 0


@dataclass
class ClassEval:
    """单个类别在一次验收中的结果。"""
    selected: float | None
    candidates: dict             # threshold -> Bounds
    reasons: list
    missing: dict                # owner -> 还缺的标注范围
    unqualified: tuple = ()


@dataclass
class Evaluation:
    version: int
    per_class: dict              # role -> ClassEval


@dataclass
class Approval:
    ok: bool
    threshold: float | None
    reason: str = ""


class Registry:
    """阈值注册表：发布记录与拒绝记录。"""

    def __init__(self):
        self.adoptions = {}      # role -> {version: threshold}
        self.rejections = {}     # role -> [(version, reasons)]

    def adopt(self, role, version, threshold):
        self.adoptions.setdefault(role, {})[version] = threshold

    def reject(self, role, version, reasons):
        self.rejections.setdefault(role, []).append((version, list(reasons)))

    def approve(self, role, package_version):
        """旧阈值可复用在先前承认的验收包，不能据此批准新配方。"""
        ads = self.adoptions.get(role)
        if ads and package_version in ads:
            return Approval(True, ads[package_version])
        if ads:
            earlier = [v for v in ads if v < package_version]
            if earlier:
                v = max(earlier)
                return Approval(False, None,
                                f"阈值 {ads[v]}(v{v}) 只对当时承认的验收包有效，"
                                f"不能批准 v{package_version} 的新配方")
            return Approval(False, None, f"类别 {role} 在 v{package_version} 无已承认的验收包")
        if role in self.rejections:
            v, reasons = self.rejections[role][-1]
            return Approval(False, None,
                            f"类别 {role} 从未发布阈值；v{v} 拒绝原因: " + "; ".join(reasons))
        return Approval(False, None, f"类别 {role} 无验收记录")


# ---------------------------------------------------------------- 基础工具

def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def tversky_index(tp, fp, fn, alpha, beta):
    """Tversky 得分；空目标约定 1.0。"""
    den = tp + alpha * fp + beta * fn
    return 1.0 if den == 0.0 else tp / den


def dice_index(tp, fp, fn):
    """Dice 是 α=β=0.5 的 Tversky。"""
    return tversky_index(tp, fp, fn, 0.5, 0.5)


def _suffix_arrays(probs, weights):
    """按概率升序排列并给出权重的后缀和（长度 n+1，末位为 0）。"""
    if not probs:
        return numpy.zeros(0), numpy.zeros(0), numpy.zeros(1)
    order = numpy.argsort(numpy.asarray(probs, dtype=float), kind="stable")
    p = numpy.asarray(probs, dtype=float)[order]
    w = numpy.asarray(weights, dtype=float)[order]
    rev = numpy.cumsum(w[::-1])
    suffix = numpy.empty(len(w) + 1)
    suffix[:-1] = rev[::-1]
    suffix[-1] = 0.0
    return p, w, suffix


@dataclass
class _Pixel:
    y: int
    x: int
    owner: str
    label: str
    prob: float
    weight: float
    block: str
    local: int

    @property
    def yx(self):
        return (self.y, self.x)


class _Soft:
    __slots__ = ("tp", "fp", "fn", "mass", "known", "unknown")

    def __init__(self):
        self.tp = self.fp = self.fn = self.mass = 0.0
        self.known = self.unknown = 0


class _HardProfile:
    """单对象的有效像素概要：已知部分排序后供阈值扫描，未知部分留作补标。

    内存为 O(有效像素)，与候选阈值数无关。
    """
    __slots__ = ("pos_p", "pos_suffix", "neg_p", "neg_suffix",
                 "unk_p", "unk_w", "unk_xy",
                 "_pos_p", "_pos_w", "_neg_p", "_neg_w")

    def __init__(self):
        self._pos_p, self._pos_w = [], []
        self._neg_p, self._neg_w = [], []
        self.unk_p, self.unk_w, self.unk_xy = [], [], []

    def add(self, pixel):
        if pixel.label == "pos":
            self._pos_p.append(pixel.prob)
            self._pos_w.append(pixel.weight)
        elif pixel.label == "neg":
            self._neg_p.append(pixel.prob)
            self._neg_w.append(pixel.weight)
        else:
            self.unk_p.append(pixel.prob)
            self.unk_w.append(pixel.weight)
            self.unk_xy.append(pixel.yx)

    def freeze(self):
        self.pos_p, _, self.pos_suffix = _suffix_arrays(self._pos_p, self._pos_w)
        self.neg_p, _, self.neg_suffix = _suffix_arrays(self._neg_p, self._neg_w)
        self.unk_p = numpy.asarray(self.unk_p, dtype=float)
        self.unk_w = numpy.asarray(self.unk_w, dtype=float)
        del self._pos_p, self._pos_w, self._neg_p, self._neg_w

    def known(self, threshold):
        """已知部分在该阈值下的 (TP, FP, FN)；p == threshold 记命中。"""
        i = numpy.searchsorted(self.pos_p, threshold, side="left")
        tp = float(self.pos_suffix[i])
        fn = float(self.pos_suffix[0]) - tp
        j = numpy.searchsorted(self.neg_p, threshold, side="left")
        fp = float(self.neg_suffix[j])
        return tp, fp, fn


# ---------------------------------------------------------------- 主类

class Capture:
    """一份采集（标注版本、块、张量、参数）上的 Dice/Tversky 算子。"""

    def __init__(self, manifest, loader):
        self.manifest = manifest
        self.loader = loader
        self.rows = [(int(y), int(x), str(o), str(a))
                     for y, x, o, a in manifest["pixel_rows"]]
        self.blocks = [(str(n), str(t), int(s), int(e))
                       for n, t, s, e in manifest["blocks"]]
        self.alpha = float(manifest["alpha"])
        self.beta = float(manifest["beta"])
        self.miss_limit = float(manifest["miss_upper"])
        self.roles = dict(manifest["role"])
        self.counts = {str(k): (int(v[0]), int(v[1]))
                       for k, v in manifest.get("unknown_positive_counts", {}).items()}
        self.pins = [(str(b), int(y), int(x), str(l))
                     for b, y, x, l in manifest.get("additional_completion", [])]
        self.heads = {str(h[0]): [str(t) for t in h[1:]]
                      for h in manifest["compare_heads"]}
        self.object_order = list(dict.fromkeys(o for _, _, o, _ in self.rows))
        self.weights = numpy.asarray(loader("weights"), dtype=float)

        for name, _tensor, start, end in self.blocks:
            if not 0 <= start < end <= len(self.rows):
                raise ValueError(f"块 {name} 行范围越界")
            if end - start > self.weights.shape[0]:
                raise ValueError(f"块 {name} 的权数组不足")
        for head, tensors in self.heads.items():
            if len(tensors) != len(self.blocks):
                raise ValueError(f"头 {head} 的张量数与块数不符")
        base = {}
        for y, x, owner, label in self.rows:
            if label not in ("pos", "neg", "unknown"):
                raise ValueError(f"未知标注 {label}")
            key = (y, x)
            if key in base and base[key] != (owner, label):
                raise ValueError(f"物理像素 {key} 的标注在块间不一致")
            base[key] = (owner, label)
        self._base = base
        for block, y, x, label in self.pins:
            if label not in ("positive", "negative"):
                raise ValueError(f"未知补标 {label}")
            if (y, x) not in base:
                raise ValueError(f"补标像素 {(y, x)} 不存在")
            if base[(y, x)][1] != "unknown":
                raise ValueError(f"补标像素 {(y, x)} 在采集时并非未知")
            if not any(n == block and any(self.rows[i][0] == y and self.rows[i][1] == x
                                          for i in range(s, e))
                       for n, _t, s, e in self.blocks):
                raise ValueError(f"补标块 {block} 不含像素 {(y, x)}")

        self.version = 1
        self._supersedes = []            # (生效版本, y, x, owner, label)
        self._effective_cache = {}
        self._soft_cache = {}
        self._hard_cache = {}
        self.registry = Registry()
        self.evaluations = {}            # version -> Evaluation

    @classmethod
    def load(cls, directory=materials.SAMPLE):
        directory = Path(directory)
        manifest = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
        return cls(manifest, lambda name: materials.read(name, directory=directory))

    @property
    def default_head(self):
        return next(iter(self.heads))

    # ---------------------------------------------------------- 标注版本

    def _state(self, version):
        if not 1 <= version <= self.version:
            raise ValueError(f"版本 {version} 不可查（当前 v{self.version}）")
        state = dict(self._base)
        for created, y, x, owner, label in self._supersedes:
            if created > version:
                break
            state[(y, x)] = (owner, label)
        return state

    def supersede(self, y, x, owner, label):
        """按物理坐标更正归属与标注，产生新版本。"""
        y, x = int(y), int(x)
        if (y, x) not in self._base:
            raise ValueError(f"supersede 目标像素 {(y, x)} 不存在")
        if owner not in self.roles:
            raise ValueError(f"supersede 目标对象 {owner} 未登记")
        if label not in ("pos", "neg", "unknown"):
            raise ValueError(f"未知标注 {label}")
        self._supersedes.append((self.version + 1, y, x, owner, label))
        self.version += 1

    # ---------------------------------------------------------- 有效像素

    def _effective(self, version, head):
        """(有效像素列表, 物理像素 -> 生效块)。重叠像素只算一份。"""
        key = (version, head)
        cached = self._effective_cache.get(key)
        if cached is None:
            state = self._state(version)
            tensors = self.heads[head]
            governing = {}
            pixels = []
            for bi in range(len(self.blocks) - 1, -1, -1):   # 公布顺序在后者优先
                name, _tensor, start, end = self.blocks[bi]
                logits = self.loader(tensors[bi])            # 逐块换入，用完即弃
                for local in range(end - start):
                    y, x, _o, _a = self.rows[start + local]
                    if (y, x) in governing:
                        continue                             # 重叠像素只算一份
                    owner, label = state[(y, x)]
                    pixels.append(_Pixel(y, x, owner, label,
                                         _sigmoid(float(logits[local])),
                                         float(self.weights[local]), name, local))
                    governing[(y, x)] = name
            pixels.sort(key=lambda p: (p.y, p.x))
            cached = (pixels, governing)
            self._effective_cache[key] = cached
        return cached

    # ---------------------------------------------------------- 软计量

    def _soft(self, version, head):
        key = (version, head)
        prof = self._soft_cache.get(key)
        if prof is None:
            pixels, _governing = self._effective(version, head)
            prof = {}
            for p in pixels:
                o = prof.setdefault(p.owner, _Soft())
                if p.label == "pos":
                    o.tp += p.weight * p.prob
                    o.fn += p.weight * (1.0 - p.prob)
                    o.mass += p.weight
                    o.known += 1
                elif p.label == "neg":
                    o.fp += p.weight * p.prob
                    o.mass += p.weight
                    o.known += 1
                else:
                    o.unknown += 1
            self._soft_cache[key] = prof
        return prof

    def _soft_score(self, owner, o):
        if o is None:
            return Score(None, Status.MISSING_CLASS, detail=f"对象 {owner} 没有有效像素")
        if o.known == 0:
            return Score(None, Status.UNTRAINABLE, detail=f"对象 {owner} 没有已知标注")
        den = o.tp + self.alpha * o.fp + self.beta * o.fn
        if den == 0.0:
            return Score(1.0, Status.PERFECT_EMPTY, mass=o.mass,
                         detail="目标确实空且无正预测")
        if o.tp == 0.0:
            return Score(0.0, Status.ZERO_SIMILARITY, 0.0, o.fp, o.fn, o.mass)
        return Score(o.tp / den, Status.OK, o.tp, o.fp, o.fn, o.mass)

    def soft_object(self, version, owner, head=None):
        """单对象的软计量；未知标注不进入。"""
        head = head or self.default_head
        return self._soft_score(owner, self._soft(version, head).get(owner))

    def soft_class(self, version, role, head=None):
        """类别对对象按有效质量构成的加权总计。"""
        head = head or self.default_head
        owners = [o for o, r in self.roles.items() if r == role]
        if not owners:
            return Score(None, Status.MISSING_CLASS, detail=f"类别 {role} 未登记")
        prof = self._soft(version, head)
        total_mass = 0.0
        total_loss = 0.0
        measurable = 0
        all_perfect = True
        for owner in owners:
            s = self._soft_score(owner, prof.get(owner))
            if s.status in (Status.OK, Status.PERFECT_EMPTY, Status.ZERO_SIMILARITY):
                total_mass += s.mass
                total_loss += s.mass * (1.0 - s.value)
                measurable += 1
                all_perfect = all_perfect and s.status == Status.PERFECT_EMPTY
        if measurable == 0:
            seen = [prof.get(o) for o in owners]
            status = Status.UNTRAINABLE if any(s is not None for s in seen) \
                else Status.MISSING_CLASS
            return Score(None, status, detail=f"类别 {role} 没有可计量的对象")
        if total_mass == 0.0:
            return Score(None, Status.UNTRAINABLE, detail=f"类别 {role} 有效质量为零")
        value = 1.0 - total_loss / total_mass
        status = Status.PERFECT_EMPTY if all_perfect else \
            (Status.ZERO_SIMILARITY if value == 0.0 else Status.OK)
        return Score(value, status, mass=total_mass)

    # ---------------------------------------------------------- 训练端

    def train(self, version, block, upstream=None, head=None):
        """soft 损失对 logits 的伴随。只输出请求块的梯度，归一化与合并仍用
        该对象的完整已知范围。upstream 按 object_order 给每个对象一个种子。"""
        head = head or self.default_head
        prof = self._soft(version, head)
        losses = {owner: self._soft_score(owner, prof.get(owner))
                  for owner in self.object_order}
        names = [b[0] for b in self.blocks]
        if block not in names:
            raise KeyError(f"块 {block} 不存在")
        bi = names.index(block)
        if upstream is None:
            upstream = numpy.ones(len(self.object_order))
        upstream = numpy.asarray(upstream, dtype=float)
        if upstream.shape != (len(self.object_order),):
            raise ValueError("上游伴随的维度与对象数不符")
        name, _tensor, start, end = self.blocks[bi]
        _pixels, governing = self._effective(version, head)
        state = self._state(version)
        logits = self.loader(self.heads[head][bi])       # 只换入请求的块
        gradient = numpy.zeros(end - start)
        index = {owner: i for i, owner in enumerate(self.object_order)}
        governed_known = 0
        for local in range(end - start):
            y, x, _o, _a = self.rows[start + local]
            if governing[(y, x)] != name:
                continue                                 # 重叠像素的影子 occurrence 无梯度
            owner, label = state[(y, x)]
            if label == "unknown":
                continue                                 # 未知部分不进入训练值
            governed_known += 1
            o = prof[owner]
            den = o.tp + self.alpha * o.fp + self.beta * o.fn
            if den == 0.0:
                continue                                 # perfect-empty：损失为常数
            p = _sigmoid(float(logits[local]))
            w = float(self.weights[local])
            if label == "pos":
                g = -w * p * (1.0 - p) * (self.alpha * o.fp + self.beta * o.fn
                                          + self.beta * o.tp) / (den * den)
            else:
                g = w * p * (1.0 - p) * self.alpha * o.tp / (den * den)
            gradient[local] = upstream[index[owner]] * g
        if governed_known == 0:
            return TrainResult(Status.UNTRAINABLE, losses, None, block)
        return TrainResult(Status.OK, losses, gradient, block)

    # ---------------------------------------------------------- 硬计量

    def _hard(self, version, head):
        key = (version, head)
        prof = self._hard_cache.get(key)
        if prof is None:
            pixels, _governing = self._effective(version, head)
            prof = {}
            for p in pixels:
                prof.setdefault(p.owner, _HardProfile()).add(p)
            for o in prof.values():
                o.freeze()
            self._hard_cache[key] = prof
        return prof

    def _range_for(self, owner, n_unknown):
        """对象的正例数范围；与当前标注不相容时返回 None（无校准资格）。"""
        lo, hi = self.counts.get(owner, (0, n_unknown))
        if lo < 0 or hi < 0 or lo > hi or lo > n_unknown:
            return None
        return lo, min(hi, n_unknown)

    def _object_options(self, profile, owner, threshold):
        """单对象在该阈值下的补标选择空间。"""
        tp, fp, fn = profile.known(threshold)
        rng = self._range_for(owner, len(profile.unk_p))
        if rng is None:
            return None
        lo, hi = rng
        choices = []
        for prob, w, xy in zip(profile.unk_p, profile.unk_w, profile.unk_xy):
            hit = prob >= threshold
            pos = (w if hit else 0.0, 0.0, 0.0 if hit else w)
            neg = (0.0, w if hit else 0.0, 0.0)
            choices.append((pos, neg, xy))
        return (tp, fp, fn), choices, lo, hi

    @staticmethod
    def _extreme(options, coeff, den_coeff, mode):
        """单对象在正例数约束下使 coeff·(T,F,N) 取极值；同值偏好分母更大者。"""
        base, choices, lo, hi = options
        deltas = []
        for i, (pos, neg, _xy) in enumerate(choices):
            od = sum(c * (p - n) for c, p, n in zip(coeff, pos, neg))
            dd = sum(c * (p - n) for c, p, n in zip(den_coeff, pos, neg))
            deltas.append((od, dd, i))
        if mode == "min":
            deltas.sort(key=lambda d: (d[0], -d[1]))
        else:
            deltas.sort(key=lambda d: (-d[0], -d[1]))
        pref_obj = [0.0]
        pref_den = [0.0]
        for od, dd, _i in deltas:
            pref_obj.append(pref_obj[-1] + od)
            pref_den.append(pref_den[-1] + dd)
        best_key = None
        best_k = lo
        for k in range(lo, hi + 1):
            key = (pref_obj[k], -pref_den[k]) if mode == "min" \
                else (-pref_obj[k], -pref_den[k])
            if best_key is None or key < best_key:
                best_key = key
                best_k = k
        chosen = {choices[i][2] for _od, _dd, i in deltas[:best_k]}
        tot = [base[0], base[1], base[2]]
        assign = {}
        for pos, neg, xy in choices:
            if xy in chosen:
                vec = pos
                assign[xy] = "pos"
            else:
                vec = neg
                assign[xy] = "neg"
            tot[0] += vec[0]
            tot[1] += vec[1]
            tot[2] += vec[2]
        return tuple(tot), assign

    def _ratio(self, objects, num, den, mode):
        """Dinkelbach 迭代求线性分式比值在联合合法补标上的精确界。"""
        lam = 1.0
        tot = (0.0, 0.0, 0.0)
        assigns = {}
        for _ in range(64):
            coeff = tuple(n - lam * d for n, d in zip(num, den))
            acc = [0.0, 0.0, 0.0]
            assigns = {}
            for owner, options in objects.items():
                t, a = self._extreme(options, coeff, den, mode)
                acc[0] += t[0]
                acc[1] += t[1]
                acc[2] += t[2]
                assigns[owner] = a
            tot = tuple(acc)
            n = sum(c * v for c, v in zip(num, tot))
            d = sum(c * v for c, v in zip(den, tot))
            if d == 0.0:
                return 1.0, tot, assigns             # 空目标约定
            new = n / d
            if abs(new - lam) <= 1e-12:
                lam = new
                break
            lam = new
        return lam, tot, assigns

    @staticmethod
    def _max_positives(objects):
        total = 0.0
        for base, choices, _lo, hi in objects.values():
            total += base[0] + base[2]
            ws = sorted((pos[0] + pos[2] for pos, _neg, _xy in choices), reverse=True)
            total += sum(ws[:hi])
        return total

    @staticmethod
    def _max_fn(objects):
        """所有合法补标下 FN 的最大值（线性，可分离）。"""
        total = 0.0
        for base, choices, _lo, hi in objects.values():
            total += base[2]
            gains = sorted((pos[2] for pos, _neg, _xy in choices), reverse=True)
            total += sum(gains[:hi])
        return total

    @staticmethod
    def _zero_forced(objects):
        """目标确实空（不可能有正例）且不可能有正预测。"""
        for base, choices, _lo, hi in objects.values():
            if any(base):
                return False
            if any(any(neg) for _pos, neg, _xy in choices):
                return False
            if hi > 0 and any(any(pos) for pos, _neg, _xy in choices):
                return False
        return True

    def _bounds_from_objects(self, objects):
        num = (1.0, 0.0, 0.0)
        den = (1.0, self.alpha, self.beta)
        lower, _tl, assign_l = self._ratio(objects, num, den, "min")
        upper, _tu, assign_u = self._ratio(objects, num, den, "max")
        if self._max_positives(objects) == 0.0:
            miss_status = Status.NO_POSITIVES        # 漏检分母无真实正例，单列
            miss_low = miss_high = None
        else:
            miss_status = Status.OK
            # 分母为零的补标不参与漏检极值；若所有补标都无 FN，上界为 0
            if self._max_fn(objects) == 0.0:
                miss_high = 0.0
            else:
                miss_high, _tm, _am = self._ratio(
                    objects, (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), "max")
            miss_low, _tn, _an = self._ratio(
                objects, (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), "min")
        status = Status.OK
        if self._zero_forced(objects):
            status = Status.PERFECT_EMPTY
        elif lower == 0.0 and upper == 0.0:
            status = Status.ZERO_SIMILARITY
        return Bounds(lower, upper, miss_low, miss_high, status,
                      assign_l, assign_u, miss_status)

    def _class_bounds(self, version, role, threshold, profiles):
        owners = [o for o, r in self.roles.items() if r == role]
        if not owners:
            return Bounds(None, None, None, None, Status.MISSING_CLASS,
                          miss_status=Status.MISSING_CLASS)
        objects = {}
        unqualified = []
        seen = False
        for owner in owners:
            profile = profiles.get(owner)
            if profile is None:
                continue
            seen = True
            options = self._object_options(profile, owner, threshold)
            if options is None:
                unqualified.append(owner)
                continue
            objects[owner] = options
        if not objects:
            status = Status.UNQUALIFIED if seen else Status.MISSING_CLASS
            return Bounds(None, None, None, None, status,
                          miss_status=status, unqualified=tuple(unqualified))
        bounds = self._bounds_from_objects(objects)
        bounds.unqualified = tuple(unqualified)
        return bounds

    def hard_class_bounds(self, version, role, threshold, head=None):
        """类别硬指标在某候选阈值下的保守上下界。"""
        head = head or self.default_head
        return self._class_bounds(version, role, float(threshold),
                                  self._hard(version, head))

    def hard_object_bounds(self, version, owner, threshold, head=None):
        """单对象硬指标在某阈值下的保守上下界。"""
        head = head or self.default_head
        profile = self._hard(version, head).get(owner)
        if profile is None:
            return Bounds(None, None, None, None, Status.MISSING_CLASS,
                          miss_status=Status.MISSING_CLASS)
        options = self._object_options(profile, owner, float(threshold))
        if options is None:
            return Bounds(None, None, None, None, Status.UNQUALIFIED,
                          miss_status=Status.UNQUALIFIED, unqualified=(owner,))
        return self._bounds_from_objects({owner: options})

    def sweep_hard_class(self, version, role, thresholds, head=None):
        """生成器：逐个产出候选阈值的类别硬指标界限。

        有效像素概要只构建一次，每个阈值的工作内存为 O(未知像素)，
        不随部件数 × 候选阈值数的乘积增长。
        """
        head = head or self.default_head
        profiles = self._hard(version, head)
        for t in thresholds:
            t = float(t)
            yield t, self._class_bounds(version, role, t, profiles)

    # ---------------------------------------------------------- 验收端

    def evaluate(self, version, thresholds=None, head=None):
        """按候选阈值验收：可行者取最坏 Tversky 最高者，同分取较小阈值。"""
        head = head or self.default_head
        if thresholds is None:
            thresholds = [float(t) for t in self.loader("thresholds")]
        profiles = self._hard(version, head)
        per_class = {}
        for role in dict.fromkeys(self.roles.values()):
            candidates = {t: b for t, b in
                          self.sweep_hard_class(version, role, thresholds, head)}
            feasible = [t for t, b in candidates.items()
                        if b.status in (Status.OK, Status.PERFECT_EMPTY,
                                        Status.ZERO_SIMILARITY)
                        and (b.miss_status == Status.NO_POSITIVES
                             or b.miss_high <= self.miss_limit)]
            if feasible:
                selected = min(feasible,
                               key=lambda t: (-candidates[t].lower, t))
                reasons = []
            else:
                selected = None
                reasons = [
                    (f"候选 {t}: 最坏漏检 {b.miss_high:.6f} 超过上限 {self.miss_limit}"
                     if b.miss_status == Status.OK
                     else f"候选 {t}: 状态 {b.status.value}")
                    for t, b in candidates.items()
                ]
            missing = {}
            unqualified = set()
            for b in candidates.values():
                unqualified.update(b.unqualified)
            for owner in (o for o, r in self.roles.items() if r == role):
                profile = profiles.get(owner)
                n = 0 if profile is None else len(profile.unk_p)
                rng = self._range_for(owner, n)
                missing[owner] = {"unknown": n, "positive_range": rng,
                                  "qualified": rng is not None}
            per_class[role] = ClassEval(selected, candidates, reasons, missing,
                                        tuple(sorted(unqualified)))
        evaluation = Evaluation(version, per_class)
        self.evaluations[version] = evaluation
        return evaluation

    def adopt(self, version):
        """发布该版本验收选出的阈值；未选出的类别记录拒绝原因。"""
        evaluation = self.evaluations.get(version)
        if evaluation is None:
            raise ValueError(f"版本 {version} 尚未验收，不能发布阈值")
        adopted = {}
        for role, ce in evaluation.per_class.items():
            if ce.selected is not None:
                self.registry.adopt(role, version, ce.selected)
                adopted[role] = ce.selected
            else:
                self.registry.reject(role, version, ce.reasons)
        return adopted

    def report(self, role, version=None, head=None):
        """复检方查询：真实适用的类别、版本、还缺的标注范围及拒绝原因。"""
        head = head or self.default_head
        version = self.version if version is None else version
        profiles = self._hard(version, head)
        missing = {}
        for owner in (o for o, r in self.roles.items() if r == role):
            profile = profiles.get(owner)
            n = 0 if profile is None else len(profile.unk_p)
            rng = self._range_for(owner, n)
            missing[owner] = {"unknown": n, "positive_range": rng,
                              "qualified": rng is not None}
        return {
            "role": role,
            "adoptions": dict(self.registry.adoptions.get(role, {})),
            "rejections": [(v, list(rs)) for v, rs in
                           self.registry.rejections.get(role, [])],
            "missing": missing,
        }

    # ---------------------------------------------------------- 双头比较

    def compare(self, version, owner, threshold, incumbent=None, challenger=None,
                budget=1 << 20):
        """同一对象上比较现用头与新头：每种合法补标同时评价两个头。"""
        names = list(self.heads)
        incumbent = incumbent or names[0]
        challenger = challenger or names[1]
        threshold = float(threshold)
        per_head = {}
        for head in (incumbent, challenger):
            pixels, _governing = self._effective(version, head)
            per_head[head] = {p.yx: p for p in pixels if p.owner == owner}
        if not per_head[incumbent]:
            return CompareResult(Status.MISSING_CLASS, "missing", None, None,
                                 (), (), None, None)
        keys = sorted(per_head[incumbent])
        if set(keys) != set(per_head[challenger]):
            raise ValueError("两个头的有效像素不一致")
        base = {h: [0.0, 0.0, 0.0] for h in (incumbent, challenger)}
        unknowns = []                                # (xy, w, hit_i, hit_c)
        for key in keys:
            label = per_head[incumbent][key].label   # 标注与头无关
            for head in (incumbent, challenger):
                p = per_head[head][key]
                hit = p.prob >= threshold
                if label == "pos":
                    base[head][0 if hit else 2] += p.weight
                elif label == "neg":
                    if hit:
                        base[head][1] += p.weight
            if label == "unknown":
                pi = per_head[incumbent][key]
                pc = per_head[challenger][key]
                unknowns.append((key, pi.weight,
                                 pi.prob >= threshold, pc.prob >= threshold))
        pins = {}
        unknown_keys = {u[0] for u in unknowns}
        for _block, y, x, label in self.pins:
            if (y, x) in unknown_keys:
                pins[(y, x)] = "pos" if label == "positive" else "neg"
        pinned_pos = 0
        remaining = []
        for xy, w, hi_i, hi_c in unknowns:
            label = pins.get(xy)
            if label is None:
                remaining.append((xy, w, hi_i, hi_c))
                continue
            if label == "pos":
                pinned_pos += 1
            for head, hit in ((incumbent, hi_i), (challenger, hi_c)):
                if label == "pos":
                    base[head][0 if hit else 2] += w
                elif hit:
                    base[head][1] += w
        rng = self._range_for(owner, len(unknowns))
        if rng is None:
            return CompareResult(Status.UNQUALIFIED, "unqualified", None, None,
                                 (), (), None, None)
        lo, hi = rng
        klo = max(lo - pinned_pos, 0)
        khi = min(hi - pinned_pos, len(remaining))
        if klo > khi:
            return CompareResult(Status.UNQUALIFIED, "unqualified", None, None,
                                 (), (), None, None)
        total = sum(math.comb(len(remaining), k) for k in range(klo, khi + 1))
        if total > budget:
            raise RuntimeError(f"合法补标数 {total} 超出预算 {budget}")
        min_diff = math.inf
        max_diff = -math.inf
        witness_min = witness_max = None
        interval = {incumbent: [math.inf, -math.inf],
                    challenger: [math.inf, -math.inf]}
        for k in range(klo, khi + 1):
            for combo in combinations(range(len(remaining)), k):
                chosen = set(combo)
                tot = {h: list(base[h]) for h in (incumbent, challenger)}
                completion = dict(pins)
                for i, (xy, w, hi_i, hi_c) in enumerate(remaining):
                    positive = i in chosen
                    completion[xy] = "pos" if positive else "neg"
                    for head, hit in ((incumbent, hi_i), (challenger, hi_c)):
                        if positive:
                            tot[head][0 if hit else 2] += w
                        elif hit:
                            tot[head][1] += w
                si = tversky_index(*tot[incumbent], self.alpha, self.beta)
                sc = tversky_index(*tot[challenger], self.alpha, self.beta)
                diff = sc - si
                for head, s in ((incumbent, si), (challenger, sc)):
                    interval[head][0] = min(interval[head][0], s)
                    interval[head][1] = max(interval[head][1], s)
                if diff < min_diff:
                    min_diff = diff
                    witness_min = {"completion": completion,
                                   incumbent: si, challenger: sc}
                if diff > max_diff:
                    max_diff = diff
                    witness_max = {"completion": completion,
                                   incumbent: si, challenger: sc}
        tol = 1e-9
        if min_diff > tol:
            verdict = "challenger-strictly-better"
        elif max_diff < -tol:
            verdict = "incumbent-strictly-better"
        else:
            verdict = "undecided"
        return CompareResult(Status.OK, verdict, min_diff, max_diff,
                             tuple(interval[incumbent]), tuple(interval[challenger]),
                             witness_min, witness_max, total)

    # ---------------------------------------------------------- 事件回放

    def check_capture(self):
        """核对已知物理像素数与 active_samples 一致。"""
        known = {key for key, (_o, label) in self._base.items() if label != "unknown"}
        expected = self.manifest.get("active_samples")
        if expected is not None and len(known) != expected:
            raise ValueError(f"已知物理像素 {len(known)} 与 active_samples {expected} 不符")
        return True

    def replay(self):
        """按到达顺序回放事件流。"""
        log = []
        for event in self.manifest.get("events", []):
            kind = event[0]
            if kind == "supersede":
                _k, (y, x), owner, label = event
                self.supersede(y, x, owner, label)
                log.append((kind, self.version))
                continue
            _k, version, *rest = event
            if version != self.version:
                raise ValueError(f"事件 {event} 的版本与当前 v{self.version} 不符")
            if kind == "evaluate":
                result = self.evaluate(version)
            elif kind == "compare":
                result = self.compare(version, rest[0], rest[1])
            elif kind == "train":
                upstream = self.loader("grad") \
                    if "grad" in self.manifest.get("tensors", []) else None
                result = self.train(version, rest[0], upstream=upstream)
            elif kind == "adopt":
                result = self.adopt(version)
            else:
                raise ValueError(f"未知事件 {kind}")
            log.append((kind, result))
        return log


def main():
    capture = Capture.load()
    capture.check_capture()
    for kind, result in capture.replay():
        if kind == "supersede":
            print(f"supersede -> 标注版本 v{result}")
        elif kind == "evaluate":
            for role, ce in result.per_class.items():
                if ce.selected is not None:
                    print(f"evaluate v{result.version} {role}: 采用阈值 {ce.selected}")
                else:
                    print(f"evaluate v{result.version} {role}: 拒绝")
                    for reason in ce.reasons:
                        print(f"    {reason}")
        elif kind == "compare":
            print(f"compare: {result.verdict} "
                  f"min_diff={result.min_diff:.6f} max_diff={result.max_diff:.6f} "
                  f"({result.completions} 种合法补标)")
        elif kind == "train":
            grad = None if result.gradient is None else numpy.round(result.gradient, 6)
            print(f"train {result.block}: {result.status.value} gradient={grad}")
        elif kind == "adopt":
            print(f"adopt: {result}")


if __name__ == "__main__":
    main()
