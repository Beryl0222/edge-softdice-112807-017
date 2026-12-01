# 分割目标的可校准 Dice 归约与跨块梯度

pixel_rows 记录全局 y、x、owner 和 annotation，annotation 取 pos、neg、unknown。owner 更正按 supersede 的物理坐标，不按数组位置。重叠块的预测采用公布顺序在后的块，使用该块的像素权。权数组在每块各自从首项读取。compare 记录标注版本、物理对象和两个预测头共用的阈值。预测头和各块的张量由 compare_heads 指定。

logits 经 sigmoid 得到概率，硬概率等于 threshold 时算命中。Tversky 分数为 TP/(TP+alpha*FP+beta*FN)，alpha 和 beta 分别是假正与假负的倍数。soft 的 TP 求正类位置概率，FP 为负类位置概率，FN 为正类位置的 1−概率。目标确实空且无正预测记 perfect-empty，仍可作为闭合类别的独立计量。漏检分母只计算真实正例，无正例单列。每对象拥有独立的软计量，类别可对对象按有效质量构成加权总计，权与像素身份一起变化。

硬指标允许未知像素在对象的正例数范围内补成正类或负类。unknown_positive_counts 统计去除重叠后的物理像素个数。若范围与当前标注不相容，该对象没有校准资格。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

# diceops：接训练与验收的 Dice/Tversky 算子

diceops 在一份采集（清单 + 张量加载器）上提供两组能力，共享同一份有效像素视图：重叠块按物理坐标去重，预测与像素权取自公布顺序在后的块，跨块同一对象上的各有效像素都参与计量。

**训练端（soft）**：logits 经 sigmoid 得概率，TP=Σw·p（正类）、FP=Σw·p（负类）、FN=Σw·(1−p)，得分 TP/(TP+α·FP+β·FN)，损失 1−得分，α=β=0.5 即 Dice。未知标注不进入训练值。`train(version, block, upstream)` 只对请求的块输出对 logits 的伴随梯度（upstream 按对象首次出现顺序给每个对象一个种子，样例中即 grad 张量），归一化与合并仍用该对象的完整已知范围；被遮蔽的重叠 occurrence 与未知行梯度为零，整块无已知标注时返回 untrainable 且梯度为 None。类别可对对象按有效质量构成加权总计（`soft_class`），权与像素身份一起变化。

**验收端（hard）**：p ≥ threshold 记命中（等于也算）。未知像素可在对象的 unknown_positive_counts 范围内补成正类或负类（统计去除重叠后的物理像素），算子用 Dinkelbach 迭代在联合合法补标上求 Tversky 与漏检的精确保守上下界，不默认判真负；范围与当前标注不相容的对象没有校准资格。`evaluate` 在每个类别内选最坏漏检不超过 miss_upper 的候选中最坏 Tversky 最高者，同分取较小阈值，不可行时记录拒绝原因。漏检分母只计真实正例，无正例单列 no-positives。

**双头比较（compare）**：同一对象上，additional_completion 钉死的补标与剩余合法补标都在同一批像素上同时评价两个头。所有合法补标下挑战头严格领先才确认更好，即使两头各自的分数区间有交叠；存在打平或换序的合法补标时返回 undecided 并附见证补标。补标必须满足正例数范围，不能各取有利的不一致补标。

**注册表（registry）**：`adopt` 发布该版本验收选出的阈值，未选出的类别记录拒绝原因。旧阈值可复用在先前承认的验收包（`approve(role, version)` 精确匹配版本），不能据此批准新配方。`report(role)` 供复检方查询真实适用的类别、版本、还缺的标注范围及拒绝原因。

**返回语义**：空目标且无正预测 perfect-empty（约定 1.0）、缺类 missing-class、整块不可训练 untrainable、零相似度 zero 互不相同；均承载在 Score/Bounds 的 status 字段上。

**内存约定**：有效像素概要每（版本, 头）只构建一次，为 O(有效像素)；`sweep_hard_class` 以生成器逐个产出候选阈值的界限，每个阈值的工作内存为 O(未知像素)，不随部件数 × 候选阈值数的乘积增长；块张量逐块换入、用完即弃。

```sh
python3 -m diceops     # 回放样例事件流：验收、双头比较、训练、归属更正、发布
```
