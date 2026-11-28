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
