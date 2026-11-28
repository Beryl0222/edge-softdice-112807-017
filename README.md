# 分割目标的可校准 Dice 归约与跨块梯度

pixel_rows 记录全局 y、x、owner 和 annotation，annotation 取 pos、neg、unknown。owner 更正按 supersede 的物理坐标，不按数组位置。logits 经 sigmoid 得到软值，Tversky 分数为 TP/(TP+alpha*FP+beta*FN)。soft 的 TP 求正类位置概率，FP 为负类位置概率，FN 为正类位置的 1−概率。硬概率等于 threshold 时算命中。目标确实空且无正预测记 perfect-empty，仍可作为闭合类别的独立计量。硬指标未决边界允许该对象内的未知像素在正负类自由完成。漏检分母只计算真实正例，无正例单列。 同一逻辑坐标的重叠块预测取生产端公布顺序在后的块，保留该块的像素权；权数组在各块各自从首项读取。alpha、beta 给的是假正和假负倍数。  每对象拥有独立的软计量，类别可对对象按有效质量构成加权总计，权与像素身份一起变化。漏检率上界和硬 Tversky 下界分别可查。  unknown_positive_counts 按物理对象约束其尚未标注像素中的正例个数，不按面积加权。评价两预测头时对同一坐标使用同一个补标。若范围与当前上下文不相容，拒绝该对象的校准资格。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
