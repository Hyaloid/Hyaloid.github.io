---
layout: post
title: FlashAttention V1
subtitle: 从 Online Softmax 到 FlashAttention
tags: [MLSys, Attention, GPU]
categories: [Machine Learning, Paper]
comments: true
author: Hyaloid
---

FlashAttention 的目标是**加速 Attention 计算并减少显存占用**。它的核心思想是减少对 HBM 的读写次数：把 Q、K、V 切分成小块放进 SRAM，在片上完成计算。

## 动机与难点

标准 Attention 计算 $$O = softmax(QK^T)V$$ 时，会把中间结果 $$S = QK^T$$ 和 $$P = softmax(S)$$ 完整写回 HBM，再读出来参与下一步计算。随着 context 变长，S 和 P 的大小以 $$N^2$$ 增长，既占显存，又带来大量访存 IO。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 450" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="standard attention vs flashattention HBM traffic" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa1hbm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa1hbm" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">标准 Attention：3 个 kernel，S 和 P 写回 HBM 再读出</text><rect x="80.0" y="44.0" width="140.0" height="50.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="150.0" y="60.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">kernel 1</text><text x="150.0" y="79.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">S = QKᵀ</text><rect x="300.0" y="44.0" width="140.0" height="50.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="370.0" y="60.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">kernel 2</text><text x="370.0" y="79.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">P = softmax(S)</text><rect x="520.0" y="44.0" width="140.0" height="50.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="590.0" y="60.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">kernel 3</text><text x="590.0" y="79.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">O = PV</text><rect x="20.0" y="140.0" width="720.0" height="50.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="32.0" y="165.0" font-size="12" fill="#808080" text-anchor="start" font-weight="bold" dominant-baseline="middle">HBM</text><rect x="75.0" y="152.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="90.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Q</text><rect x="115.0" y="152.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="130.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">K</text><rect x="210.0" y="152.0" width="90.0" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="255.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">S（N×N）</text><rect x="430.0" y="152.0" width="90.0" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="475.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">P（N×N）</text><rect x="665.0" y="152.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="680.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">V</text><rect x="625.0" y="152.0" width="30.0" height="26.0" rx="3" fill="#1baf7a" stroke="none" stroke-width="1" ></rect><text x="640.0" y="165.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">O</text><line x1="90.0" y1="150.0" x2="120.0" y2="98.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="130.0" y1="150.0" x2="140.0" y2="98.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="160.0" y1="96.0" x2="245.0" y2="150.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="265.0" y1="150.0" x2="360.0" y2="98.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="380.0" y1="96.0" x2="465.0" y2="150.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="485.0" y1="150.0" x2="580.0" y2="98.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="680.0" y1="150.0" x2="610.0" y2="98.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="600.0" y1="96.0" x2="640.0" y2="150.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><text x="740.0" y="204.0" font-size="11" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">HBM 读写：Q、K、V 各读 1 次，O 写 1 次；N×N 的 S、P 各写 1 次、读 1 次</text><text x="20.0" y="236.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">FlashAttention：1 个 fused kernel，S 和 P 只存在于片上 SRAM</text><rect x="170.0" y="262.0" width="420.0" height="82.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="380.0" y="276.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">fused kernel（分块在 SRAM 中计算）</text><rect x="192.0" y="294.0" width="112.0" height="36.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="248.0" y="312.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">S<tspan baseline-shift="sub" font-size="72%">ij</tspan> = Q<tspan baseline-shift="sub" font-size="72%">i</tspan>K<tspan baseline-shift="sub" font-size="72%">j</tspan>ᵀ</text><line x1="305.0" y1="312.0" x2="324.0" y2="312.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><rect x="326.0" y="294.0" width="112.0" height="36.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="382.0" y="312.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">online softmax</text><line x1="439.0" y1="312.0" x2="458.0" y2="312.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><rect x="460.0" y="294.0" width="112.0" height="36.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="516.0" y="312.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">O<tspan baseline-shift="sub" font-size="72%">i</tspan> += P̃<tspan baseline-shift="sub" font-size="72%">ij</tspan>V<tspan baseline-shift="sub" font-size="72%">j</tspan></text><rect x="20.0" y="372.0" width="720.0" height="50.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="32.0" y="397.0" font-size="12" fill="#808080" text-anchor="start" font-weight="bold" dominant-baseline="middle">HBM</text><rect x="135.0" y="384.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="150.0" y="397.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Q</text><rect x="185.0" y="384.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="200.0" y="397.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">K</text><rect x="235.0" y="384.0" width="30.0" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="250.0" y="397.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">V</text><rect x="545.0" y="384.0" width="30.0" height="26.0" rx="3" fill="#1baf7a" stroke="none" stroke-width="1" ></rect><text x="560.0" y="397.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">O</text><line x1="150.0" y1="382.0" x2="230.0" y2="348.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="200.0" y1="382.0" x2="260.0" y2="348.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="250.0" y1="382.0" x2="290.0" y2="348.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><line x1="540.0" y1="346.0" x2="560.0" y2="382.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1hbm)"/><rect x="352.0" y="384.0" width="56.0" height="26.0" rx="3" fill="url(#hpfa1hbm)" stroke="#d0d0d0" stroke-width="1" ></rect><text x="380.0" y="397.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">S：不落盘</text><rect x="422.0" y="384.0" width="56.0" height="26.0" rx="3" fill="url(#hpfa1hbm)" stroke="#d0d0d0" stroke-width="1" ></rect><text x="450.0" y="397.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">P：不落盘</text><text x="740.0" y="436.0" font-size="11" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">HBM 读写：只读 Q、K、V，只写一次 O</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
标准 Attention 与 FlashAttention 的 HBM 读写对比
</center>

分块计算的难点在于 softmax：它需要用到**每一行的最大值和每一行的总和**，而这两个量要等整行都算完才能得到，因此很难直接分块并行。

FlashAttention 的做法是**分块计算 + kernel fusion**：把 softmax 拆解开，在处理每一块时不断更新当前的行最大值和行总和，在不损失精度的前提下，逐块得到 softmax 和 Attention 的结果。

下面从 softmax 的几种计算方式开始，一步步推导到 FlashAttention。

## 原始 softmax

$$softmax(\{x_1, \dots, x_N\}) = \left\{\frac{e^{x_i}}{\sum^N_{j=1}e^{x_j}}\right\}^N_{i=1}$$

指数增长很快，$$x_i$$ 稍大时 $$e^{x_i}$$ 就容易溢出。

## Safe softmax

在原始 softmax 的基础上减去最大值，保证计算过程中不会发生数值溢出：

$$safeSoftmax(\{x_1, \dots, x_N\}) = \left\{\frac{e^{x_i-m}}{\sum^N_{j=1}e^{x_j-m}}\right\}^N_{i=1}, \quad m=\max^N_{j=1}(x_j)$$

Safe softmax 需要三个循环才能得到最终结果：

1. 求每行的最大值：for $$i$$ in $$[1, N]$$ do $$m_i \leftarrow \max(m_{i-1}, x_i)$$
2. 求每行的总和：for $$i$$ in $$[1, N]$$ do $$d_i \leftarrow d_{i-1} + e^{x_i-m_N}$$
3. 计算 softmax 结果：for $$i$$ in $$[1, N]$$ do $$a_i \leftarrow \frac{e^{x_i-m_N}}{d_N}$$

如果 GPU 上没有足够的 SRAM 存下这三步的中间结果，就需要把 Q 和 K 读取三次，并每次重新计算 $$x$$，访存效率很低。而且随着 context 变长，在有限的显存里存下这么大的矩阵也很困难。

## Online softmax

在 safe softmax 中，$$d_i$$ 的递推依赖 $$m_N$$，必须先算完整行的最大值。如果能找到一个与 $$m_N$$ 无关的递推公式，就可以把求最大值和求总和合并到同一个循环里。

构造定义：

$$d'_i = \sum^i_{j=1}e^{x_j-m_i}$$

当 $$i = N$$ 时，$$d'_N = d_N$$。推导 $$d'_i$$ 的递推关系：

$$
\begin{aligned}
d'_i &= \sum^i_{j=1}e^{x_j-m_i} \\
&= \left(\sum^{i-1}_{j=1}e^{x_j-m_i}\right)+e^{x_i-m_i} \\
&= \left(\sum^{i-1}_{j=1}e^{x_j-m_{i-1}}\right)e^{m_{i-1}-m_i}+e^{x_i-m_i} \\
&= d'_{i-1}e^{m_{i-1}-m_i}+e^{x_i-m_i}
\end{aligned}
$$

此时 $$d'_i$$ 的递推只依赖 $$m_i$$ 和 $$m_{i-1}$$。循环到 $$i = N$$ 时，就同时得到了整行的最大值和总和。于是 online softmax 只需要两个循环：

1. 同时求最大值和总和：for $$i$$ in $$[1, N]$$ do

    $$
    \begin{aligned}
    m_i &\leftarrow \max(m_{i-1}, x_i) \\
    d'_i &\leftarrow d'_{i-1}e^{m_{i-1}-m_i} + e^{x_i-m_i}
    \end{aligned}
    $$

2. 计算 softmax 结果：for $$i$$ in $$[1, N]$$ do $$a_i \leftarrow \frac{e^{x_i-m_N}}{d'_N}$$

每次只需要把一部分 Q 和 K 读到 SRAM 中计算出 $$x$$。相比 safe softmax，online softmax 少了一次对 Q、K 的完整读取，也少了一次 $$x$$ 的重新计算。代价是每一步要多算一次缩放因子 $$e^{m_{i-1}-m_i}$$，计算量略有增加。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 296" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="online softmax block by block example" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa1online" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa1online" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">把一行 x 分成 3 块依次处理，只维护当前的最大值 m 和总和 d′</text><rect x="30.0" y="40.0" width="232.0" height="214.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="146.0" y="56.0" font-size="12" fill="#808080" text-anchor="middle" font-weight="bold" dominant-baseline="middle">第 1 块</text><rect x="56.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="86.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 1</text><rect x="120.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#2a78d6" stroke="#2a78d6" stroke-width="1" ></rect><text x="150.0" y="85.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">x = 3</text><rect x="184.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="214.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 2</text><text x="42.0" y="124.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">m = max(−∞, 3) = 3</text><text x="42.0" y="152.0" font-size="12" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">第一块，无需 rescale</text><text x="42.0" y="180.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">+ 本块 Σ e<tspan baseline-shift="super" font-size="72%">x − 3</tspan> = 1.503</text><line x1="42.0" y1="198.0" x2="250.0" y2="198.0" stroke="#e3e3e3" stroke-width="1"/><text x="42.0" y="218.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">d′ = 1.503</text><line x1="263.0" y1="218.0" x2="273.0" y2="218.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1online)"/><rect x="274.0" y="40.0" width="232.0" height="214.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="390.0" y="56.0" font-size="12" fill="#808080" text-anchor="middle" font-weight="bold" dominant-baseline="middle">第 2 块</text><rect x="300.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#2a78d6" stroke="#2a78d6" stroke-width="1" ></rect><text x="330.0" y="85.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">x = 5</text><rect x="364.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="394.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 0</text><rect x="428.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="458.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 4</text><text x="286.0" y="124.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">m = max(3, 5) = 5</text><rect x="282.0" y="140.0" width="216.0" height="24.0" rx="4" fill="#fdeee6" stroke="none" stroke-width="1" ></rect><text x="286.0" y="152.0" font-size="12" fill="#b4441a" text-anchor="start" font-weight="normal" dominant-baseline="middle">最大值变大 → 旧的 d′ × e<tspan baseline-shift="super" font-size="72%">3−5</tspan> = ×0.135</text><text x="286.0" y="180.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">+ 本块 Σ e<tspan baseline-shift="super" font-size="72%">x − 5</tspan> = 1.375</text><line x1="286.0" y1="198.0" x2="494.0" y2="198.0" stroke="#e3e3e3" stroke-width="1"/><text x="286.0" y="218.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">d′ = 1.578</text><line x1="507.0" y1="218.0" x2="517.0" y2="218.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa1online)"/><rect x="518.0" y="40.0" width="232.0" height="214.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="634.0" y="56.0" font-size="12" fill="#808080" text-anchor="middle" font-weight="bold" dominant-baseline="middle">第 3 块</text><rect x="544.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="574.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 2</text><rect x="608.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="638.0" y="85.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x = 1</text><rect x="672.0" y="70.0" width="60.0" height="30.0" rx="4" fill="#2a78d6" stroke="#2a78d6" stroke-width="1" ></rect><text x="702.0" y="85.0" font-size="12" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">x = 3</text><text x="530.0" y="124.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">m = max(5, 3) = 5</text><text x="530.0" y="152.0" font-size="12" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">最大值没变 → 缩放因子 e<tspan baseline-shift="super" font-size="72%">0</tspan> = 1</text><text x="530.0" y="180.0" font-size="12" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">+ 本块 Σ e<tspan baseline-shift="super" font-size="72%">x − 5</tspan> = 0.203</text><line x1="530.0" y1="198.0" x2="738.0" y2="198.0" stroke="#e3e3e3" stroke-width="1"/><text x="530.0" y="218.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">d′ = 1.781</text><text x="380.0" y="278.0" font-size="12" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">最终 m = 5、d′ = 1.781，与一次性计算 Σ e<tspan baseline-shift="super" font-size="72%">x − 5</tspan> = 1.781 完全一致，但每块只读一次</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
Online softmax 逐块更新最大值和总和的例子
</center>

## FlashAttention

### 两遍循环版本

Attention 最终要求的是 $$O = softmax(QK^T)V$$。直接套用 online softmax，对第 $$k$$ 行有：

1. for $$i$$ in $$[1, N]$$ do

    $$
    \begin{aligned}
    x_i &\leftarrow Q[k,:]K^T[:,i] \\
    m_i &\leftarrow \max(m_{i-1}, x_i) \\
    d'_i &\leftarrow d'_{i-1}e^{m_{i-1}-m_i} + e^{x_i-m_i}
    \end{aligned}
    $$

2. for $$i$$ in $$[1, N]$$ do

    $$
    \begin{aligned}
    a_i &\leftarrow \frac{e^{x_i-m_N}}{d'_N} \\
    o_i &\leftarrow o_{i-1} + a_iV[i,:]
    \end{aligned}
    $$

3. 写回结果：$$O[k,:]\leftarrow o_N$$

第 2 个循环依赖 $$d'_N$$，所以和 safe softmax 一样，必须等第一个循环结束后才能开始。

### 一遍循环版本

仿照 online softmax 的思路，定义

$$o'_i = \sum^i_{j=1}\frac{e^{x_j-m_i}}{d'_i}V[j,:]$$

推导它的递推关系：

$$
\begin{aligned}
o'_i &= \left(\sum^{i-1}_{j=1}\frac{e^{x_j-m_i}}{d'_i}V[j,:]\right) + \frac{e^{x_i-m_i}}{d'_i}V[i,:] \\
&= \left(\sum^{i-1}_{j=1}\frac{e^{x_j-m_{i-1}}}{d'_{i-1}}\frac{e^{x_j-m_i}}{e^{x_j-m_{i-1}}}\frac{d'_{i-1}}{d'_i}V[j,:]\right) + \frac{e^{x_i-m_i}}{d'_i}V[i,:] \\
&= \left(\sum^{i-1}_{j=1}\frac{e^{x_j-m_{i-1}}}{d'_{i-1}}V[j,:]\right)\frac{d'_{i-1}}{d'_i}e^{m_{i-1}-m_i} + \frac{e^{x_i-m_i}}{d'_i}V[i,:] \\
&= o'_{i-1}\frac{d'_{i-1}e^{m_{i-1}-m_i}}{d'_i} + \frac{e^{x_i-m_i}}{d'_i}V[i,:]
\end{aligned}
$$

这样 $$o'_i$$ 的计算就不再依赖 $$d'_N$$，整个 Attention 可以在一个循环里完成：

1. for $$i$$ in $$[1, N]$$ do

    $$
    \begin{aligned}
    x_i &\leftarrow Q[k,:]K^T[:,i] \\
    m_i &\leftarrow \max(m_{i-1}, x_i) \\
    d'_i &\leftarrow d'_{i-1} e^{m_{i-1}-m_i} + e^{x_i - m_i} \\
    o'_i &\leftarrow o'_{i-1} \frac{d'_{i-1}e^{m_{i-1}-m_i}}{d'_i} + \frac{e^{x_i-m_i}}{d'_i}V[i,:]
    \end{aligned}
    $$

2. 写回结果：$$O[k,:]\leftarrow o'_N$$

更进一步，对 Q 和 K 做 tiling，把上面逐元素的递推换成逐块的递推，就得到了分块版本的 FlashAttention。

从算法逻辑上看，现在只需要把 Q、K、V 读取一次，就能在一个 kernel 里完成全部 Attention 计算。原来 self attention 的 3 步被合并成了 1 步，**既省去了 S 和 P 的显存占用，也减少了访存次数。**

## 算法

**Forward pass**：通过上面对 softmax 的改造，避免了对 S 和 P 的存储和读取。论文中的 Algorithm 1 如下：

![FlashAttention-alg](/assets/img/20250810/FlashAttention-alg.png){: .mx-auto.d-block :}
<center style="font-size:14px;color:#C0C0C0;">
Algorithm 1 FlashAttention，图源：<a href="https://arxiv.org/abs/2205.14135">FlashAttention</a>
</center>

和前面的推导对照来看：

- $$\ell$$ 就是前面的行总和 $$d'$$，$$m$$ 就是行最大值，$$\tilde{m}_{ij}$$、$$\tilde{P}_{ij}$$、$$\tilde{\ell}_{ij}$$ 是当前块内的局部值。第 11 步是 $$d'_i$$ 递推的分块版本，第 12 步是 $$o'_i$$ 递推的分块版本，只是把逐元素的更新换成了逐块的更新。
- 分块大小由 SRAM 容量 $$M$$ 决定，保证 $$Q_i, K_j, V_j, O_i$$ 等几个块能同时放进 SRAM。
- 外层循环遍历 $$K, V$$ 的分块，内层循环遍历 $$Q$$ 的分块。每个 $$K_j, V_j$$ 只从 HBM 读取一次，$$S_{ij}$$ 和 $$\tilde{P}_{ij}$$ 只存在于片上，从不写回 HBM。

**Backward pass**：使用重计算（recomputation）。反向传播需要用到 S 和 P，但前向阶段没有保存它们，因此在反向阶段利用保存下来的统计量 $$m$$、$$d'$$ 重新计算出来。

## 效果

在 8 张 A100 上的实验：使用 FlashAttention 训练 GPT-2 small 时，即使 context 长度是 Megatron-LM 的 4 倍，训练速度仍然快 30%，同时 perplexity 降低了 0.7。

## 参考

- Tri Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
- Maxim Milakov, Natalia Gimelshein. [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867). 2018.
