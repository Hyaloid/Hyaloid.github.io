---
layout: post
title: FlashAttention V4
subtitle: 应对 Blackwell 的非对称硬件扩展
tags: [MLSys, Attention, GPU]
categories: [Attention]
comments: true
author: Hyaloid
---

FlashAttention V4 的目标是**在 Blackwell 架构（B200、GB200）上重新设计 Attention 的算法和 kernel 流水线**。它的核心思想仍然和 [FlashAttention V1]({{ site.baseurl }}{% post_url 2025-08-10-flashattention-v1 %})、[V2]({{ site.baseurl }}{% post_url 2025-08-15-flashattention-v2 %})、[V3]({{ site.baseurl }}{% post_url 2025-09-07-flashattention-v3 %}) 一致：通过 tiling 和 recompute 减少对 HBM 的读写，并沿用 V3 的 warp specialization 和 pingpong 调度。

V3 主要针对 H100 优化，而 Blackwell 的硬件特性发生了根本变化：**非对称的硬件扩展**。B200 的 Tensor Core 吞吐比 H100 翻了一倍（FP16/BF16 下 2.25 PFLOPs 对 1 PFLOPs），但 shared memory 带宽、指数运算单元等其他硬件单元基本没变。于是瓶颈从 matmul 转移到了 shared memory 访存和 softmax 这类非 matmul 运算上：论文的 roofline 分析显示，在典型的 Attention 负载下，shared memory 访存和指数运算的耗时比 MMA 计算还要高 25%-60%。

另外，V3 依赖的 Hopper MMA 指令在 Blackwell 上不向前兼容，直接移植要么性能不佳，要么根本跑不起来。V4 针对这些新瓶颈做了几项优化：

1. 重新设计 forward 和 backward 的流水线，利用完全异步的 MMA 和更大的分块，最大化 Tensor Core、softmax 和访存之间的重叠；
2. 缓解指数运算瓶颈：用 FMA 单元软件模拟指数函数，并有条件地跳过 online softmax 的 rescale；
3. 减少 shared memory 访存：backward 中用 tensor memory 存放更多中间结果，并利用 2-CTA MMA 模式把 dQ 的全局原子加次数减半；
4. 针对 Blackwell 的资源约束，改进 CTA 调度和寄存器分配。

此外，V4 完全用 Python 中的 CuTe-DSL 实现，编译速度比基于 C++ 模板的实现快 20-30 倍。

## Blackwell 的新特性

**Tensor memory（TMEM）**：Blackwell 新增的一级片上存储，每个 SM 256 KB，专门用于存放 Tensor Core 的中间结果。MMA 单元可以直接把输出写到 TMEM，不占用寄存器，缓解了 Hopper kernel 上严重的寄存器压力，也让更大的分块成为可能。TMEM 以 32 列（16 KB）为粒度分配，需要程序员显式管理分配、释放和数据搬运。

**更大、完全异步的 Tensor Core**：第五代 Tensor Core 的每条 MMA 指令处理 $$128 \times N$$ 的分块（$$N$$ 通常为 128 或 256），而 Hopper 是 $$64 \times N$$。更关键的是，Blackwell 的 MMA 把结果**异步**写到 TMEM，而 Hopper 写到寄存器。MMA 不再阻塞在寄存器写回上，计算和其他操作可以更好地重叠。

**2-CTA MMA**：同一个 thread block cluster 中的一对 CTA 可以协同执行一条 MMA。单 CTA 的 MMA 中 M 最大为 128，2-CTA 模式支持 M = 128 或 256：A 分块和累加器沿 M 维切分给两个 CTA，B 分块沿 N 维切分，每个 CTA 只需在自己的 shared memory 中存一半的 B，硬件在计算时会使用拼起来的完整 B。这减少了 shared memory 容量和带宽上的冗余。

**非对称扩展**：B200（及 GB200）上几个关键单元的吞吐：

| 硬件单元 | B200 | H100 |
| --- | --- | --- |
| Tensor Core（BF16 MMA） | 8192 ops / clock / SM | 4096 ops / clock / SM |
| 指数运算单元（MUFU） | 16 ops / clock / SM | 16 ops / clock / SM |
| Shared memory 读带宽 | 128 bytes / clock / SM | 128 bytes / clock / SM |

Tensor Core 吞吐翻倍，其余不变（B300、GB300 的指数吞吐翻倍到 32 ops / clock / SM，但论文写作时还未广泛可用）。这反映了加速器设计的大趋势：在相近的功耗和芯片面积下，优先提升最重要的单元（matmul）。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 238" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="B200 throughput relative to H100" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4scale" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4scale" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">B200 相对 H100 的单 SM 每周期吞吐：只有 Tensor Core 翻倍</text><line x1="190.0" y1="42.0" x2="190.0" y2="188.0" stroke="#eeeeee" stroke-width="1"/><text x="190.0" y="200.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">0×</text><line x1="367.3" y1="42.0" x2="367.3" y2="188.0" stroke="#bbbbbb" stroke-width="1" stroke-dasharray="4 3"/><text x="367.3" y="200.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1×</text><line x1="544.5" y1="42.0" x2="544.5" y2="188.0" stroke="#eeeeee" stroke-width="1"/><text x="544.5" y="200.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">2×</text><text x="367.3" y="34.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">H100 = 1×</text><text x="178.0" y="63.0" font-size="12" fill="#404040" text-anchor="end" font-weight="normal" dominant-baseline="middle">Tensor Core（BF16 MMA）</text><rect x="190.0" y="48.0" width="354.5" height="30.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>Tensor Core（BF16 MMA）：2×（4096 → 8192 ops / clock / SM）</title></rect><text x="552.5" y="56.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">2×</text><text x="552.5" y="72.0" font-size="10" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">4096 → 8192 ops / clock / SM</text><text x="178.0" y="113.0" font-size="12" fill="#404040" text-anchor="end" font-weight="normal" dominant-baseline="middle">指数单元（MUFU）</text><rect x="190.0" y="98.0" width="177.3" height="30.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>指数单元（MUFU）：1×（16 → 16 ops / clock / SM）</title></rect><text x="375.3" y="106.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">1×</text><text x="375.3" y="122.0" font-size="10" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">16 → 16 ops / clock / SM</text><text x="178.0" y="163.0" font-size="12" fill="#404040" text-anchor="end" font-weight="normal" dominant-baseline="middle">Shared memory 读带宽</text><rect x="190.0" y="148.0" width="177.3" height="30.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>Shared memory 读带宽：1×（128 → 128 bytes / clock / SM）</title></rect><text x="375.3" y="156.0" font-size="13" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">1×</text><text x="375.3" y="172.0" font-size="10" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">128 → 128 bytes / clock / SM</text><text x="20.0" y="224.0" font-size="11" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">数据来自论文：B200 的 MUFU 和 shared memory 吞吐与 H100 相同（B300/GB300 的 MUFU 翻倍到 32 ops / clock / SM）</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
Blackwell 的非对称硬件扩展
</center>

## Forward pass

### Roofline 分析

设 Q、K 在 seqlen 方向上的分块大小为 $$M \times N$$，head dimension 为 $$d$$，分别估算三类资源的耗时：

- **MMA 计算**：每次迭代有 $$QK^T$$ 和 $$PV$$ 两个 MMA，各需 $$2MNd$$ 次浮点运算，因此

    $$T_{MMA} = \frac{4MNd}{8192} \text{ cycles}$$

- **Shared memory 访存**：$$QK^T$$ 是 SS（两个操作数都从 shared memory 读），$$PV$$ 是 TS（A 从 tensor memory 读，B 从 shared memory 读）。每条 MMA 指令只处理 $$128 \times 128$$ 的分块，当需要多条指令时，shared memory 中的操作数会被重复读取。按 BF16（2 字节）和 128 bytes / cycle 计算（假设 $$M, N, d$$ 都是 128 的倍数）：

    $$T_{smem} = 2\left\lceil\frac{M}{128}\right\rceil\left\lceil\frac{N}{128}\right\rceil 256d + 2\left\lceil\frac{M}{128}\right\rceil\left\lceil\frac{d}{128}\right\rceil 128N = \frac{3MNd}{8192} \text{ cycles}$$

- **指数运算**：需要对 $$M \times N$$ 个元素求指数，吞吐为 16 ops / cycle：

    $$T_{exp} = \frac{MN}{16} \text{ cycles}$$

两种典型分块配置下的耗时（cycles）：

| 资源 | $$M=N=d=128$$ | $$M=256, N=d=128$$ |
| --- | --- | --- |
| MMA 计算 | 1024 | 2048 |
| Shared memory | 768 | 1536 |
| 指数运算 | 1024 | 2048 |

在这两种配置下，MMA 计算和指数运算都是主要瓶颈，而且两者耗时相当。这引出了 forward 的三个优化方向：用大分块并尽量重叠 MMA 和 softmax；借用其他硬件单元提高指数运算的吞吐；减少不必要的非 matmul 运算。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 322" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="Forward 每次迭代的 roofline 估算" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4fwdroof" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4fwdroof" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">Forward 每次迭代的 roofline 估算</text><line x1="70.0" y1="238.0" x2="740.0" y2="238.0" stroke="#bbbbbb" stroke-width="1"/><text x="62.0" y="238.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">0</text><line x1="70.0" y1="157.3" x2="740.0" y2="157.3" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="157.3" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">1000</text><line x1="70.0" y1="76.7" x2="740.0" y2="76.7" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="76.7" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">2000</text><text x="62.0" y="32.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">cycles</text><rect x="153.5" y="155.4" width="54.0" height="82.6" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>M = N = d = 128，MMA 计算：1024 cycles</title></rect><text x="180.5" y="145.4" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">1024</text><rect x="209.5" y="176.0" width="54.0" height="62.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>M = N = d = 128，Shared memory：768 cycles</title></rect><text x="236.5" y="166.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">768</text><rect x="265.5" y="155.4" width="54.0" height="82.6" rx="4" fill="#1baf7a" stroke="none" stroke-width="1" ><title>M = N = d = 128，指数运算：1024 cycles</title></rect><text x="292.5" y="145.4" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">1024</text><text x="237.5" y="256.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">M = N = d = 128</text><rect x="488.5" y="72.8" width="54.0" height="165.2" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>M = 256，N = d = 128，MMA 计算：2048 cycles</title></rect><text x="515.5" y="62.8" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">2048</text><rect x="544.5" y="114.1" width="54.0" height="123.9" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>M = 256，N = d = 128，Shared memory：1536 cycles</title></rect><text x="571.5" y="104.1" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1536</text><rect x="600.5" y="72.8" width="54.0" height="165.2" rx="4" fill="#1baf7a" stroke="none" stroke-width="1" ><title>M = 256，N = d = 128，指数运算：2048 cycles</title></rect><text x="627.5" y="62.8" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">2048</text><text x="572.5" y="256.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">M = 256，N = d = 128</text><rect x="70.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="90.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">MMA 计算</text><rect x="220.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="240.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">Shared memory</text><rect x="370.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#1baf7a" stroke="none" stroke-width="1" ></rect><text x="390.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">指数运算</text><text x="70.0" y="306.0" font-size="11" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">两种分块下 MMA 和指数运算耗时相当，都是瓶颈；粗体为最大值</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
Forward 的 roofline 估算（cycles）
</center>

### 新的 Pipeline：重叠 matmul 和 softmax

Blackwell 的 Tensor Core 算力又翻了一倍，重叠 softmax 和 Tensor Core 运算比在 Hopper 上更加重要。V4 沿用了 V3 的 pingpong 调度：每个 thread block 计算两个输出分块（各对应 128 个 query token），一个分块做 Tensor Core 运算时，另一个分块做 softmax。

和 V3 相比，有几处关键变化：

- **一个线程处理一整行**：Hopper 的累加器放在寄存器里，每行由 4 个线程交错持有；Blackwell 的累加器放在 tensor memory 里，一个分块是 $$128 \times 128$$。V4 让两个 softmax warpgroup（各 128 个线程）各负责一个分块，每个线程处理一整行。求 rowmax 时不再需要 warp 间的 shuffle，每个线程也不需要维护多份统计量。
- **软件流水**：和 V3 一样，两个 softmax warpgroup 被显式同步，保证它们的关键区（指数运算）不重叠。每个 softmax warpgroup 先把整行加载到寄存器，求最大值，再计算 softmax（减去最大值、rescale、求指数、转换回输入精度），最后求行和。
- **独立的 correction warpgroup**：由于 P 通过 tensor memory 而不是寄存器传递，O 的 rescale 可以拆给一个单独的 correction warpgroup 来做，从关键路径上拿掉。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 306" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="forward warpgroup roles and TMEM" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4pipe" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4pipe" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">Forward：一个 CTA 计算两个 Q 分块（H、L 各 128 行），4 个 warpgroup 分工</text><rect x="20.0" y="44.0" width="190.0" height="48.0" rx="6" fill="#e6f6f0" stroke="#cccccc" stroke-width="1" ></rect><text x="115.0" y="59.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">MMA + TMA WG</text><text x="115.0" y="78.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">发起 TMA 加载和 MMA</text><rect x="20.0" y="102.0" width="190.0" height="48.0" rx="6" fill="#fdeee6" stroke="#cccccc" stroke-width="1" ></rect><text x="115.0" y="117.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Softmax WG（H）</text><text x="115.0" y="136.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1 个线程处理 1 整行</text><rect x="20.0" y="160.0" width="190.0" height="48.0" rx="6" fill="#fdeee6" stroke="#cccccc" stroke-width="1" ></rect><text x="115.0" y="175.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Softmax WG（L）</text><text x="115.0" y="194.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1 个线程处理 1 整行</text><rect x="20.0" y="218.0" width="190.0" height="48.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="115.0" y="233.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Correction WG</text><text x="115.0" y="252.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">rescale O，不在关键路径上</text><rect x="300.0" y="44.0" width="440.0" height="220.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="520.0" y="60.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">Tensor Memory（每个 SM 256 KB，head dim = 128）</text><rect x="316.0" y="80.0" width="96.0" height="120.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>TMEM：O^H</title></rect><text x="364.0" y="130.0" font-size="13" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">O<tspan baseline-shift="super" font-size="72%">H</tspan></text><text x="364.0" y="150.0" font-size="10" fill="#ffffff" text-anchor="middle" font-weight="normal" dominant-baseline="middle">128 × 128</text><rect x="420.0" y="80.0" width="96.0" height="120.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>TMEM：O^L</title></rect><text x="468.0" y="130.0" font-size="13" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">O<tspan baseline-shift="super" font-size="72%">L</tspan></text><text x="468.0" y="150.0" font-size="10" fill="#ffffff" text-anchor="middle" font-weight="normal" dominant-baseline="middle">128 × 128</text><rect x="524.0" y="80.0" width="96.0" height="120.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>TMEM：S^H / P^H</title></rect><text x="572.0" y="130.0" font-size="13" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">S<tspan baseline-shift="super" font-size="72%">H</tspan> / P<tspan baseline-shift="super" font-size="72%">H</tspan></text><text x="572.0" y="150.0" font-size="10" fill="#ffffff" text-anchor="middle" font-weight="normal" dominant-baseline="middle">128 × 128</text><rect x="628.0" y="80.0" width="96.0" height="120.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>TMEM：S^L / P^L</title></rect><text x="676.0" y="130.0" font-size="13" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">S<tspan baseline-shift="super" font-size="72%">L</tspan> / P<tspan baseline-shift="super" font-size="72%">L</tspan></text><text x="676.0" y="150.0" font-size="10" fill="#ffffff" text-anchor="middle" font-weight="normal" dominant-baseline="middle">128 × 128</text><text x="416.0" y="216.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">两个输出分块常驻，占一半</text><text x="624.0" y="216.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">S 写入后原地转成 P（BF16）</text><text x="520.0" y="244.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">MMA 直接把结果异步写进 TMEM，不占寄存器</text><line x1="212.0" y1="68.0" x2="296.0" y2="68.0" stroke="#1baf7a" stroke-width="1.5" marker-end="url(#ahfa4pipe)"/><text x="256.0" y="58.0" font-size="10" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">写 S、累加 O</text><line x1="212.0" y1="126.0" x2="296.0" y2="126.0" stroke="#eb6834" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#ahfa4pipe)"/><text x="256.0" y="116.0" font-size="10" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">读 S<tspan baseline-shift="super" font-size="72%">H</tspan>，写 P<tspan baseline-shift="super" font-size="72%">H</tspan></text><line x1="212.0" y1="184.0" x2="296.0" y2="184.0" stroke="#eb6834" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#ahfa4pipe)"/><text x="256.0" y="174.0" font-size="10" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">读 S<tspan baseline-shift="super" font-size="72%">L</tspan>，写 P<tspan baseline-shift="super" font-size="72%">L</tspan></text><line x1="212.0" y1="242.0" x2="296.0" y2="242.0" stroke="#2a78d6" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#ahfa4pipe)"/><text x="256.0" y="232.0" font-size="10" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">rescale O</text><text x="20.0" y="290.0" font-size="11" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">Pingpong：一个分块（如 H）做 softmax 时，另一个分块（L）的 MMA 在 Tensor Core 上运行；两个 softmax WG 的指数运算段互不重叠</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
Forward 中 warpgroup 的分工与 tensor memory 的划分
</center>

**Tensor memory 的划分**：两个输出分块必须常驻 tensor memory，在 head dimension 为 128 时占掉一半；剩下的一半可以放两份 S 或四份 P（BF16/FP16 输入）。可选的方案大致有两种：一份 S 加两份 P，或者两份 S 和 P 重叠存放。V4 选择了后者，因为这样流水线一开始就能立刻算两个 S 分块，还能留出一点空间给 correction warpgroup 传递 rescale 用的统计量。

**寄存器压力**：分块变大后，除非反复从 tensor memory 重新加载，否则每个线程要在寄存器里存下一整行 128 个元素。一个 CTA 里有两个 softmax warpgroup、一个 correction warpgroup，以及一个驱动 Tensor Core 和 TMA 的 warpgroup，给 softmax 分配足够的寄存器、避免 spill 非常关键。BF16 输入下，输入要占 128 个寄存器，输出可能还要 64 个。为此，V4 把 P 分两次写出：前四分之三先写出并触发对应的 MMA，最后四分之一再单独写出。

### 软件模拟指数函数

在 B200 上，MUFU 每个 SM 每个时钟周期只能算 16 次指数，而 matmul 是 8192 次，softmax 中大量的指数运算成了关键瓶颈。V4 的思路是：**用 FMA 单元软件模拟 $$2^x$$**，和 MUFU 并行计算，从而提高整体的指数吞吐。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 278" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="exp split between MUFU and FMA emulation" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4exp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4exp" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">软件模拟指数：一行 softmax 中一部分 exp 交给 FMA 单元，和 MUFU 并行</text><rect x="21.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="43.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="66.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="88.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="111.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="133.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="156.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="178.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="201.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="223.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="246.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="268.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="291.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="313.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="336.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="358.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="381.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="403.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="426.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="448.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="471.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="493.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="516.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="538.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="561.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="583.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ><title>MUFU.EX2 硬件</title></rect><rect x="606.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><rect x="628.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><rect x="651.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><rect x="673.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><rect x="696.0" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><rect x="718.5" y="44.0" width="20.5" height="26.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ><title>FMA 多项式模拟</title></rect><text x="312.5" y="84.0" font-size="12" fill="#2a78d6" text-anchor="middle" font-weight="bold" dominant-baseline="middle">约 75%–90% 的元素：硬件 MUFU.EX2</text><text x="672.5" y="84.0" font-size="12" fill="#b4441a" text-anchor="middle" font-weight="bold" dominant-baseline="middle">10%–25%：FMA 模拟</text><rect x="20.0" y="110.0" width="260.0" height="110.0" rx="6" fill="#e8f1fb" stroke="#cccccc" stroke-width="1" ></rect><text x="150.0" y="130.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">MUFU（多功能单元）</text><text x="150.0" y="156.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">MUFU.EX2：一条指令算 2<tspan baseline-shift="super" font-size="72%">x</tspan></text><text x="150.0" y="180.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">16 ops / clock / SM</text><text x="150.0" y="202.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">误差极小，但吞吐低</text><rect x="320.0" y="110.0" width="420.0" height="110.0" rx="6" fill="#fdeee6" stroke="#cccccc" stroke-width="1" ></rect><text x="530.0" y="130.0" font-size="13" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">FMA 单元：2<tspan baseline-shift="super" font-size="72%">x</tspan> = 2<tspan baseline-shift="super" font-size="72%">⌊x⌋</tspan> · 2<tspan baseline-shift="super" font-size="72%">x − ⌊x⌋</tspan></text><rect x="332.0" y="146.0" width="92.0" height="54.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="378.0" y="164.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">截断</text><text x="378.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">x ≥ −127</text><line x1="425.0" y1="173.0" x2="433.0" y2="173.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa4exp)"/><rect x="434.0" y="146.0" width="92.0" height="54.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="480.0" y="164.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">取整</text><text x="480.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">⌊x⌋，小数部分</text><line x1="527.0" y1="173.0" x2="535.0" y2="173.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa4exp)"/><rect x="536.0" y="146.0" width="92.0" height="54.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="582.0" y="164.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">多项式</text><text x="582.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">Horner + FMA</text><line x1="629.0" y1="173.0" x2="637.0" y2="173.0" stroke="#808080" stroke-width="1.5" marker-end="url(#ahfa4exp)"/><rect x="638.0" y="146.0" width="92.0" height="54.0" rx="4" fill="#ffffff" stroke="#cccccc" stroke-width="1" ></rect><text x="684.0" y="164.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">拼接</text><text x="684.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">⌊x⌋ 移到指数位</text><text x="380.0" y="244.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">两个单元同时工作，整体指数吞吐提高；只模拟一部分元素，是为了控制额外的寄存器占用和延迟</text><text x="380.0" y="262.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">3 阶多项式舍入到 BF16 后与硬件结果几乎无差别：99% 的输入相差不超过 1 个 BF16 ULP</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
软件模拟指数函数：MUFU 与 FMA 并行计算
</center>

模拟采用经典的 Cody-Waite 范围缩减加多项式逼近。先把指数拆成整数部分和小数部分：

$$2^x = 2^{\lfloor x \rfloor} \cdot 2^{x - \lfloor x \rfloor}$$

- **整数部分** $$2^{\lfloor x \rfloor}$$：IEEE 754 浮点数的指数域直接表示 2 的幂，所以只需要对指数位做移位和加法，用整数 ALU 指令即可完成；
- **小数部分** $$2^{x_{frac}}$$，$$x_{frac} \in [0, 1)$$：用多项式逼近

    $$2^{x_{frac}} \approx \sum_{i=0}^{n} p_i x_{frac}^i$$

    其中 $$p_0 = 1.0$$，其余系数用 Sollya 软件包求得，使 $$[0, 1)$$ 上的相对误差最小。多项式用 Horner 法配合 FMA 指令计算，吞吐很高。

完整步骤：

1. 把 $$x$$ 截断到不小于 $$-127$$，防止下溢；
2. 用向下取整模式计算 $$\lfloor x \rfloor$$：给 $$x$$ 加上 $$2^{23} + 2^{22}$$，把小数位挤出尾数，再用向下取整模式减回来；
3. 计算小数部分 $$x_{frac} = x - \lfloor x \rfloor$$；
4. 计算多项式，得到 $$2^{x_{frac}}$$；
5. 把 $$\lfloor x \rfloor$$ 移位到指数域，和 $$2^{x_{frac}}$$ 的尾数位相加，得到最终结果。

**部分模拟**：软件模拟虽然提高了吞吐，但需要额外的寄存器存放中间值和系数，占用更多寄存器带宽，延迟也比 MUFU 指令高。如果所有指数都用模拟，寄存器压力上升导致的 spill 会抵消吞吐上的收益。所以 V4 只对每行中 10%-25% 的元素使用模拟，其余仍然用硬件的 MUFU.EX2 计算。具体比例根据给定分块配置下 MMA 和指数吞吐的比值，通过实验调优确定。

**数值精度**：在 $$[0, 1)$$ 上随机取 4M 个输入，以 FP64 为参照，比较不同阶数多项式和硬件 MUFU.EX2 的误差：

| 方法 | FP32 最大相对误差 | FP32 平均相对误差 | BF16 最大相对误差 | BF16 平均相对误差 |
| --- | --- | --- | --- | --- |
| 理想情况（FP64 → BF16） | - | - | 3.89e-3 | 1.41e-3 |
| 硬件 MUFU.EX2 | 1.41e-7 | 3.04e-8 | 3.89e-3 | 1.41e-3 |
| 3 阶多项式 | 8.77e-5 | 5.43e-5 | 3.90e-3 | 1.41e-3 |
| 4 阶多项式 | 3.05e-6 | 1.84e-6 | 3.89e-3 | 1.41e-3 |
| 5 阶多项式 | 1.44e-7 | 5.48e-8 | 3.89e-3 | 1.41e-3 |

在 FP32 精度下，3 阶多项式的最大相对误差约为硬件的 600 倍；但舍入到 BF16 后，BF16 本身的量化误差（约 3.9e-3）占了主导，3 阶及以上的多项式和硬件几乎无法区分。3 阶多项式在 99% 的输入上与硬件结果相差不超过 1 个 BF16 ULP，对于 softmax 输出以 BF16 精度使用的 Attention 来说已经足够。5 阶多项式在 FP32 上的最大相对误差也只有硬件的 2 倍以内，代价是每次多两条 FMA 指令。

### 跳过 online softmax 的 rescale

回顾 online softmax：处理第 $$j$$ 个分块时，记 $$S_j = QK_j^T$$，维护

$$
\begin{aligned}
m_j &= \max\left(m_{j-1}, \mathrm{rowmax}(S_j)\right) \\
\ell_j &= e^{m_{j-1} - m_j} \ell_{j-1} + \mathrm{rowsum}\left(e^{S_j - m_j}\right) \\
O_j &= e^{m_{j-1} - m_j} O_{j-1} + e^{S_j - m_j} V_j
\end{aligned}
$$

其中 $$e^{m_{j-1} - m_j} O_{j-1}$$ 这一步 rescale 需要一次向量乘法。V4 基于两个简单的观察：

1. 只有当 $$m_j > m_{j-1}$$，即出现了更大的值时，才需要 rescale；
2. rescale 可以有一定的"松弛"：只有当 $$m_j - m_{j-1} > \tau$$ 时才 rescale，$$\tau$$ 通常取 $$\log_2(256) = 8.0$$，对应 256 倍的缩放。只要记录下累计做过的缩放，最后仍然能得到正确的分母。

于是 V4 把 O 的更新改为：

$$
O_j =
\begin{cases}
e^{m_{j-1} - m_j} O_{j-1} + e^{S_j - m_j} V_j & \text{if } m_j - m_{j-1} > \tau \\
O_{j-1} + e^{S_j - m_{j-1}} V_j & \text{otherwise}
\end{cases}
$$

当 $$m_j - m_{j-1} \le \tau$$ 时，不更新 $$m$$，继续使用 $$m_{j-1}$$。这样做依然是正确的，因为最后所有累加值都会用最终的 $$\ell_{final}$$ 统一归一化：

$$Output = \frac{1}{\ell_{final}} O_{final}$$

这一改动大幅减少了 rescale 的次数，同时保持了数值精度。实际实现中，为了避免 warp divergence，只要 warp 中有任意一个线程需要 rescale，整个 warp 就一起 rescale。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 348" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="conditional softmax rescaling" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4resc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4resc" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">有条件的 rescale：只有当新最大值比当前 m 大出 τ = 8 以上时才更新 m 并 rescale</text><line x1="70.0" y1="250.0" x2="720.0" y2="250.0" stroke="#bbbbbb" stroke-width="1"/><text x="62.0" y="250.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">0</text><line x1="70.0" y1="200.0" x2="720.0" y2="200.0" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="200.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">7</text><line x1="70.0" y1="150.0" x2="720.0" y2="150.0" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="150.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">14</text><line x1="70.0" y1="100.0" x2="720.0" y2="100.0" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="100.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">21</text><line x1="70.0" y1="50.0" x2="720.0" y2="50.0" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="50.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">28</text><text x="62.0" y="34.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">log₂ 尺度</text><path d="M70.0,235.7 L124.2,235.7 L124.2,214.3 L178.3,214.3 L178.3,207.1 L232.5,207.1 L232.5,164.3 L286.7,164.3 L286.7,157.1 L340.8,157.1 L340.8,157.1 L395.0,157.1 L395.0,92.9 L449.2,92.9 L449.2,92.9 L503.3,92.9 L503.3,85.7 L557.5,85.7 L557.5,78.6 L611.7,78.6 L611.7,78.6 L665.8,78.6 L665.8,71.4 L720.0,71.4 " stroke="#9a9a9a" stroke-width="2" fill="none" stroke-dasharray="4 3"/><path d="M70.0,235.7 L124.2,235.7 L124.2,235.7 L178.3,235.7 L178.3,235.7 L232.5,235.7 L232.5,164.3 L286.7,164.3 L286.7,164.3 L340.8,164.3 L340.8,164.3 L395.0,164.3 L395.0,92.9 L449.2,92.9 L449.2,92.9 L503.3,92.9 L503.3,92.9 L557.5,92.9 L557.5,92.9 L611.7,92.9 L611.7,92.9 L665.8,92.9 L665.8,92.9 L720.0,92.9 " stroke="#2a78d6" stroke-width="2" fill="none"/><circle cx="97.1" cy="235.7" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 1 块的 rowmax = 2</title></circle><text x="97.1" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1</text><circle cx="151.2" cy="214.3" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 2 块的 rowmax = 5</title></circle><text x="151.2" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">2</text><circle cx="205.4" cy="207.1" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 3 块的 rowmax = 6</title></circle><text x="205.4" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">3</text><circle cx="259.6" cy="164.3" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 4 块的 rowmax = 12</title></circle><text x="259.6" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">4</text><circle cx="313.8" cy="157.1" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 5 块的 rowmax = 13</title></circle><text x="313.8" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">5</text><circle cx="367.9" cy="171.4" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 6 块的 rowmax = 11</title></circle><text x="367.9" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">6</text><circle cx="422.1" cy="92.9" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 7 块的 rowmax = 22</title></circle><text x="422.1" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">7</text><circle cx="476.2" cy="100.0" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 8 块的 rowmax = 21</title></circle><text x="476.2" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">8</text><circle cx="530.4" cy="85.7" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 9 块的 rowmax = 23</title></circle><text x="530.4" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">9</text><circle cx="584.6" cy="78.6" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 10 块的 rowmax = 24</title></circle><text x="584.6" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">10</text><circle cx="638.8" cy="107.1" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 11 块的 rowmax = 20</title></circle><text x="638.8" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">11</text><circle cx="692.9" cy="71.4" r="4.5" fill="#eb6834" stroke="#ffffff" stroke-width="2"><title>第 12 块的 rowmax = 25</title></circle><text x="692.9" y="266.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">12</text><text x="259.6" y="148.3" font-size="11" fill="#2a78d6" text-anchor="middle" font-weight="bold" dominant-baseline="middle">rescale</text><text x="422.1" y="76.9" font-size="11" fill="#2a78d6" text-anchor="middle" font-weight="bold" dominant-baseline="middle">rescale</text><text x="395.0" y="284.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">分块序号 j</text><circle cx="77" cy="308" r="4.5" fill="#eb6834"/><text x="88.0" y="308.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">每块的 rowmax</text><line x1="200.0" y1="308.0" x2="224.0" y2="308.0" stroke="#9a9a9a" stroke-width="2" stroke-dasharray="4 3"/><text x="230.0" y="308.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">标准 online softmax 的 m：rescale 8 次</text><line x1="470.0" y1="308.0" x2="494.0" y2="308.0" stroke="#2a78d6" stroke-width="2"/><text x="500.0" y="308.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">FA4 的 m：只 rescale 2 次</text><text x="70.0" y="332.0" font-size="11" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">不 rescale 时继续用旧的 m，此时 e<tspan baseline-shift="super" font-size="72%">S − m</tspan> 最大也只到 2<tspan baseline-shift="super" font-size="72%">8</tspan> = 256，不会溢出；最后统一除以 ℓ<tspan baseline-shift="sub" font-size="72%">final</tspan>，结果依然正确。示意数据</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
有条件的 rescale 大幅减少 rescale 次数
</center>

## Backward pass

### Roofline 分析

为简化 shared memory 的估算，假设 $$M = N = d = 128$$：

- **MMA 计算**：backward 每次迭代有 5 个 MMA，各需 $$2MNd$$ 次浮点运算：

    $$T_{MMA} = \frac{10MNd}{8192} \text{ cycles}$$

- **Shared memory 访存**：5 个 MMA 中，$$S^T = KQ^T$$、$$dP^T = VdO^T$$、$$dQ = dSK$$ 三个是 SS，$$dV = P^TdO$$ 和 $$dK = dS^TQ$$ 两个是 TS。SS MMA 共读取 $$2Md + 3Nd + MN$$ 个元素，TS MMA 共读取 $$2Md$$ 个元素。此外，中间梯度 dS 要以 BF16 写入 shared memory（$$MN/64$$ cycles），dQ 要以 FP32 写入 shared memory 后再由 TMA 读出做规约（$$Md/16$$ cycles）。合计

    $$T_{smem} = \frac{4Md + 3Nd + MN}{64} + \frac{MN}{64} + \frac{Md}{16} \text{ cycles}$$

- **指数运算**：和 forward 一样，$$T_{exp} = \frac{MN}{16}$$ cycles。

| 资源（cycles） | 1-CTA（$$M=128$$） | 2-CTA（$$M=256$$） |
| --- | --- | --- |
| MMA 计算 | 2560 | 2560 |
| Shared memory（MMA 操作数） | 2048 | 1536 |
| Shared memory（写 dS） | 256 | 256 |
| Shared memory（dS 的 DSMEM 交换） | 0 | 384 |
| Shared memory（写 + 读 dQ） | 1024 | 512 |
| **Shared memory 合计** | **3328** | **2688** |
| 指数运算 | 1024 | 1024 |

和 forward 不同，backward 的主要瓶颈是 **shared memory 带宽**：1-CTA 下 shared memory 访存比 MMA 计算多约 30%。换成 2-CTA 后（M = 256，N = d = 128，dQ 的 MMA 例外，为 M = N = 128、d = 256），只多约 5%。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 322" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="Backward 每次迭代的 roofline 估算" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4bwdroof" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4bwdroof" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">Backward 每次迭代的 roofline 估算</text><line x1="70.0" y1="238.0" x2="740.0" y2="238.0" stroke="#bbbbbb" stroke-width="1"/><text x="62.0" y="238.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">0</text><line x1="70.0" y1="188.4" x2="740.0" y2="188.4" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="188.4" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">1000</text><line x1="70.0" y1="138.7" x2="740.0" y2="138.7" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="138.7" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">2000</text><line x1="70.0" y1="89.1" x2="740.0" y2="89.1" stroke="#eeeeee" stroke-width="1"/><text x="62.0" y="89.1" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">3000</text><text x="62.0" y="32.0" font-size="10" fill="#808080" text-anchor="end" font-weight="normal" dominant-baseline="middle">cycles</text><rect x="153.5" y="110.9" width="54.0" height="127.1" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>1-CTA（M = 128），MMA 计算：2560 cycles</title></rect><text x="180.5" y="100.9" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">2560</text><rect x="209.5" y="72.8" width="54.0" height="165.2" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>1-CTA（M = 128），Shared memory：3328 cycles</title></rect><text x="236.5" y="62.8" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">3328</text><rect x="265.5" y="187.2" width="54.0" height="50.8" rx="4" fill="#1baf7a" stroke="none" stroke-width="1" ><title>1-CTA（M = 128），指数运算：1024 cycles</title></rect><text x="292.5" y="177.2" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1024</text><text x="237.5" y="256.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1-CTA（M = 128）</text><rect x="488.5" y="110.9" width="54.0" height="127.1" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ><title>2-CTA（M = 256），MMA 计算：2560 cycles</title></rect><text x="515.5" y="100.9" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">2560</text><rect x="544.5" y="104.6" width="54.0" height="133.4" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ><title>2-CTA（M = 256），Shared memory：2688 cycles</title></rect><text x="571.5" y="94.6" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">2688</text><rect x="600.5" y="187.2" width="54.0" height="50.8" rx="4" fill="#1baf7a" stroke="none" stroke-width="1" ><title>2-CTA（M = 256），指数运算：1024 cycles</title></rect><text x="627.5" y="177.2" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">1024</text><text x="572.5" y="256.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">2-CTA（M = 256）</text><rect x="70.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="90.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">MMA 计算</text><rect x="220.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="240.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">Shared memory</text><rect x="370.0" y="275.0" width="14.0" height="14.0" rx="3" fill="#1baf7a" stroke="none" stroke-width="1" ></rect><text x="390.0" y="282.0" font-size="11" fill="#404040" text-anchor="start" font-weight="normal" dominant-baseline="middle">指数运算</text><text x="70.0" y="306.0" font-size="11" fill="#808080" text-anchor="start" font-weight="normal" dominant-baseline="middle">Shared memory 是瓶颈：1-CTA 比 MMA 多约 30%，2-CTA 降到只多约 5%（N = d = 128）</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
Backward 的 roofline 估算（cycles）
</center>

### 新的流水线：重叠 matmul 和 softmax

Backward 的 5 个 MMA 分别是：重计算 S，以及由 $$QK$$ 产生的两个梯度（dQ 和 dK）和由 $$PV$$ 产生的两个梯度（dP 和 dV）。

V3 的累加器放在寄存器里，寄存器资源有限，这给执行顺序带来了很强的约束，实际上把计算图串行化成了 S、dP、dV、dQ、dK 的顺序，只有 TMA 加载能明显地提前进行。除此之外，算法和 V2/V3 类似：沿 KV 的 seqlen 维度迭代，计算相对 forward 转置过的值（因为 dV 和 dK 的计算要从 tensor memory 读取其中一个操作数），dQ 通过原子加累加。

V4 借助 TMEM 可以采用更多样的调度，让 MMA 和非 MMA 运算充分重叠。和 forward 一样，目标是隐藏 softmax 的延迟。V3 中 softmax 只和 dP 的 MMA 重叠；而在 Blackwell 上，至少需要两个 MMA 同时运行，V4 用的是上一轮迭代的 dQ 和 dK 的 MMA。

这需要仔细管理加载、MMA、计算和规约之间的 shared memory 和 tensor memory 资源。tensor memory 放不下 5 个累加器分块：最多只能放 4 个 $$128 \times 128$$ 的分块，而 dV 和 dK 需要持续累加，不能和别人共用空间。V4 的实现中，S 和 P 共用一块 tensor memory，dP、dS 和 dQ 共用另一块。

<!-- TODO: 插入论文中的 backward 计算图（Figure 2） -->

### 2-CTA backward：减少 shared memory 访存和全局原子加

即使改进了流水线，并且 10 个 GEMM 操作数中有 2 个常驻 tensor memory，剩下的 8 个 BF16 操作数仍然要从 shared memory 读取，shared memory 访存比 Tensor Core 计算多出约 30% 的耗时。为了进一步缓解这个瓶颈，V4 使用了 2-CTA MMA 模式：MMA 分块取 $$M = 256$$、$$N = K = 128$$，两个 CTA 合起来相当于一个更大的分块，每个 CTA 只加载和存放一半的操作数 B，只保留自己那一部分累加器。这样 B 的 shared memory 访存大约减半。

**dQ 规约轴的冲突**：backward 中每个 CTA 固定一个 KV 分块（外层循环在 N 个 CTA 间并行），内层循环遍历 M 方向的分块。dQ 是沿 KV seqlen 的规约，其 MMA 的规约维度是 $$N$$，在 2-CTA 模式下天然被切分到了两个 CTA 上；但 2-CTA MMA 只切分输出分块，不切分规约轴，每个 CTA 仍然需要自己那些行的完整规约。V4 的解决办法是：利用两个 CTA 在同一个 cluster 中的特点，通过 distributed shared memory（DSMEM）交换一半的 dS，把 dS 重新排布成沿非规约轴切分，每个 CTA 拥有 $$\frac{M}{2}$$ 行和完整的 $$2N$$ 规约。于是每个 CTA 的 dQ MMA 形状为 $$(\frac{M}{2}, 2N) \times (2N, d)$$，在 tensor memory 中累加一个 $$(\frac{M}{2}, d)$$ 的分块。

在 2-CTA 模式下，S、dP、dV、dK 的 MMA 使用 $$M = 256$$ 的分块，而 dQ 使用 $$M = 128$$ 但规约维度翻倍为 $$2N = 256$$。为了隐藏 DSMEM 的延迟，V4 还相对 1-CTA 版本重排了软件流水：先计算当前分块的 dP，再计算上一轮迭代分块的 dQ。此时 dQ 分块足够小，可以和 P 一起放进原来 S 占用的那块 tensor memory，不再像 1-CTA 模式那样让 dP 和 dQ 共用同一块区域。按照新的流水顺序，当前分块逐元素计算 dS 的同时，可以并行执行上一轮迭代分块的 dQ MMA。

<div style="text-align:center;margin:1.5rem 0 0.5rem"><svg viewBox="0 0 760 406" width="760" style="max-width:100%;height:auto;font-family:inherit" role="img" aria-label="2-CTA dQ step with DSMEM exchange" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ahfa4dsmem" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#808080"/></marker><pattern id="hpfa4dsmem" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ececec"/><line x1="0" y1="0" x2="0" y2="6" stroke="#d2d2d2" stroke-width="2"/></pattern></defs><text x="20.0" y="18.0" font-size="14" fill="#404040" text-anchor="start" font-weight="bold" dominant-baseline="middle">2-CTA backward 的 dQ 步骤：通过 DSMEM 交换一半 dS，让每个 CTA 拿到完整的规约维度</text><rect x="20.0" y="44.0" width="300.0" height="150.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="170.0" y="60.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">CTA 0（交换前）</text><rect x="60.0" y="78.0" width="100.0" height="46.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="110.0" y="101.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">上半 M/2 行</text><rect x="60.0" y="126.0" width="100.0" height="46.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" opacity="0.55"></rect><text x="110.0" y="149.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">下半 M/2 行</text><text x="110.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">自己的 dS（M × N）</text><text x="240.0" y="114.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">规约维度 N</text><text x="240.0" y="132.0" font-size="11" fill="#b4441a" text-anchor="middle" font-weight="bold" dominant-baseline="middle">只有一半</text><rect x="440.0" y="44.0" width="300.0" height="150.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="590.0" y="60.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">CTA 1（交换前）</text><rect x="480.0" y="78.0" width="100.0" height="46.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="530.0" y="101.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">上半 M/2 行</text><rect x="480.0" y="126.0" width="100.0" height="46.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" opacity="0.55"></rect><text x="530.0" y="149.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">下半 M/2 行</text><text x="530.0" y="184.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">自己的 dS（M × N）</text><text x="660.0" y="114.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">规约维度 N</text><text x="660.0" y="132.0" font-size="11" fill="#b4441a" text-anchor="middle" font-weight="bold" dominant-baseline="middle">只有一半</text><line x1="322.0" y1="100.0" x2="438.0" y2="100.0" stroke="#2a78d6" stroke-width="1.5" marker-end="url(#ahfa4dsmem)"/><line x1="438.0" y1="160.0" x2="322.0" y2="160.0" stroke="#eb6834" stroke-width="1.5" marker-end="url(#ahfa4dsmem)"/><text x="380.0" y="88.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">下半 dS →</text><text x="380.0" y="176.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">← 上半 dS</text><text x="380.0" y="130.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">DSMEM</text><rect x="20.0" y="214.0" width="300.0" height="150.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="170.0" y="230.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">CTA 0（交换后：负责上半 M/2 行）</text><rect x="50.0" y="254.0" width="100.0" height="70.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="100.0" y="289.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">N 列（自己）</text><rect x="152.0" y="254.0" width="100.0" height="70.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="202.0" y="289.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">N 列（对方）</text><text x="151.0" y="340.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">(M/2) × 2N：完整的规约维度</text><text x="151.0" y="356.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">dQ MMA：(M/2, 2N) × (2N, d)</text><rect x="440.0" y="214.0" width="300.0" height="150.0" rx="6" fill="#fbfbfb" stroke="#cccccc" stroke-width="1" ></rect><text x="590.0" y="230.0" font-size="12" fill="#404040" text-anchor="middle" font-weight="bold" dominant-baseline="middle">CTA 1（交换后：负责下半 M/2 行）</text><rect x="470.0" y="254.0" width="100.0" height="70.0" rx="4" fill="#eb6834" stroke="none" stroke-width="1" ></rect><text x="520.0" y="289.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">N 列（自己）</text><rect x="572.0" y="254.0" width="100.0" height="70.0" rx="4" fill="#2a78d6" stroke="none" stroke-width="1" ></rect><text x="622.0" y="289.0" font-size="11" fill="#ffffff" text-anchor="middle" font-weight="bold" dominant-baseline="middle">N 列（对方）</text><text x="571.0" y="340.0" font-size="11" fill="#404040" text-anchor="middle" font-weight="normal" dominant-baseline="middle">(M/2) × 2N：完整的规约维度</text><text x="571.0" y="356.0" font-size="10" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">dQ MMA：(M/2, 2N) × (2N, d)</text><text x="380.0" y="390.0" font-size="11" fill="#808080" text-anchor="middle" font-weight="normal" dominant-baseline="middle">每个 CTA 只负责一半 dQ 分块 → 全局 atomicAdd 的次数减半；颜色表示 dS 原来属于哪个 CTA</text></svg></div>
<center style="font-size:14px;color:#C0C0C0;">
2-CTA backward 中通过 DSMEM 交换 dS
</center>

**dQ 原子加减半**：这种 dQ 分解还有一个附带的好处：全局原子规约的次数减半。原子更新会引入不确定性，而且每次内循环迭代都要执行，开销很大。现在每个 CTA 只写一半的 dQ 分块，原子规约次数也只有 1-CTA 版本的一半。

### 确定性 backward

Backward 在全局内存中做跨 CTA 的规约（一般是 dQ，GQA 下还有 dK、dV），会导致梯度计算结果不确定。为了保证可复现、方便训练中的调试（例如强化学习场景），V4 也提供了确定性执行模式。

标准做法是用信号量锁把全局规约串行化：每个写同一个 dQ 分块的 CTA 按预定顺序获取锁，完成规约后递增信号量来释放锁。这种做法有两个性能开销：一是为了保证 acquire-release 语义，需要发出 memory fence 让信号量的写入全局可见；二是每个 CTA 都要等待前面写同一 dQ 分块的 CTA 完成，会产生停顿。在负载不均衡的情况下，CTA 顺序选得不好会严重拖慢性能。

V4 的做法是：在 head 和 batch 维度上做 CTA swizzling 来减少停顿（范围以不超过 L2 cache 容量为限）。对 causal mask，还会按降序启动 KV 分块，从对角线开始按升序遍历 query 分块，并按 query 分块下标降序安排 dQ 的规约。这种"最短处理时间优先"（SPT，shortest-processing-time-first）的调度保证了没有 CTA 会在第一次写 dQ 时被阻塞。

## 调度

在 causal mask 或变长序列（varlen）等场景下，Attention kernel 天然存在负载不均衡：不同的 worktile 主循环长度不同。而 SM 处理分块的顺序是可以选择的。V4 借用了并行机调度中经典的**最长处理时间优先**（LPT，longest-processing-time-first）思想。这一方法适用于所有 GPU 架构，在 Hopper 上也验证了对 V3 有提升。

**Causal mask 下的 LPT**：标准的 grid 是 (mblocks, heads, batches)，按从左到右递增的顺序计算。但对角线以上的分数都被 mask 掉了，所以对固定的 head 和 batch，SM 实际上是从最短到最长处理 worktile，效率很低。而简单地按 LPT 排序也不理想：不同 batch 之间主循环的 KV 加载无法命中 L2 cache，先加载所有 KV head 也可能超出 L2 容量。V4 的做法是：batch 始终作为最外层维度，在 head 上做 swizzle，即把 head 分成不会撑爆 L2 的若干段，tile scheduler 依次按"段内的 head、逆序的 mblocks、段、batch"的顺序遍历 grid。对于 MQA/GQA，在改变 mblock 之前，先遍历一个 KV head 对应的所有 query head。在 H200 上实测，BF16、head dimension 128 时，MHA 获得 4%-8% 的提升，MQA（8 个 query head 共享一个 KV head）获得 7%-14% 的提升。

**变长序列下的 LPT**：varlen 场景下，不同 batch 之间的差异也会造成负载不均衡。例如 decode 时不同 batch 的 context 长度不同，混合 batch 或 continuous batching 中有的 batch 是 prefill、有的是 decode。标准的 varlen kernel 按递增顺序处理 batch，这个顺序可能非常不利于负载均衡。V4 会先启动一个预处理 kernel，按每个 worktile 的最长执行时间给 batch 排序，写出一个"虚拟 batch 下标到实际 batch 下标"的映射，Attention kernel 再按排序后的顺序遍历 batch。这份元数据可以缓存，排序本身不会带来性能损失。

## 语言与框架

V4 完全用 Python 中的 CuTe-DSL 编写，没有任何 CUDA C++ 代码。CuTe-DSL 编译器把 Python 源码 lower 到 PTX，再用 ptxas 生成 SASS。

- **表达能力不打折**：CuTe-DSL 的编程模型和 CUTLASS C++ 同构，保留了底层 GPU 编程的全部表达能力；需要时还可以直接嵌入 PTX，V4 就用了一些 CuTe-DSL API 尚未暴露的自定义 PTX 序列。
- **JIT 编译更快**：以往 FlashAttention 实现中复杂的 C++ 模板元编程让编译时间成了瓶颈，FA2 和 FA3 通常需要为不同的 Attention 变体预编译上百个 kernel。V4 的单个 kernel 编译时间：

| 实现 | Forward | Backward |
| --- | --- | --- |
| FlashAttention-3（C++ 模板） | 55 s | 45 s |
| FlashAttention-4（CuTe-DSL） | 2.5 s | 1.4 s |
| 加速比 | 22× | 32× |

- **灵活、门槛低**：已经有开发者在不修改核心框架的情况下，基于 V4 实现了 FlexAttention 和 block-sparse Attention。V4 把 block-sparse 模式、mask 策略、变长序列处理、任务调度等通用功能拆成相互正交、可以自由组合的原语，新的优化和特性可以惠及所有基于这个框架的 Attention 实现。

## 效果

<!-- TODO: 插入论文中的实验结果图（Fig. 4 - Fig. 7） -->

论文在 B200 上对比了 PyTorch 标准实现、FlashAttention-2、Triton（使用了 B200 专属指令）、Gluon（比 Triton 更底层的 GPU 编程语言）和 cuDNN（NVIDIA 针对 B200 优化的库）。FlashAttention-3 无法在 B200 上运行，所以没有参与对比。

| 对比对象 | FlashAttention-4（BF16）的加速比 |
| --- | --- |
| cuDNN 9.13 | forward 约 1.1-1.3× |
| Triton | forward 约 2.1-2.7× |

- 最高达到 1613 TFLOPs/s，约为 B200 理论峰值的 71%；
- 对于中长序列（4k 及以上），V4 在不同 head dimension 和是否 causal 的设置下都稳定超过所有 baseline；causal 场景下的提升更大，论文将其归功于 LPT 调度；
- 在 DeepSeek V3 使用的 head dimension (192, 128) 配置下，causal forward 同样优于 cuDNN；
- Backward 在长序列和 causal 场景下都有稳定的加速，体现了 2-CTA backward 的效果；
- 确定性 backward 经过 swizzling 和调度优化后，速度最高能达到非确定性 1-CTA backward 的 75%。

论文也提到，在 V4 首次发布之后，新版本的 cuDNN 已经吸收了文中的很多技术，性能和 V4 相当。

Benchmark 设置：

- seqlen 取 1k、2k、……、32k，并调整 batch size，使总 token 数固定为 32k；
- hidden dimension 为 2048，head dimension 为 64 或 128（对应 32 或 16 个 head）；(192, 128) 配置使用 16 个 head，query 维度 192，key/value 维度 128；
- forward 的 FLOPs 按 $$4 \cdot seqlen^2 \cdot head\_dim \cdot num\_heads$$ 计算，加 causal mask 时除以 2；backward 的 FLOPs 按 forward 的 2.5 倍计算。

## 参考

- Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451). 2026.
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608). 2024.
- Tri Dao. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). 2023.
- Tri Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
