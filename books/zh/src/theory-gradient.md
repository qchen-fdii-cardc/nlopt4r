# 3. 梯度类方法与共轭梯度

本章描述 nlopt4r 的三类一阶无约束方法：最速下降、归一化梯度与 Fletcher–Reeves 非线性共轭梯度。三者使用向量规模的工作区，常驻存储为 \\(O(n)\\)。

## 3.1 最速下降与归一化梯度

最速下降取

<div class="math">
$$
d_k=-g_k.
$$
</div>

归一化梯度取单位长度方向

<div class="math">
$$
d_k=-\frac{g_k}{\|g_k\|_2}.
$$
</div>

两种方向都满足下降条件 \\(g_k^\top d_k<0\\)。步长由 Armijo 回溯给出。在全书统一的平滑性与下水平集有界假设下，回溯最速下降的梯点列收敛到驻点。

![最速下降在二次目标上的折线](images/steepest-descent-zigzag.svg)

图 3-1 \\(f(x)=\tfrac12(x\_1^2+10x\_2^2)\\) 上的精确线搜索最速下降：相邻搜索方向满足 \\(g\_{k+1}^\top g\_k=0\\)，折线在两条坐标轴附近交替；虚线为从 \\(x\_0\\) 出发的牛顿步，二次目标上一次到达 \\(x^*\\)。教材第 3 章 3.1 节表 3.1 记录同类二次目标在多个起点上的迭代次数。

## 3.2 Fletcher–Reeves 共轭梯度

Fletcher–Reeves 方向为

<div class="math">
$$
d_k=-g_k+\beta_k d_{k-1},\qquad
\beta_k=\frac{\|g_k\|_2^2}{\|g_{k-1}\|_2^2}.
$$
</div>

实现细节：

- 每 \\(n+1\\) 次迭代执行一次重启，重启方向为 \\(-g_k\\)；
- 方向检查使用统一下降保护：若 \\(g_k^\top d_k\ge -10^{-12}\|g_k\|\|d_k\|\\)，方向替换为 \\(-g_k\\)。

重启参数 \\(n+1\\) 对二次目标给出有限步终止性质；对一般光滑目标，累积方向与梯度正交性的偏离由重启控制。

## 3.3 收敛速度与适用规模

| 方法 | 每步主工作 | 存储 | 典型收敛速度 |
| --- | --- | --- | --- |
| 最速下降 | 1 次梯度 + 线搜索 | \\(O(n)\\) | 线性；条件数大时缓慢 |
| 归一化梯度 | 1 次梯度 + 线搜索 | \\(O(n)\\) | 线性 |
| Fletcher–Reeves | 1 次梯度 + 线搜索 | \\(O(n)\\) | 一般为线性；二次目标有限步终止 |

三类方法读取解析梯度。`minimize` 的 `Method::{SteepestDescent, NormalizedGradient, FletcherReeves}` 对应以上三种算法；梯度容差判据见第 1 章。

## 3.4 回调与计数

每次外层迭代请求一次组合值/梯度评估，线搜索的每个试探点请求一次目标值。`EvaluationCounts::objective` 记录全部目标调用，`gradient` 记录组合调用次数。预算 `StopOptions::max_evaluations` 只限制目标调用，且计入拒绝的试探点。

## 软件接口

- `minimize` 与 `Method` 枚举：见[第 16 章](help-local.md)。
- 回调接口：见[第 15 章](help-callbacks.md)。
- docs.rs API：[`minimize`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/fn.minimize.html)、[`Method`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/enum.Method.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 3 章。
- R. Fletcher, C. M. Reeves, “Function minimization by conjugate gradients,” *Computer Journal* 7 (1964), 149–154.
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapter 5.
