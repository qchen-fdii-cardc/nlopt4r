# 5. 信赖域方法

信赖域方法在当前点的球形邻域内最小化二次模型，并以实际下降与模型预测的比值调节邻域半径。nlopt4r 提供稠密谱方法（`trust_region::minimize`）与矩阵自由的 Steihaug 截断共轭梯度方法（`local::trust_region_cg`）。

## 5.1 二次模型与子问题

在当前点 \\(x_k\\)，二次模型为

<div class="math">
$$
q_k(d)=g_k^\top d+\tfrac12 d^\top H_k d,
$$
</div>

子问题为

<div class="math">
$$
\min_{d}\ q_k(d)\quad \text{s.t.}\quad \|d\|_2\le \Delta_k.
$$
</div>

全局最优解 \\(d^\ast\\) 满足

<div class="math">
$$
(H_k+\lambda I)d^\ast=-g_k,\qquad H_k+\lambda I\succeq 0,\qquad \lambda\ge 0,\qquad \lambda(\|d^\ast\|-\Delta_k)=0.
$$
</div>

当 \\(H_k\\) 不定且 \\(g_k\\) 与最小特征子空间正交时，解位于边界，对应“硬情形”。稠密实现通过对称特征分解与乘子搜索覆盖该情形。

![信赖域子问题的几何](images/trust-region-geometry.svg)

图 5-1 \\(g=(3,2.4)\\)、\\(H=\operatorname{diag}(1,4)\\)、\\(\Delta=1.5\\) 的子问题：\\(q\\) 的无约束极小点（空心点）位于圆外，解 \\(d^*\\) 位于边界，乘子 \\(\lambda\approx1.106\\)；细线为 \\(q\\) 的等值线，虚线为边界切线。教材第 6 章 6.1 节与 6.3 节讨论同一子问题的内部解、边界解与乘子。

## 5.2 稠密谱求解器

`trust_region::subproblem(g, H, radius)` 直接求解上述子问题：

- 对 \\(H\\) 作对称特征分解 \\(H=Q\Lambda Q^\top\\)；
- 在特征坐标下构造满足最优性条件的位移与乘子；
- 乘子 \\(\lambda\ge 0\\) 的搜索覆盖正定、半正定与不定三种情形；
- 返回 `TrustRegionStep { step, value, multiplier }`，其中 `value` 为模型改变量 \\(q(d)\\)，`multiplier` 为 \\(\lambda\\)。

该函数独立于目标函数与预算系统，可单独调用，存储 \\(O(n^2)\\)，特征分解 \\(O(n^3)\\)。

## 5.3 稠密外层迭代

`trust_region::minimize` 的外层规则：

1. 计算 \\(g_k\\)，检查梯度容差；
2. 调子问题得到步 \\(d_k\\) 与预测下降 \\(q_k(d_k)\\)；
3. 计算比值

<div class="math">
$$
\rho_k=\frac{f(x_k)-f(x_k+d_k)}{-q_k(d_k)};
$$
</div>

4. 接受条件为 \\(\rho_k>\tau_a\\)，默认 \\(\tau_a=0.15\\)；
5. 半径更新：\\(\rho_k\le\tau_a\\) 时 \\(\Delta\leftarrow\Delta/2\\)；\\(\rho_k\ge0.75\\) 且 \\(\|d_k\|\ge0.99\Delta\\) 时 \\(\Delta\leftarrow\min(2\Delta,\Delta_{\max})\\)；
6. 拒绝的试探点保持当前迭代点。

默认参数：初始半径 1，最大半径 2，接受阈值 0.15。

## 5.4 Steihaug 截断共轭梯度

`local::steihaug` 用共轭梯度近似最小化 \\(q(p)\\)，约束 \\(\|p\|\le\Delta\\)：

- 残差范数降至初值的给定比例时停止（`ResidualTolerance`）；
- 正曲率方向触及边界时，在 \\(\|p+\tau d\|=\Delta\\) 的正根处截断（`Boundary`）；
- 出现非正曲率时，比较两个边界端点，取模型值较低者（`NegativeCurvature`）；
- 内层迭代达到上限时返回当前近似步（`MaxIterations`）。

`SteihaugStep` 报告步长、模型改变量、内层迭代数、Hessian 乘积次数与终止类型。默认内层容差 0.1，内层迭代上限 100（有效上限取 \\(\min(100,n)\\)）。

## 5.5 矩阵自由外层迭代

`local::trust_region_cg` 的外层规则与稠密版本一致，半径调节参数为：

- 接受阈值 \\(\tau_a=0.1\\)；
- \\(\rho_k<0.25\\) 时 \\(\Delta\leftarrow\Delta/4\\)；
- \\(\rho_k>0.75\\) 且步在边界或负曲率方向终止时 \\(\Delta\leftarrow\min(2\Delta,\Delta_{\max})\\)，默认 \\(\Delta_{\max}=100\\)。

该方法读取梯度与 Hessian-向量乘积，工作区 \\(O(n)\\)。零梯度起点的终止判据为一阶驻点；隐藏负曲率由稠密谱方法识别。

## 5.6 预算与计数

外层每次迭代请求一次组合值/梯度评估；拒绝的试探点计入目标预算。`EvaluationCounts::subproblem` 记录子问题求解次数，`hessian` 记录 Hessian-向量乘积次数（矩阵自由版本）。Hessian 乘积与子问题迭代属于独立计数类别。

## 软件接口

- `trust_region::{minimize, subproblem, TrustRegionOptions}`：见[第 16 章](help-local.md)。
- `local::{trust_region_cg, steihaug, SteihaugOptions, TrustRegionCgOptions}` 与 `HessianVector` 特征：见[第 16 章](help-local.md)。
- 选项默认值汇总：见[第 20 章](help-reference.md)。
- docs.rs API：[`trust_region`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/trust_region/index.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 6 章。
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapter 4.
- T. Steihaug, “The conjugate gradient method and trust regions in large scale optimization,” *SIAM J. Numer. Anal.* 20 (1983), 626–637.
