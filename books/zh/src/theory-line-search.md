# 2. 线搜索与标量搜索

线搜索为一维子问题选择步长。nlopt4r 提供两类搜索：沿给定下降方向的 Armijo 回溯（`line_search::armijo`），以及强 Wolfe 条件搜索（`local::wolfe::strong_wolfe`）。标量搜索在有限闭区间上最小化单变量函数。本章给出条件、实现参数与报告字段。

## 2.1 下降方向与 Armijo 条件

对光滑目标 \\(f\\)，方向 \\(d\\) 为下降方向的条件为

<div class="math">
$$
g^\top d\lt 0.
$$
</div>

Armijo 回溯从初值 \\(\alpha_0=1\\) 开始，依次尝试 \\(\alpha_k=\alpha_0\kappa^k\\)，接受满足

<div class="math">
$$
\phi(\alpha)\le \phi(0)+c_1\,\alpha\,\phi'(0),\qquad \phi(\alpha)=f(x+\alpha d)
$$
</div>

的步长。默认参数为 \\(c_1=0.2\\)，收缩因子 \\(\kappa=0.5\\)，试探上限 60 次。

回溯在下列情形返回显式错误：

- 方向满足 \\(g^\top d\ge 0\\)：`Error::InvalidInput`；
- 试探次数用尽：`Error::LineSearchFailed { evaluations, last_step }`，其中 `evaluations` 为实际试探次数，`last_step` 为最后一次步长；
- 试探点出现非有限值或回调错误：对应错误原样上抛。

接受时返回 `Step { alpha, value, evaluations }`，`value` 为接受点的目标值。`armijo` 在入口处自行计算原点梯度，调用方提供方向与参数。

![Armijo 回溯的接受区间](images/line-search-armijo.svg)

图 2-1 Armijo 回溯的接受区间：\\(\phi(\alpha)=1-3\alpha+3\alpha^2\\)，\\(c\_1=0.2\\)。虚线为线性上界 \\(\phi(0)+c\_1\alpha\phi^\prime(0)\\)，浅色带覆盖 \\(\alpha\in[0,0.8]\\)；\\(\alpha=0.5\\) 的试探点在曲线上，\\(\alpha=1\\) 的试探点位于切线上方。教材第 2 章 2.2 节用同一不等式组织非精确线搜索。

## 2.2 强 Wolfe 条件

强 Wolfe 搜索同时要求充分下降与曲率条件：

<div class="math">
$$
\phi(\alpha)\le \phi(0)+c_1\alpha\phi'(0),\qquad |\phi'(\alpha)|\le c_2\,|\phi'(0)|,
$$
</div>

参数满足 \\(0<c_1<c_2<1\\)，默认 \\(c_1=10^{-4}\\)、\\(c_2=0.9\\)。

实现分两段：

1. 以初始步长 1 开始，按倍增扩展试探，直至找到一个包含可接受点的区间（bracketing）；
2. 在区间内部取中点（zoom），中点严格位于区间内部。

两段共享试探上限（默认 80 次，起点评估另计）。每次试探同时计算目标值与梯度；接受点的值与梯度存入 `StrongWolfeStep { alpha, value, gradient, evaluations }` 并供外层求解器复用。区间在中点精度内无法细分时返回 `LineSearchFailed`。

强 Wolfe 搜索用于 L-BFGS 与 Newton-CG 的外层步长；曲率条件为保持 BFGS 更新正定提供依据。

## 2.3 标量搜索

标量搜索在有限闭区间 \\([a,b]\\) 上最小化连续单峰函数，两种方法：

- 黄金分割（`ScalarMethod::GoldenSection`）：按比例 \\(\rho=(3-\sqrt5)/2\approx0.382\\) 收缩区间；
- 抛物线/布伦特插值（`ScalarMethod::Parabolic`）：带保护的抛物线插值，区间保护与黄金分割配合。

![黄金分割的两种收缩情形](images/line-search-golden.svg)

图 2-2 黄金分割的区间收缩：试探点取 \\(a+0.382(b-a)\\) 与 \\(a+0.618(b-a)\\)。情形 (1) 保留 \\([a,q]\\)，情形 (2) 保留 \\([p,b]\\)；两种情形都保留一个试探点供下一轮使用，区间长度乘以 \\(t\approx0.618\\)。教材第 2 章 2.1.1 节给出 \\(t\\) 的方程 \\(t^2=1-t\\)（式 (2.6)）与完整算法步骤。

停止判据为区间宽度满足混合容差

<div class="math">
$$
b-a\le \tau_{\text{abs}}+\tau_{\text{rel}}\max(|x|,1),
$$
</div>

默认 \\(\tau_{\text{abs}}=10^{-8}\\)，\\(\tau_{\text{rel}}=\sqrt{\varepsilon_{\text{machine}}}\\)。`ScalarOptions::interval_tolerance` 保存这两个参数，`StopOptions` 提供迭代与目标评估预算。

`minimize_scalar` 为便捷入口，参数为容差（绝对值）、迭代上限与方法；`minimize_scalar_with_options` 接受完整的 `ScalarOptions`，支持严格目标预算。

标量方法的数学假设为区间上的连续单峰性。区间判据与全局多峰最优性属于两类结论。

## 2.4 报告字段

| 类型 | 字段 | 含义 |
| --- | --- | --- |
| `Step` | `alpha` | 接受的步长 |
| `Step` | `value` | 接受点目标值 |
| `Step` | `evaluations` | 试探次数 |
| `StrongWolfeStep` | `alpha`、`value`、`gradient` | 接受点步长、目标值、解析梯度 |
| `StrongWolfeStep` | `evaluations` | 组合值/梯度回调次数（起点另计） |
| `ScalarSolution` | `x`、`value`、`bracket` | 最优点、目标值、剩余区间 |
| `ScalarSolution` | `status`、`termination_reason` | 区间收敛或预算/迭代停止 |
| `ScalarSolution` | `evaluations` | 目标调用计数（舍入端点评估） |

## 2.5 参数默认值

| 参数结构 | 字段 | 默认值 | 有效范围 |
| --- | --- | --- | --- |
| `ArmijoOptions` | `initial_step` | 1 | 正有限 |
| `ArmijoOptions` | `contraction` | 0.5 | \\((0,1)\\) |
| `ArmijoOptions` | `sufficient_decrease` | 0.2 | \\((0,1)\\) |
| `ArmijoOptions` | `max_iterations` | 60 | 正整数 |
| `StrongWolfeOptions` | `sufficient_decrease` | \\(10^{-4}\\) | \\(0<c_1<c_2\\) |
| `StrongWolfeOptions` | `curvature` | 0.9 | \\(c_1<c_2<1\\) |
| `StrongWolfeOptions` | `initial_step` / `maximum_step` | 1 / \\(10^{20}\\) | 正有限且初值不超过上限 |
| `StrongWolfeOptions` | `max_evaluations` | 80 | 正整数 |
| `ScalarOptions` | `interval_tolerance` | \\(10^{-8}+\sqrt{\varepsilon}\,\vert x\vert\\) | 非负且不同时为零 |

## 软件接口

- `line_search::{armijo, minimize_scalar, minimize_scalar_with_options}`：见[第 16 章](help-local.md)。
- `Step`、`StrongWolfeStep` 与失败错误的恢复：见[第 20 章](help-reference.md)。
- docs.rs API：[`line_search`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/line_search/index.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 2 章。
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapter 3.
- R. P. Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall, 1973.
