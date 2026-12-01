# 1. 优化问题与最优性条件

本章定义全书使用的标准问题形式、一阶与二阶最优性条件，以及 nlopt4r 各求解器族报告的收敛量。后续各章在这些定义上给出具体算法。

## 1.1 问题形式

nlopt4r 的全部入口函数执行最小化。最大化问题通过取负的目标函数与导数实现。

| 问题类 | 标准形式 | 主要入口 |
| --- | --- | --- |
| 无约束 | \\(\min f(x),\ x\in\mathbb R^n\\) | `minimize`、`local::lbfgs`、`local::newton_cg` |
| 箱约束 | \\(\min f(x),\ l\le x\le u\\) | `bounded::projected_gradient`、`derivative_free::*` |
| 非线性约束 | \\(\min f(x),\ h(x)=0,\ g(x)\ge 0\\) | `constrained::{sqp_with_restoration, augmented_lagrangian}` |
| 最小二乘 | \\(\min \tfrac12\|r(x)\|^2\\) | `least_squares::*` |
| 二次规划 | \\(\min \tfrac12 x^\top Hx+c^\top x,\ A_e x=b_e,\ A_i x\ge b_i\\) | `quadratic::*` |

后文统一使用以下记号：

- \\(f:\mathbb R^n\to\mathbb R\\) 为目标函数，\\(g=\nabla f(x)\\)，\\(H=\nabla^2 f(x)\\)；
- \\(h(x)\in\mathbb R^{m_e}\\) 为等式约束，\\(g(x)\in\mathbb R^{m_i}\\) 为不等式约束；
- 约束 Jacobian 的形状为“约束数 × 变量数”，每个约束占一行；
- 拉格朗日函数 \\(L(x,\mu,\lambda)=f(x)-\mu^\top h(x)-\lambda^\top g(x)\\)，乘子满足 \\(\lambda\ge 0\\)。

## 1.2 无约束一阶条件

点 \\(x^\ast\\) 为驻点，当且仅当 \\(g(x^\ast)=0\\)。nlopt4r 的梯度类求解器以

<div class="math">
$$
\|g(x_k)\|_2 \le \tau_g
$$
</div>

作为收敛判据，其中 \\(\tau_g\\) 由 `StopOptions::gradient_tolerance` 给出，默认值 \\(10^{-6}\\)。报告的 `Solution::gradient_norm` 字段存放该范数，`termination_reason` 记录停止判据。

## 1.3 箱约束与梯度映射

箱约束的可行域为闭区间盒 \\(\mathcal B=\prod_i [l_i,u_i]\\)，投影算子为

<div class="math">
$$
P(x)_i=\min\bigl(u_i,\max(l_i,x_i)\bigr).
$$
</div>

一阶箱约束驻点由单位步梯度映射

<div class="math">
$$
G(x)=x-P\bigl(x-g(x)\bigr)
$$
</div>

刻画：\\(G(x)=0\\) 与下列条件等价：

- 内点坐标：\\(g_i(x)=0\\)；
- 下界处 \\(x_i=l_i\\)：\\(g_i(x)\ge 0\\)；
- 上界处 \\(x_i=u_i\\)：\\(g_i(x)\le 0\\)；
- 固定坐标 \\(l_i=u_i\\)：条件自动成立。

`bounded::projected_gradient` 报告的 `gradient_norm` 即 \\(\|G(x)\|_2\\)，函数 `bounded::projected_gradient_norm` 单独计算该量。该映射依赖变量单位与箱宽，其数值与无约束梯度范数属于两类量。

## 1.4 等式与不等式约束

对标准形式 \\(\min f(x)\\)，\\(h(x)=0\\)，\\(g(x)\ge 0\\)，Karush–Kuhn–Tucker（KKT）条件为

<div class="math">
$$
\nabla f(x)-\nabla h(x)^\top\mu-\nabla g(x)^\top\lambda=0,
$$
</div>
<div class="math">
$$
h(x)=0,\qquad g(x)\ge 0,\qquad \lambda\ge 0,\qquad \lambda_i g_i(x)=0\ \ (i=1,\dots,m_i).
$$
</div>

nlopt4r 把三类诊断量分别报告：

- 拉格朗日驻点范数 \\(\|\nabla_x L\|_2\\)，存入 `ConstrainedSolution::solution.gradient_norm`；
- 可行性偏差 \\(\max\bigl(\lVert h\rVert\_\infty,\ \lVert(-g)\_+\rVert\_\infty\bigr)\\)，存入 `constraint_violation`；
- 互补性 \\(\bigl(\sum_i \min(g_i,\lambda_i)^2\bigr)^{1/2}\\)，存入 `complementarity`。

收敛要求三类量同时满足容差：驻点范数使用 `gradient_tolerance`，可行性与互补性使用 `ConstrainedOptions::feasibility_tolerance`（默认 \\(10^{-6}\\)）。

## 1.5 最小二乘与二次规划

最小二乘的目标 \\(f(x)=\tfrac12\|r(x)\|^2\\) 具有梯度 \\(g(x)=J(x)^\top r(x)\\)，其中 \\(J\\) 为残差向量对变量的 Jacobian。驻点条件 \\(J^\top r=0\\) 在非零残差处同样可以成立；此时报告收敛，残差范数取正值。

二次规划的 KKT 系统由有效约束集给出。记有效不等式行下标集为 \\(\mathcal A(x)=\{i: A_i x=b_i\}\\)，一阶条件为

<div class="math">
$$
Hx+c-A_e^\top\mu-A_i^\top\lambda=0,\qquad \lambda\ge 0,\qquad \lambda_i(A_i x-b_i)=0.
$$
</div>

`quadratic::QuadraticSolution` 报告等式乘子、非负不等式乘子与最大约束偏差。

## 1.6 二阶条件

无约束情形下，驻点 \\(x^\ast\\) 为严格局部极小点的充分条件为 \\(H(x^\ast)\\) 正定。约束情形下，充分条件在有效约束的切空间上检验拉格朗日函数的二阶项。

nlopt4r 的两种精确等式方法（`NewtonLagrange`、`LagrangeSqp`）要求调用方提供拉格朗日 Hessian：

<div class="math">
$$
\nabla^2_{xx}L(x,\mu,\lambda)=\nabla^2 f(x)-\sum_j \mu_j\nabla^2 h_j(x)-\sum_i \lambda_i\nabla^2 g_i(x).
$$
</div>

稠密牛顿法（`DampedNewton`、`ModifiedNewton`）与稠密信赖域使用目标函数的 Hessian。其余方法读取一阶导数。

## 1.7 收敛报告的含义

`Solution::gradient_norm` 的语义随求解器族变化：

| 求解器族 | 报告的收敛量 |
| --- | --- |
| 无约束梯度/拟牛顿/信赖域 | \\(\|g\|_2\\) |
| 箱约束投影梯度 | \\(\|x-P(x-g)\|_2\\) |
| 非线性约束 | 拉格朗日驻点范数 \\(\|\nabla_x L\|_2\\) |
| 自适应 QR 最小二乘 | \\(\|D^{-1}J^\top r\|_2\\)，\\(D\\) 为 Jacobian 列范数构成的对角阵 |
| 标量搜索的错误检查点 | NaN（标量搜索读取目标值） |

一阶判据在给定容差内确认驻点，但不认证全局最优性。全局性结论需要独立证据，例如在有限候选集上的完整穷举、数学下界或外部证书；达到目标值只是搜索结局，不是这类证书。第 9 章与第 13 章分别给出全局搜索的报告字段与基准评估协议。

## 软件接口

- 报告结构 `Solution`、`Status`、`TerminationReason`：见[第 20 章](help-reference.md)。
- 箱约束与投影：见[第 16 章](help-local.md)与[第 21 章](help-extension.md)。
- 约束诊断与乘子：见[第 19 章](help-constrained.md)。
- docs.rs API：[`Objective`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/trait.Objective.html)、[`Evaluator`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/trait.Evaluator.html)、[`Bounds`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/problem/struct.Bounds.html)、[`Solution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.Solution.html)。

## 参考

- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006, Chapters 2, 12, 16.
- D. P. Bertsekas, *Nonlinear Programming*, 2nd ed., Athena Scientific, 1999, Chapter 3.
