# 11. 非线性约束优化

非线性约束求解器在标准形式

<div class="math">
$$
\min f(x)\quad\text{s.t.}\quad h(x)=0,\quad g(x)\ge 0
$$
</div>

上工作，拉格朗日函数与 KKT 条件见第 1.4 节。nlopt4r 提供四类入口：带恢复的 SQP、旧版 SQP、精确等式方法（Newton–Lagrange 与 Lagrange SQP）与 PHR 增广拉格朗日。

## 11.1 SQP 模型与有效集子问题

在迭代点 \\(x_k\\)，SQP 用二次模型与线性化约束构造子问题：

<div class="math">
$$
\min_d\ \tfrac12 d^\top B_k d+g_k^\top d
\quad\text{s.t.}\quad
h(x_k)+J_h d=0,\quad g(x_k)+J_g d\ge0.
$$
</div>

子问题由 `quadratic::minimize` 求解，有效集方法给出步长 \\(d_k\\) 与乘子估计。子问题需要可行线性化；线性化不可行时，旧版 SQP 返回 `Infeasible`，带恢复入口进入恢复阶段。

Hessian 模型 \\(B_k\\) 采用 Powell 阻尼 BFGS 更新。记

<div class="math">
$$
\theta=\begin{cases}
1, & s^\top y\ge0.2\,s^\top B s,\\
\dfrac{0.8\,s^\top B s}{s^\top B s-s^\top y}, & \text{其他},
\end{cases}
$$
</div>

更新为

<div class="math">
$$
B_{k+1}=B_k+\frac{zz^\top}{s^\top z}-\frac{(B_k s)(B_k s)^\top}{s^\top B_k s},
\qquad z=\theta y+(1-\theta)B_k s.
$$
</div>

乘子按步长插值：

<div class="math">
$$
\mu_{k+1}=(1-\alpha_k)\mu_k+\alpha_k\mu_k^{\text{QP}},\qquad
\lambda_{k+1}=(1-\alpha_k)\lambda_k+\alpha_k\lambda_k^{\text{QP}}.
$$
</div>

线搜索使用 \\(l_1\\) 精确罚函数

<div class="math">
$$
\phi_\pi(x)=f(x)+\pi\,\ell_1(x),\qquad
\ell_1(x)=\sum_j|h_j(x)|+\sum_i\max(0,-g_i(x)),
$$
</div>

罚参数满足 \\(\pi\ge\max(\lVert\mu\rVert\_\infty,\lVert\lambda\rVert\_\infty)+1\\)，每步取当前乘子上界的对应值。

## 11.2 可行性恢复

`constrained::sqp_with_restoration` 在子问题不可行时执行约束专用恢复阶段。恢复目标为

<div class="math">
$$
\theta(x)=\tfrac12\Bigl(\|h(x)\|^2+\|\min(g(x),0)\|^2\Bigr).
$$
</div>

恢复迭代：

1. 取等式行与当前违反的不等式行组成残差与 Jacobian；
2. 解阻尼增广 QR 系统得到方向；
3. 对实际非线性目标 \\(\theta\\) 执行回溯；
4. 目标下降达到配置比例 `restoration_reduction`（默认 0.1）或可行性达到容差时结束恢复。

恢复结束时重置 Hessian 模型与乘子，继续同一 SQP。每次恢复记录 `RestorationEvent`：触发子问题错误、外层迭代号、恢复前后违反量、恢复迭代数与失败信息。子问题合成预算由 `max_subproblem_evaluations` 与 `max_subproblem_iterations` 控制；恢复迭代上限由 `max_restoration_iterations` 控制。

## 11.3 精确等式方法

`constrained::minimize` 的 `Method::NewtonLagrange` 与 `Method::LagrangeSqp` 处理等式约束子集。两类方法求解 KKT 方程组

<div class="math">
$$
\nabla_x L(x,\mu)=0,\qquad h(x)=0
$$
</div>

的牛顿步，拉格朗日 Hessian 由调用方提供。`LagrangeSqp` 对 Hessian 加入稳定项

<div class="math">
$$
\nabla^2_{xx}L+\tfrac{1}{3.1}\,J_h^\top J_h.
$$
</div>

线搜索的 merit 函数为

<div class="math">
$$
\psi(x,\mu)=\|\nabla_x L(x,\mu)\|^2+\|h(x)\|^2,
$$
</div>

乘子沿方向同步插值。不等式约束由这两类方法显式拒绝（`InvalidInput`）。

## 11.4 PHR 增广拉格朗日

`constrained::augmented_lagrangian` 使用 Powell–Hestenes–Rockafellar 乘子法。增广目标为

<div class="math">
$$
\Phi_\rho(x,\mu,\lambda)=f(x)-\mu^\top h(x)+\frac{\rho}{2}\|h(x)\|^2
+\frac{\bigl\|\max(0,\lambda-\rho g(x))\bigr\|^2-\|\lambda\|^2}{2\rho}.
$$
</div>

![二次罚函数的极小点路径](images/penalty-path.svg)

图 11-1 等式约束 \\(x\_1^2+x\_2^2=1\\) 与目标 \\((x\_1-2)^2+(x\_2-1)^2\\) 的二次罚函数极小点路径：\\(\rho\\) 依次取 0.25、0.5、1、4、16，\\(x(\rho)\\) 沿可行曲线逼近 \\(x^*=(0.894,0.447)\\)；无乘子更新时增广目标退化为该罚函数。教材第 9 章 9.1 节与 9.3 节分别给出外罚函数法与乘子法的推导，9.4 节给出 multphr.m 程序。

外层流程：

1. 内层 BFGS 最小化 \\(\Phi_\rho\\)，内层容差为 \\(0.1\,\tau_g\\)（下界 \\(10^{-12}\\)），迭代上限 `max_inner_iterations`（默认 1000）；
2. 乘子更新

<div class="math">
$$
\mu\leftarrow\mu-\rho\,h(x),\qquad
\lambda\leftarrow\max(0,\lambda-\rho\,g(x));
$$
</div>

3. 残差 \\(r=\max(\text{violation},\text{complementarity})\\) 在 \\(k\ge2\\) 且 \\(r>0.8\,r_{\text{prev}}\\) 时触发惩罚加倍；
4. 三类 KKT 诊断同时满足容差时收敛。

内层目标调用共享外层严格预算。初始罚参数由 `initial_penalty` 给出（默认 2）。

## 11.5 报告与恢复状态

四类入口报告 `ConstrainedSolution`：目标/迭代状态、等式与不等式乘子、约束违反量、互补性与内层迭代数。`sqp_with_restoration` 额外返回恢复事件列表；失败时 `SqpError` 携带完整的 `last_constrained` 检查点（含乘子）。

收敛判定同时检验驻点、可行性与互补性，三类量全部达标时 `solution.converged()` 为真。

## 软件接口

- `Constraints` 构造器与 `ConstrainedProblem` 特征：见[第 19 章](help-constrained.md)。
- `SqpOptions`、`SqpSolution`、`SqpError` 与 `RestorationEvent`：见[第 19 章](help-constrained.md)。
- 线搜索与预算：见[第 2 章](theory-line-search.md)与[第 12 章](theory-stopping.md)。
- docs.rs API：[`constrained`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/index.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 9 章与第 12 章。
- M. J. D. Powell, “A method for nonlinear constraints in minimization problems,” in *Optimization*, Academic Press, 1969.
- M. R. Hestenes, “Multiplier and gradient methods,” *J. Optim. Theory Appl.* 4 (1969), 303–320.
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapters 15, 18.
