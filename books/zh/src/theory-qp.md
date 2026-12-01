# 10. 二次规划

二次规划在凸二次目标与线性约束下求解。nlopt4r 的 `quadratic` 模块提供有效集方法、第一阶段可行点搜索与等式约束的直接 KKT 求解。

## 10.1 模型

模型形式为

<div class="math">
$$
\min_x\ \tfrac12 x^\top Hx+c^\top x
\quad\text{s.t.}\quad
A_e x=b_e,\quad A_i x\ge b_i,
$$
</div>

其中 \\(H\\) 为对称半正定矩阵，校验阈值为

<div class="math">
$$
\lambda_{\min}(H)\ge-10^{-10}\,(1+\|H\|).
$$
</div>

全部数组的有限性与形状在求解入口校验：无约束矩阵的形状为 \\(0\times n\\)。

## 10.2 KKT 系统与有效集

给定有效集 \\(\mathcal A\\)（等式行与起作用的不等式行），KKT 系统为

<div class="math">
$$
\begin{bmatrix}
H & -A_{\mathcal A}^\top\\
A_{\mathcal A} & 0
\end{bmatrix}
\begin{bmatrix}
d\\ \nu
\end{bmatrix}
=
\begin{bmatrix}
-c-Hx\\ b_{\mathcal A}-A_{\mathcal A}x
\end{bmatrix}.
$$
</div>

有效集迭代：

1. 解 KKT 系统得到步长 \\(d\\) 与乘子 \\(\nu\\)；
2. 沿 \\(d\\) 检查不等式行：出现阻挡行（\\(A_i(x+\alpha d)=b_i\\) 先到达）时加入有效集；
3. 不含阻挡行时更新 \\(x\\)；检查不等式乘子的符号，移除乘子为负的行；
4. 有效集稳定且全部条件满足时终止，判据为 KKT 容差。

等式乘子与不等式乘子分别存入报告；活动集之外的不等式行乘子取零。

![有效集迭代的几何](images/qp-active-set.svg)

图 10-1 可行域 \\(x\_1\ge0\\)、\\(x\_2\ge0\\)、\\(x\_1+x\_2\le3\\) 与目标 \\(\tfrac12\lVert x-(3.4,1.2)\rVert^2\\)：从 \\(x^0\\) 出发的步长在阻挡约束 \\(x\_1+x\_2=3\\) 上的阻挡点加入有效集，随后沿该约束移动到 \\(x^*=(3,0.8)\\)；细线为目标的等值线。教材第 11 章 11.2 节给出有效集方法的步长公式与算法步骤。

## 10.3 第一阶段

初始点不可行时，第一阶段求解辅助问题：引入标量 \\(t\\)，

<div class="math">
$$
\min\ t
\quad\text{s.t.}\quad
A_e x=b_e,\quad A_i x+t\ge b_i,\quad t\ge0,
$$
</div>

初始 \\(t=\text{violation}(x_0)+1\\)。辅助问题收敛后，\\(t\le\tau_g\\) 表示原问题可行，第一阶段解的前 \\(n\\) 个分量作为主求解起点。辅助问题迭代用尽或 \\(t\\) 高于容差时返回 `Infeasible` 或对应错误。

两个阶段各自使用 `StopOptions::max_iterations`，共享严格目标预算 `max_evaluations`。返回的迭代计数覆盖主求解。

## 10.4 奇异与冗余系统

线性系统求解按以下顺序进行：

1. 方阵系统尝试全主元 LU；残差满足 \\(10^{-10}(1+\|b\|)\\) 时采用该解；
2. 其余情形使用 SVD 最小范数解，截断阈值为 \\(10^{-12}\max(\|A\|,1)\\)；
3. 解的残差超过 \\(10^{-7}(1+\|b\|)\\) 时返回 `SingularSystem`。

该顺序覆盖冗余一致约束、秩亏 KKT 矩阵与无解系统；无界平坦方向与一般线性规划由 `SingularSystem` 或 `Infeasible` 显式报告。

## 10.5 等式约束直接求解

`quadratic::equality_constrained(h, c, a, b)` 对等式约束模型组装一次 KKT 系统并求解：

- 返回 `QuadraticSolution`，迭代计数为 1；
- 报告乘子满足 \\(Hx+c-A^\top\mu=0\\)；
- 约束不一致或数值不可解时返回错误。

该入口用于单次 KKT 求解，目标评估计数记为 1。

## 软件接口

- `QuadraticProgram`、`minimize`、`equality_constrained`：见[第 18 章](help-ls-qp.md)。
- `QuadraticSolution` 字段与 KKT 诊断：见[第 20 章](help-reference.md)。
- 约束乘子的符号约定：见[第 1 章](theory-problem.md)。
- docs.rs API：[`quadratic`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/index.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 11 章。
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapter 16.
- P. E. Gill, W. Murray, M. H. Wright, *Practical Optimization*, Academic Press, 1981.
