# 7. 非线性最小二乘

最小二乘问题最小化残差平方和的一半：

<div class="math">
$$
f(x)=\tfrac12\|r(x)\|_2^2,\qquad r:\mathbb R^n\to\mathbb R^m.
$$
</div>

Jacobian \\(J(x)\in\mathbb R^{m\times n}\\) 的每一行对应一个残差。nlopt4r 提供两种 Levenberg–Marquardt 实现：旧版正规方程方法（`levenberg_marquardt`）与自适应 QR 方法（`levenberg_marquardt_with_options`）。

## 7.1 Gauss–Newton 与 LM 阻尼

Gauss–Newton 步解正规方程

<div class="math">
$$
J^\top J\,d=-J^\top r.
$$
</div>

Levenberg–Marquardt 加入阻尼项：

<div class="math">
$$
\bigl(J^\top J+\mu I\bigr)d=-J^\top r.
$$
</div>

![GN 步与 LM 阻尼步](images/least-squares-gn-lm.svg)

图 7-1 \\(f(x)=\tfrac12(x\_1^2+4x\_2^2)\\) 上从 \\(x\_0=(2,1)\\) 出发的三条方向：GN 步直达无约束极小点；\\(\mu=0.5\\) 与 \\(\mu=2\\) 的 LM 步缩短并向负梯度方向转动。教材第 7 章 7.2 节用阻尼参数调节步长与方向，7.3 节给出 lmm.m 程序。

旧版实现取

<div class="math">
$$
\mu=\max(\|r\|_2,10^{-12}),
$$
</div>

用稠密分解求解线性系统，随后执行 Armijo 回溯。该方法用于中等规模、条件数适中的残差系统。

## 7.2 自适应列缩放 QR 方法

自适应方法在缩放坐标下求解增广矩形系统。记 \\(D\\) 为 Jacobian 各列范数构成的对角阵（范数为零的列取 1），\\(z=Dd\\)，则每步解

<div class="math">
$$
\min_z\left\|
\begin{bmatrix}JD^{-1}\\ \sqrt{\mu}\,I\end{bmatrix}z-
\begin{bmatrix}-r\\ 0\end{bmatrix}
\right\|_2,
\qquad d=D^{-1}z.
$$
</div>

性质：

- Householder QR 与三角回代直接求解增广矩阵（\\((m+n)\times n\\)）；
- 正阻尼使增广系统列满秩，欠定与秩亏的残差系统同样得到步长；
- 每步计算 \\(D\\) 使用全部非零列范数，零列以 1 代替。

阻尼更新采用 Nielsen 三次规则。记实际下降与预测下降之比为 \\(\rho\\)，接受步时

<div class="math">
$$
\mu\leftarrow \mu\cdot\max\!\left(\tfrac13,\ 1-(2\rho-1)^3\right),
$$
</div>

并以 `minimum_damping` 为下界。拒绝步时阻尼按 \\(2,4,8,\dots\\) 增长，每个接受点最多尝试 `max_damping_trials` 次（默认 40）。接受条件为 \\(\rho>\tau_a\\) 且试探目标值低于当前值，默认 \\(\tau_a=10^{-4}\\)。

## 7.3 收敛判据

自适应方法的驻点量为列缩放形式

<div class="math">
$$
\|D^{-1}J^\top r\|_2,
$$
</div>

存入 `Solution::gradient_norm`；判据为

<div class="math">
$$
\|D^{-1}J^\top r\|_2\le\tau_g.
$$
</div>

该量对变量单位的独立缩放保持不变。残差系统的收敛点满足 \\(J^\top r=0\\)，残差范数取正值时目标值为对应常数，拟合停留在最小残差水平。

## 7.4 计数与恢复

- 每次残差调用（含拒绝试探与失败回调）计入 `evaluations.objective` 与 `evaluations.residuals`；
- 每次 Jacobian 调用计入 `evaluations.jacobian` 与 `evaluations.gradient`；
- 目标预算 `max_evaluations` 覆盖残差调用；
- 接受点的残差缓存并在收敛检查中复用。

## 7.5 NIST 认证数据

`tests/nist.rs` 使用 NIST StRD Misra1a 的 14 个观测值，模型为

<div class="math">
$$
y=b_1\bigl(1-e^{-b_2 x}\bigr).
$$
</div>

公开参考参数 \\(b_1=238.94212918\\)，\\(b_2=0.00055015643181\\)，认证残差平方和 \\(0.12455138894\\)。求解器目标为残差平方和的一半。测试使用两个公开起点 \\((500,0.0001)\\) 与 \\((250,0.0005)\\)，全部数据随仓库提供。

## 软件接口

- `LeastSquares` 特征、两种 LM 入口与 `LmOptions`：见[第 18 章](help-ls-qp.md)。
- 残差与 Jacobian 的元组适配器：见[第 15 章](help-callbacks.md)。
- NIST 测试命令：见[第 22 章](help-validation.md)。
- docs.rs API：[`least_squares`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/index.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 7 章。
- K. Levenberg, “A method for the solution of certain non-linear problems in least squares,” *Quart. Appl. Math.* 2 (1944), 164–168.
- D. W. Marquardt, “An algorithm for least-squares estimation of nonlinear parameters,” *SIAM J. Appl. Math.* 11 (1963), 431–441.
- K. Madsen, H. B. Nielsen, O. Tingleff, *Methods for Non-Linear Least Squares Problems*, 2nd ed., DTU, 2004.
