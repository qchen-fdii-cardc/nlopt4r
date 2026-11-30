# 4. 牛顿法与拟牛顿法

牛顿法使用二阶模型确定搜索方向，拟牛顿法用梯度差构造曲率信息。nlopt4r 的稠密实现位于 `minimize` 的 `Method` 枚举，常驻存储为 \\(O(n^2)\\)，分解或求逆为 \\(O(n^3)\\)。

## 4.1 牛顿方程与阻尼

在点 \\(x_k\\) 处，牛顿方向解线性方程

<div class="math">
$$
H_k d_k=-g_k.
$$
</div>

`Method::DampedNewton` 求解该方程，随后执行 Armijo 回溯。Hessian 由回调提供，形状为 \\(n\times n\\)，对称性在入口处校验。

`Method::ModifiedNewton` 处理不定或奇异的 Hessian：对位移序列

<div class="math">
$$
H_k+\sigma I,\qquad \sigma\leftarrow 2\sigma,
$$
</div>

从 \\(\sigma=\|g_k\|\\) 开始逐次加倍，直至 Cholesky 分解成功，再解

<div class="math">
$$
(H_k+\sigma I)d_k=-g_k.
$$
</div>

位移量随梯度范数缩放，迭代点靠近驻点时正则化强度随之降低。

## 4.2 割线条件与逆 Hessian 更新

记步长 \\(s_k=x_{k+1}-x_k\\)，梯度差 \\(y_k=g_{k+1}-g_k\\)。逆 Hessian 近似 \\(B_k\approx H_k^{-1}\\) 满足割线条件

<div class="math">
$$
B_{k+1}y_k=s_k.
$$
</div>

nlopt4r 实现四种稠密更新：

**BFGS**（\\(\phi=1\\)）：

<div class="math">
$$
B_{k+1}=\bigl(I-\rho_k s_k y_k^\top\bigr)B_k\bigl(I-\rho_k y_k s_k^\top\bigr)+\rho_k s_k s_k^\top,\qquad \rho_k=\frac{1}{s_k^\top y_k}.
$$
</div>

**DFP**（\\(\phi=0\\)）：

<div class="math">
$$
B_{k+1}=B_k+\frac{s_k s_k^\top}{s_k^\top y_k}-\frac{B_k y_k y_k^\top B_k}{y_k^\top B_k y_k}.
$$
</div>

**SR1**：

<div class="math">
$$
B_{k+1}=B_k+\frac{(s_k-B_k y_k)(s_k-B_k y_k)^\top}{(s_k-B_k y_k)^\top y_k}.
$$
</div>

**Broyden 凸族**（\\(0\le\phi\le 1\\)）：在 DFP 与逆 BFGS 之间插值，

<div class="math">
$$
B_{k+1}=B_k+\frac{s s^\top}{s^\top y}-\frac{Byy^\top B}{y^\top By}+\phi\,(y^\top By)\,v v^\top,\qquad
v=\frac{s}{s^\top y}-\frac{By}{y^\top By}.
$$
</div>

`Method::Broyden { phi }` 的 `phi` 取 \\(0\\) 时为 DFP，取 \\(1\\) 时为逆 BFGS。

## 4.3 保护措施

四种更新共享以下保护规则：

- 初始逆 Hessian 取单位阵；
- BFGS/DFP/Broyden 更新要求 \\(s^\top y>10^{-12}\|s\|\|y\|\\) 且 \\(y^\top B y>0\\)；条件成立时执行更新，更新后对称化 \\(B\leftarrow (B+B^\top)/2\\)；
- SR1 更新要求 \\(|(s-By)^\top y|>10^{-8}\|s-By\|\|y\|\\)；
- 每次迭代检查方向下降性：若 \\(g^\top d\ge -10^{-12}\|g\|\|d\|\\)，方向替换为 \\(-g\\)，逆 Hessian 重置为单位阵。

曲率或正定性条件不成立时跳过该次更新并保留当前逆模型。方向下降性保护是独立的一步：若计算出的方向未通过下降检验，则方向替换为 \\(-g\\)，逆模型重置为单位阵。

## 4.4 计算量与适用规模

| 方法 | 每步工作 | 存储 | 导数需求 |
| --- | --- | --- | --- |
| DampedNewton | 1 次 Hessian + 线性解 \\(O(n^3)\\) + 线搜索 | \\(O(n^2)\\) | 梯度与 Hessian |
| ModifiedNewton | Cholesky 尝试序列 + 线性解 | \\(O(n^2)\\) | 梯度与 Hessian |
| Bfgs / Dfp / Sr1 / Broyden | 1 次秩一/秩二更新 \\(O(n^2)\\) + 线搜索 | \\(O(n^2)\\) | 梯度 |

大规模问题的有限内存与矩阵自由替代方法见第 6 章。

## 软件接口

- `Method` 枚举与 `minimize`：见[第 16 章](help-local.md)。
- Hessian 回调 `Function::with_hessian`：见[第 15 章](help-callbacks.md)。
- 线搜索参数 `Options::line_search`：见[第 2 章](theory-line-search.md)与[第 20 章](help-reference.md)。
- docs.rs API：[`minimize`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/fn.minimize.html)、[`Method`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/enum.Method.html)、[`Options`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.Options.html)。

## 参考

- 马昌凤，《最优化方法及其 Matlab 程序设计》，2010，第 3 章与第 5 章。
- C. G. Broyden, “The convergence of a class of double-rank minimization algorithms,” *J. Inst. Math. Appl.* 6 (1970), 76–90.
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Chapter 6.
