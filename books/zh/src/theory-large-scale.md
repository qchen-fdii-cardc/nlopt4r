# 6. 大规模局部方法

本章描述三种面向大规模问题的无约束光滑方法：有限内存 BFGS（`local::lbfgs`）、截断牛顿共轭梯度（`local::newton_cg`）与矩阵自由信赖域（`local::trust_region_cg`）。三者读取梯度；后两者读取 Hessian-向量乘积。

## 6.1 有限内存 BFGS

对步长 \\(s_i=x_{i+1}-x_i\\) 与梯度差 \\(y_i=g_{i+1}-g_i\\)，L-BFGS 保存最近的 \\(m\\) 对修正量，用两段递推计算逆 Hessian 乘积：

```text
q = g
newest to oldest: a[i] = rho[i] * s[i]'q; q -= a[i] * y[i]
r = gamma * q
oldest to newest: b = rho[i] * y[i]'r; r += (a[i] - b) * s[i]
d = -r,            rho[i] = 1 / (s[i]'y[i])
```

其中初始缩放为

<div class="math">
$$
\gamma=\frac{s^\top y}{y^\top y}.
$$
</div>

修正量准入条件：

<div class="math">
$$
s^\top y>\tau_c\,\|s\|\,\|y\|,
$$
</div>

默认 \\(\tau_c=10^{-10}\\)；对应的倒数与初始缩放需要有限且为正。条件满足时存入新修正量，历史长度超过 \\(m\\) 时丢弃最旧项。条件偏离时跳过该修正量并保留现有历史。

方向检查：计算出的方向 \\(d\\) 满足 \\(g^\top d<0\\) 且各分量有限时使用该方向；否则清空历史并取 \\(d=-g\\)。

存储为 \\(O(mn)\\)，每步工作为 \\(O(mn)\\)。默认 \\(m=10\\)。

## 6.2 截断牛顿共轭梯度

`local::newton_cg` 在外层迭代中近似求解牛顿方程

<div class="math">
$$
H_k p_k=-g_k.
$$
</div>

内层共轭梯度：

- 残差目标为 \\(\|r_j\|\le\tau_{\text{cg}}\|g_k\|\\)，默认 \\(\tau_{\text{cg}}=0.1\\)；
- 内层迭代上限为 \\(\min(\text{max\_cg\_iterations}, n)\\)，默认 100；
- 出现非正曲率 \\(d^\top H d\le 0\\) 时，返回已累积方向 \\(p\\)；首次内层迭代出现该情形时返回 \\(-g_k\\)；
- 内层收敛后对外层方向执行下降检查，随后强 Wolfe 线搜索。

存储为 \\(O(n)\\)，Hessian 乘积次数由 `EvaluationCounts::hessian` 记录。外层使用 `StrongWolfeOptions`。

## 6.3 矩阵自由信赖域

`local::trust_region_cg` 将 Steihaug 截断共轭梯度嵌入信赖域外层：

- 子问题参数 `SteihaugOptions { max_iterations, relative_tolerance }`，默认 100 与 0.1；
- 半径调节见第 5.5 节；
- 每次外层迭代请求一次值/梯度评估与若干 Hessian 乘积；
- 拒绝的试探点计入目标预算。

## 6.4 Hessian-向量算子

三个矩阵自由入口之外，`local::HessianVector` 特征定义算子接口：

```rust,ignore
fn hessian_vector(&self, x: &[f64], v: &[f64], product: &mut [f64]) -> Result<(), Error>;
```

约定：

- 在固定 \\(x\\) 处，乘积对 \\(v\\) 线性，算子对称；
- 输出缓冲区的每个元素由回调写入，缓冲区初始化为 NaN，遗漏写入由求解器检测并报错；
- 每次乘积（含失败回调）记入 `EvaluationCounts::hessian`；
- 乘积调用独立于目标预算。

## 6.5 计数与停止

三个入口返回 `Solution` 并使用 `StopOptions`：

- `max_evaluations` 覆盖目标调用，包含起点评估、拒绝试探与失败回调；
- `gradient_tolerance` 检验 \\(\|g\|\\)；
- 可选 `value_tolerance` 与 `step_tolerance` 报告停滞；
- `evaluations.subproblem` 记录内层 CG 求解次数。

## 软件接口

- `local::{lbfgs, newton_cg, trust_region_cg}` 与选项结构：见[第 16 章](help-local.md)。
- `HessianVector` 的完整示例：见[第 16 章](help-local.md)。
- 计数与错误恢复：见[第 20 章](help-reference.md)。
- docs.rs API：[`local`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/index.html)。

## 参考

- J. Nocedal, “Updating quasi-Newton matrices with limited storage,” *Math. Comp.* 35 (1980), 773–782.
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Algorithms 7.1–7.2.
- T. Steihaug, “The conjugate gradient method and trust regions in large scale optimization,” *SIAM J. Numer. Anal.* 20 (1983), 626–637.
