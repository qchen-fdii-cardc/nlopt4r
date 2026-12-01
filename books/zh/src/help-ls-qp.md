# 18. 最小二乘与二次规划

本章给出的两个求解器直接接收模型数据：残差向量/雅可比，或二次目标与线性约束。理论部分见第 7 章与第 10 章。

## 18.1 残差模型

最小二乘求解

<div class="math">
$$
\min_x f(x)=\tfrac12\lVert r(x)\rVert^2,\qquad r:\mathbb{R}^n\to\mathbb{R}^m,
$$
</div>

雅可比 \\(J(x)=\partial r/\partial x\\) 为 \\(m\times n\\) 矩阵。

接口：

```rust,ignore
pub trait LeastSquares {
    fn residuals(&self, x: &Vector) -> Vector;
    fn jacobian(&self, x: &Vector) -> Matrix;
    fn try_residuals(&self, x: &Vector) -> Result<Vector, EvaluationError> { ... }
    fn try_jacobian(&self, x: &Vector) -> Result<Matrix, EvaluationError> { ... }
}
```

docs.rs API：[`LeastSquares`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/trait.LeastSquares.html)。

闭包元组 `(residuals, jacobian)` 自动实现该特征。残差个数 \\(m\\) 在求解过程中保持不变且为正，全部输出有限。

## 18.2 两个 LM 入口

| 入口 | 步计算 | 阻尼 | 适用 |
| --- | --- | --- | --- |
| `levenberg_marquardt` | 正规方程 \\((J^\top J+\mu I)d=-J^\top r\\)，\\(\mu=\max(\lVert r\rVert,10^{-12})\\)，Armijo 回溯 | 固定规则 | 良态、小残差问题 |
| `levenberg_marquardt_with_options` | 列缩放增广 QR，自适应 \\(\mu\\) | Nielsen 更新 | 病态、秩亏、矩形问题 |

签名：

```rust,ignore
pub fn levenberg_marquardt<P: LeastSquares + ?Sized>(
    problem: &P, x0: &Vector, options: &Options,
) -> Result<Solution, Error>

pub fn levenberg_marquardt_with_options<P: LeastSquares + ?Sized>(
    problem: &P, x0: &Vector, options: &LmOptions,
) -> Result<Solution, Error>
```

docs.rs API：[`levenberg_marquardt`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/fn.levenberg_marquardt.html)、[`levenberg_marquardt_with_options`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/fn.levenberg_marquardt_with_options.html)、[`LmOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/struct.LmOptions.html)。

`LmOptions` 默认值：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `stopping` | `StopOptions::default()` | 梯度容差作用于列缩放驻点量 |
| `initial_damping` | 1e-3 | 不小于阻尼下限 |
| `minimum_damping` | 1e-15 | 阻尼下限 |
| `acceptance_ratio` | 1e-4 | 实际/预测下降比阈值，取值 \\([0,1)\\) |
| `max_damping_trials` | 40 | 每个接受迭代点的阻尼试探上限 |

自适应版本的收敛量：

<div class="math">
$$
\lVert D^{-1}J^\top r\rVert,\qquad D=\operatorname{diag}(\lVert J_{:,j}\rVert),
$$
</div>

零列范数取 1。该量进入 `Solution::gradient_norm`。

示例（线性残差，精确解 \\(x=1\\)）：

```rust
use nlopt4r::{Matrix, Vector, least_squares::{LmOptions, levenberg_marquardt_with_options}};

let problem = (
    |x: &Vector| Vector::from_vec(vec![x[0] - 1.0, 2.0 * x[0] - 2.0]),
    |_: &Vector| Matrix::from_column_slice(2, 1, &[1.0, 2.0]),
);
let result = levenberg_marquardt_with_options(
    &problem, &Vector::zeros(1), &LmOptions::default(),
)?;
assert!(result.converged());
assert!((result.x[0] - 1.0).abs() < 1e-6);
Ok::<(), nlopt4r::Error>(())
```

计数约定：每次残差调用（含被拒试探与失败回调）计入 `evaluations.objective` 与 `evaluations.residuals`；雅可比调用另计入 `evaluations.gradient` 与 `evaluations.jacobian`。

## 18.3 二次规划模型

```rust,ignore
pub struct QuadraticProgram {
    pub hessian: Matrix,          // H，对称半正定，n x n
    pub linear: Vector,           // c，长度 n
    pub equalities: Matrix,       // Ae，行数 = equality_rhs.len()
    pub equality_rhs: Vector,     // be
    pub inequalities: Matrix,     // Ai，行数 = inequality_rhs.len()
    pub inequality_rhs: Vector,   // bi
}
```

docs.rs API：[`QuadraticProgram`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/struct.QuadraticProgram.html)。

目标与约束：

<div class="math">
$$
\min_x \tfrac12 x^\top H x + c^\top x
\quad\text{s.t.}\quad A_e x=b_e,\quad A_i x\ge b_i.
$$
</div>

- 不等式方向为 \\(A_i x\ge b_i\\)；
- 无约束行时矩阵形状为 \\(0\times n\\)；`QuadraticProgram::unconstrained` 按 `linear.len()` 生成空约束；
- 凸性检查阈值：\\(\lambda_{\min}(H)\ge-10^{-10}(1+\lVert H\rVert)\\)。

求解入口：

```rust,ignore
pub fn minimize(
    qp: &QuadraticProgram, x0: &Vector, options: &StopOptions,
) -> Result<QuadraticSolution, Error>

pub fn equality_constrained(
    hessian: &Matrix, linear: &Vector, a: &Matrix, b: &Vector,
) -> Result<QuadraticSolution, Error>
```

docs.rs API：[`minimize`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/fn.minimize.html)、[`equality_constrained`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/fn.equality_constrained.html)。

- `minimize`：活动集迭代；初始点可行时直接进入主循环，不可行时先运行第一阶段
    <div class="math">
$$
\min t\quad\text{s.t.}\quad A_e x=b_e,\ A_i x+t\mathbf 1\ge b_i,\ t\ge0,
$$
    </div>起点 \\(t=\text{违度量}(x_0)+1\\)；
- 两个阶段各自获得 `max_iterations` 许可，共享严格的 `max_evaluations`；
- `equality_constrained` 直接求解 KKT 系统，包含相容的秩亏情形；LU 失败时切换到 SVD 最小范数解。

docs.rs API：[`QuadraticSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/struct.QuadraticSolution.html)。

`QuadraticSolution` 字段：

| 字段 | 含义 |
| --- | --- |
| `solution` | 迭代/目标/驻点范数报告，先检查 `solution.converged()` |
| `equality_multipliers` | 等式乘子 \\(\mu\\)，满足 \\(Hx+c-A_e^\top\mu-A_i^\top\lambda=0\\) |
| `inequality_multipliers` | 活动不等式乘子，非负；活动集之外取零 |
| `constraint_violation` | 等式残差与不等式负部残差的最大值 |

示例：

```rust
use nlopt4r::{Matrix, StopOptions, Vector, quadratic::{QuadraticProgram, minimize}};

let mut qp = QuadraticProgram::unconstrained(
    Matrix::identity(2, 2),
    Vector::from_vec(vec![-2.0, -4.0]),
);
qp.equalities = Matrix::from_row_slice(1, 2, &[1.0, 1.0]);
qp.equality_rhs = Vector::from_vec(vec![3.0]);
let result = minimize(&qp, &Vector::zeros(2), &StopOptions::default())?;
assert!(result.solution.converged());
assert!((result.solution.x.sum() - 3.0).abs() < 1e-6);
Ok::<(), nlopt4r::Error>(())
```

## 18.4 QP 停止判据

`StopOptions` 的梯度容差同时用于驻点范数与约束违度量：

- 起点直接满足 \\(\lVert\nabla f\rVert\le\tau\\) 与 `constraint_violation` \\(\le\tau\\) 时，以 `KktTolerance` 收敛；
- 主循环每步求解活动集等式子问题，检查乘子符号后释放最负乘子对应的约束；
- 预算耗尽返回非收敛检查点，维度与原始问题一致；
- 第一阶段或 KKT 子问题不可解时返回显式错误（`Infeasible`、`SingularSystem` 等）。

计数约定：QP 的 `evaluations` 描述模型状态，`objective`/`gradient`/`constraints` 各计一次每步；不涉及外部回调。

## 18.5 模型条带与验证

仓库附带的 NIST 非线性最小二乘数据用于自适应 LM 的验证：

```sh
cargo test -p nlopt4r --test nist
```

测试对认证参数与残差进行核对，覆盖病态与秩亏模型。QP 测试覆盖相 I、冗余约束、活动集切换与 KKT 乘子符号。

## 理论背景

- 高斯-牛顿与 LM 推导、Nielsen 阻尼：见[第 7 章](theory-least-squares.md)。
- 活动集、相 I 与 KKT 乘子：见[第 10 章](theory-qp.md)。
- 停止判据与计数：见[第 12 章](theory-stopping.md)。
