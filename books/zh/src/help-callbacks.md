# 15. 目标函数与回调接口

nlopt4r 的求解器通过统一回调接口读取目标值、梯度、Hessian、残差与约束。本章列出三种接口、适配关系与输出校验规则。

docs.rs API：[`Objective`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/trait.Objective.html)、[`Evaluator`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/trait.Evaluator.html)、[`Function`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/struct.Function.html)、[`ValueOnly`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/struct.ValueOnly.html)、[`value_only`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/fn.value_only.html)、[`EvaluationError`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/struct.EvaluationError.html)、[`Vector`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/type.Vector.html)、[`Matrix`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/type.Matrix.html)。

## 15.1 类型别名

```rust,ignore
pub type Vector<T = f64> = nalgebra::DVector<T>;
pub type Matrix<T = f64> = nalgebra::DMatrix<T>;
```

求解入口使用 `Vector<f64>` 与 `Matrix<f64>`。维度在运行时确定，全部求解器支持任意非空维度。

## 15.2 无错误目标：`Objective`

```rust,ignore
pub trait Objective {
    fn value(&self, x: &Vector<f64>) -> f64;
    fn gradient(&self, x: &Vector<f64>) -> Vector<f64>;
    fn hessian(&self, x: &Vector<f64>) -> Option<Matrix<f64>> { None }
}
```

- 为应用类型实现该特征，或在调用处传入闭包元组；
- `(value, gradient)` 元组实现该特征；
- `(value, gradient, hessian)` 元组实现该特征，Hessian 返回 `Some`。

示例（应用类型实现）：

```rust
use nlopt4r::{Objective, Vector};

struct Bowl;

impl Objective for Bowl {
    fn value(&self, x: &Vector<f64>) -> f64 {
        (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)
    }
    fn gradient(&self, x: &Vector<f64>) -> Vector<f64> {
        Vector::from_vec(vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)])
    }
}
```

`Objective` 自动获得 `Evaluator` 适配器，适配器在每次调用时构造梯度向量。

## 15.3 缓冲、可失败回调：`Evaluator` 与 `Function`

```rust,ignore
pub trait Evaluator {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> Result<f64, Error>;
    fn evaluate_hessian(&self, x: &[f64]) -> Result<Option<Matrix<f64>>, Error> {
        Ok(None)
    }
}
```

`Function` 为闭包适配器：

```rust
use nlopt4r::{EvaluationError, Function};

let problem = Function::new(|x: &[f64], gradient: Option<&mut [f64]>| {
    if let Some(g) = gradient {
        for (out, &value) in g.iter_mut().zip(x) {
            *out = 2.0 * value;
        }
    }
    Ok::<_, EvaluationError>(x.iter().map(|v| v * v).sum::<f64>())
});
```

带 Hessian 的版本：

```rust
use nlopt4r::{EvaluationError, Function, Matrix};

let problem = Function::new(|x: &[f64], gradient: Option<&mut [f64]>| {
    if let Some(g) = gradient {
        g.copy_from_slice(x);
    }
    Ok::<_, EvaluationError>(0.5 * x.iter().map(|v| v * v).sum::<f64>())
})
.with_hessian(|_: &[f64]| Ok::<_, EvaluationError>(Matrix::from_element(2, 2, 1.0)));
```

约定：

- `gradient: None` 表示只读取目标值；
- 请求梯度时，回调写入缓冲区的全部元素；
- 输出出现非有限值、缓冲区遗漏写入或形状不符时，求解器返回显式错误；
- 缓冲区在调用前填充 NaN，遗漏写入可被检测。

## 15.4 只读目标值：`value_only`

```rust
use nlopt4r::{EvaluationError, value_only};

let problem = value_only(|x: &[f64]| {
    Ok::<_, EvaluationError>(x.iter().map(|v| v * v).sum())
});
```

`value_only` 生成的 `ValueOnly` 适配器在收到梯度请求时返回显式错误。该接口用于 `global`、`derivative_free` 与 `core::EvaluationContext`。

## 15.5 应用错误

`EvaluationError` 保存显示消息：

```rust
use nlopt4r::EvaluationError;

let error: EvaluationError = "mesh solver diverged".into();
let error = EvaluationError::new(std::io::Error::other("model failed"));
```

回调返回 `EvaluationError` 时，求解器在错误链中给出 `Error::Evaluation { operation, source }`，`operation` 取值如 `"objective"`、`"Hessian"`、`"residuals"`、`"Jacobian"`、`"constraints"` 或 `"observer"`。

## 15.6 最小二乘与约束接口

最小二乘使用 `(residuals, jacobian)` 元组或 `least_squares::LeastSquares` 特征；非线性约束使用 `constrained::ConstrainedProblem` 特征，返回 `Constraints`。两者分别见第 18 章与第 19 章。

## 15.7 接口选择

| 需求 | 接口 |
| --- | --- |
| 直接返回值的解析目标 | `Objective` 或闭包元组 |
| 缓冲写入、共享值/梯度计算 | `Function` 或 `Evaluator` |
| 应用错误需要上报 | `Function`、`Evaluator` 或 `try_*` 钩子 |
| 只有目标值 | `value_only` |
| Hessian-向量乘积 | `local::HessianVector`（第 16 章） |

同一类型选择一种接口实现。`Objective` 已提供 `Evaluator` 适配器，应用类型实现 `Objective` 即可用于全部求解器。

## 理论背景

- 导数在最优性条件中的位置：见[第 1 章](theory-problem.md)。
- Hessian 在牛顿法与信赖域中的使用：见[第 4 章](theory-newton.md)与[第 5 章](theory-trust-region.md)。
- 计数与预算：见[第 12 章](theory-stopping.md)。
