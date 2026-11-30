# 14. 安装与第一个求解

本章给出构建环境、依赖声明、第一个可运行程序与结果判读。

## 14.1 环境

- Rust 工具链 1.88 或更新版本，edition 2024；
- Cargo 与 `cargo test` 可用；
- 构建过程从 crates.io 获取 `nalgebra`、`rand`、`rand_chacha`。

验证工具链版本：

```sh
rustc --version
cargo --version
```

## 14.2 依赖声明

从 crates.io 把 nlopt4r 加入应用的 `Cargo.toml`：

```toml
[dependencies]
nlopt4r = "1.0.0"
```

crate 页面为 <https://crates.io/crates/nlopt4r>，1.0.0 的 API 文档位于 <https://docs.rs/nlopt4r/1.0.0/nlopt4r/>。

本地检出可改用路径依赖（路径按实际目录调整）：

```toml
[dependencies]
nlopt4r = { path = "../optimization/nlopt" }
```

nlopt4r 的包版本为 `1.0.0`，`rust-version = "1.88"`。仓库工作区包含求解器、基准工具、原生对照工具与扩展示例四个成员；应用依赖只使用求解器包。

## 14.3 第一个程序

以下程序用 BFGS 最小化二次函数

<div class="math">
$$
f(x,y)=\tfrac12\bigl((x-3)^2+(y+2)^2\bigr),
$$
</div>

最优点为 \\((3,-2)\\)，最优值 0：

```rust
use nlopt4r::{minimize, Method, Options, Vector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Vector::from_vec(vec![3.0, -2.0]);
    let objective = (
        |x: &Vector| 0.5 * (x - &target).norm_squared(),
        |x: &Vector| x - &target,
    );
    let result = minimize(
        &objective, &Vector::zeros(2), Method::Bfgs, &Options::default(),
    )?;
    if !result.converged() {
        return Err("optimization exhausted its iteration budget".into());
    }
    println!("x = {}, f = {}", result.x, result.value);
    Ok(())
}
```

要点：

- 目标函数与解析梯度以闭包元组 `(value, gradient)` 传入，`Vector` 为 `nalgebra::DVector<f64>` 的别名；
- `Options::default()` 给出 5000 次迭代上限、梯度容差 \\(10^{-6}\\) 与 Armijo 参数；
- `result.converged()` 检验收敛状态，使用返回点前读取该字段。

## 14.4 运行仓库示例

请在仓库检出目录中运行这些命令；依赖 crates.io 包的下游应用不包含这些示例。

```sh
cargo run --example rosenbrock     # BFGS 最小化二维 Rosenbrock 函数
cargo run --example global_search  # 三维球函数上的 DE/PSO 比较
```

`rosenbrock` 从 \\((-1.2,1)\\) 出发，检查目标值 \\(\le10^{-12}\\) 与坐标误差；`global_search` 在 \\([-4,4]^3\\) 上以 15000 次调用预算比较 DE 与 PSO，两者种子均为 7，目标 \\(10^{-8}\\)。两个示例在检查失败时返回错误并以非零退出码结束。

## 14.5 结果判读

`Solution` 的关键字段：

| 字段 | 含义 |
| --- | --- |
| `x`、`value` | 返回点与目标值 |
| `gradient_norm` | 求解器族对应的驻点范数（第 1.7 节） |
| `iterations` | 外层迭代数 |
| `status` | `Converged`、`MaxIterations`、`MaxEvaluations`、`Stagnated` 或 `Failed` |
| `termination_reason` | 具体判据 |
| `evaluations` | 目标/梯度/Hessian 等分类计数 |

标准判读流程：读取 `status`；状态为 `Converged` 时使用 `x` 与 `value`；其他状态读取 `termination_reason` 并调整预算或容差。

## 14.6 API 文档：docs.rs 与本地生成

已发布的 1.0.0 API 文档位于 <https://docs.rs/nlopt4r/1.0.0/nlopt4r/>。要在本地生成同样的文档：

```sh
cargo doc -p nlopt4r --no-deps --open
```

文档包含每个模块的数学约定、输入形状、默认值、诊断字段与可运行示例。严格检查：

```sh
RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc -p nlopt4r --no-deps
cargo test -p nlopt4r --doc
```

## 理论背景

- 问题形式与收敛量定义：见[第 1 章](theory-problem.md)。
- 拟牛顿方法与 BFGS：见[第 4 章](theory-newton.md)。
- 停止与报告字段：见[第 12 章](theory-stopping.md)与[第 20 章](help-reference.md)。
