# 12. 停止准则、预算与错误恢复

本章汇总所有求解器共享的停止控制、计数与错误分类。局部求解器使用 `StopOptions`，值搜索使用 `BudgetOptions`，两类控制分开定义。

## 12.1 停止选项

`StopOptions` 的字段与默认值：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `max_iterations` | 5000 | 外层迭代上限；取 0 时仍评估初始点并检查收敛 |
| `max_evaluations` | `None` | 目标调用严格上限；`None` 表示仅受迭代限制 |
| `gradient_tolerance` | \\(10^{-6}\\) | 驻点（梯度/KKT/区间）容差 |
| `value_tolerance` | `None` | 可选目标值停滞容差 |
| `step_tolerance` | `None` | 可选接受步长停滞容差 |

混合容差的满足条件为

<div class="math">
$$
\text{difference}\le \tau_{\text{abs}}+\tau_{\text{rel}}\,\text{scale},
$$
</div>

其中 scale 取相邻迭代点范数的较大值或目标值绝对值的较大值。两类停滞容差默认关闭，开启后报告 `ObjectiveStagnation` 或 `StepStagnation`。

## 12.2 判定顺序

每步的外层判定顺序：

1. 收敛判据成立时返回收敛（`GradientTolerance`、`KktTolerance` 或 `IntervalTolerance`）；
2. 目标调用数达到预算时返回 `MaxEvaluations`；
3. 迭代数达到上限时返回 `MaxIterations`；
4. 启用的停滞判据成立且该步为接受步时返回 `Stagnated` 类原因。

收敛优先：最后允许的迭代点满足收敛条件时，结果记为收敛。预算在试探中途用尽时，返回最近一次完整评估的接受点，并以 `MaxEvaluations` 标注。

## 12.3 评价计数

`EvaluationCounts` 的七个字段：

| 字段 | 计数对象 |
| --- | --- |
| `objective` | 目标函数或残差调用；含拒绝试探与失败回调 |
| `gradient` | 梯度请求；最小二乘的 Jacobian 请求计入该字段 |
| `hessian` | 稠密 Hessian 或 Hessian-向量乘积请求 |
| `constraints` | 非线性约束值/模型状态评估 |
| `residuals` | 残差向量请求 |
| `jacobian` | 残差/约束 Jacobian 请求 |
| `subproblem` | 合成子问题模型评估，独立于外层目标预算 |

组合值/梯度调用在两个类别各计一次。`max_evaluations` 只消耗 `objective` 字段。

## 12.4 状态与终止原因

`Status` 的五个取值：

| 取值 | 含义 |
| --- | --- |
| `Converged` | 求解器收敛判据成立 |
| `MaxIterations` | 迭代上限用尽 |
| `MaxEvaluations` | 目标预算用尽 |
| `Stagnated` | 启用的停滞判据成立 |
| `Failed` | 错误恢复检查点的状态 |

`TerminationReason` 精确记录判据：`GradientTolerance`、`KktTolerance`、`IntervalTolerance`、`MaxIterations`、`MaxEvaluations`、`ObjectiveStagnation`、`StepStagnation`、`Failed`。

值搜索使用 `SearchTermination`：`TargetReached`、`MaxEvaluations`、`MaxIterations`、`Stagnated`、`Cancelled`。

## 12.5 错误分类

`Error` 的枚举变体：

| 变体 | 触发条件 |
| --- | --- |
| `InvalidInput` | 选项、域、方向或前置条件不成立 |
| `DimensionMismatch` | 向量/矩阵形状不符，附期望与实际形状 |
| `NonFinite` | 输入、回调输出或中间运算出现非有限值 |
| `MissingHessian` | 稠密牛顿法请求的 Hessian 缺失 |
| `SingularSystem` | 线性系统奇异、不一致或数值不可解 |
| `Infeasible` | 约束系统或线性化子问题不可行 |
| `LineSearchFailed` | 线搜索试探用尽，附试探数与最后步长 |
| `IterationLimit` | 嵌套求解器迭代用尽，附求解器名与迭代数 |
| `SubproblemStopped` | 合成子问题停止，附求解器名、原因与迭代数 |
| `EvaluationBudgetExceeded` | 目标预算内部信号 |
| `SearchStopped` | 已停止上下文上的额外评估请求 |
| `SearchFailure` | 值搜索失败，附最优点与计数 |
| `Evaluation` | 应用回调失败，附操作类别与消息 |
| `SolverFailure` | 局部求解失败，附外层名称、源错误与检查点 |

## 12.6 检查点与恢复

错误包装保留有效状态：

- `Error::root_cause()` 解开 `SolverFailure`/`SearchFailure` 包装，返回底层类别；
- `Error::last_solution()` 返回局部求解器的完整评估检查点，状态标记为 `Failed`；
- `Error::last_point()` 返回值搜索的最优评估点；
- `Error::source()` 链按标准 `std::error::Error` 约定展开。

检查点为完整评估的接受状态，包含最新计数。初始评估失败时检查点缺失。恢复点适用于重启初值，其目标值可以高于搜索过程中出现过的最小值。

## 12.7 预算边界

- 零目标预算在入口校验时报错；零迭代上限合法，初始点评估后按收敛判据返回；
- 预算在初始化、代内或试探中途用尽时，保留最近完整评估点；
- 嵌套子问题（SQP 的 QP 模型、PHR 内层）的迭代用尽返回 `IterationLimit` 或 `SubproblemStopped`；
- 回调 panic 按 Rust 展开规则传播。

## 软件接口

- `StopOptions`、`Tolerance`、`EvaluationCounts`：见[第 20 章](help-reference.md)。
- 错误处理示例与恢复方法：见[第 20 章](help-reference.md)。
- 各求解器族的默认值：见[第 16–19 章](help-local.md)。
- docs.rs API：[`StopOptions`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/struct.StopOptions.html)、[`EvaluationCounts`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/struct.EvaluationCounts.html)、[`Error`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/enum.Error.html)。

## 参考

- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, Section 3.2 (termination) and Chapter 18 (SQP subproblems).
