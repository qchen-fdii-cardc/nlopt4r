# 20. 选项、报告与错误参考

本章把全部公开选项的默认值与报告字段汇总为查阅表。各入口的用法见第 14–19 章，数学定义见第一部分对应章节。已发布的 API 参考：<https://docs.rs/nlopt4r/1.0.1/nlopt4r/>。

## 20.1 模块地图

| 模块 | 内容 |
| --- | --- |
| [根](https://docs.rs/nlopt4r/1.0.1/nlopt4r/) | `Vector`、`Matrix`、`Objective`、`Evaluator`、`Function`、`ValueOnly`、`value_only`、`Bounds`、`EvaluationCounts`、`StopOptions`、`TerminationReason`、`Tolerance`、`EvaluationError`、`Solution`、`Status`、`Error`、`minimize`、`Method`、`Options` |
| [`line_search`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/line_search/index.html) | `armijo`、`minimize_scalar`、`minimize_scalar_with_options`、`ScalarMethod`、`ScalarOptions`、`ScalarSolution` |
| [`local`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/index.html) | `lbfgs`、`newton_cg`、`trust_region_cg`、`steihaug`、`strong_wolfe`、`HessianVector`、`SteihaugTermination` |
| [`bounded`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/bounded/index.html) | `projected_gradient`、`projected_gradient_norm` |
| [`trust_region`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/trust_region/index.html) | 稠密牛顿信赖域 `minimize`、`subproblem`，并重导出 Steihaug 族 |
| [`problem`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/problem/index.html) | `Bounds`（构造、投影、单位盒映射、抽样） |
| [`derivative_free`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/index.html) | `pattern_search`、`nelder_mead` |
| [`global`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/index.html) | `differential_evolution`、`particle_swarm` 及观察者变体 |
| [`least_squares`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/index.html) | `LeastSquares`、两个 LM 入口 |
| [`quadratic`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/index.html) | `QuadraticProgram`、`minimize`、`equality_constrained` |
| [`constrained`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/index.html) | `ConstrainedProblem`、`Constraints`、SQP/PHR 入口 |
| [`core`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/index.html) | `EvaluationContext`、`BudgetOptions`、`EvaluatedPoint`、`Control`、`EvaluationEvent`、`Observer`、`SearchTermination` |
| [`utils`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/utils/index.html) | `validate_slice`、`solve_dense`、`directional_difference`、RNG 重导出 |

各模块页列出其函数、结构体、trait 与枚举。

## 20.2 停止与容差

`StopOptions`：

| 字段 | 默认 | 约束 |
| --- | --- | --- |
| `max_iterations` | 5000 | 零值允许，仍做初始评估与收敛检查 |
| `max_evaluations` | `None` | `Some(0)` 无效 |
| `gradient_tolerance` | 1e-6 | 正有限 |
| `value_tolerance` | `None` | `Tolerance` |
| `step_tolerance` | `None` | `Tolerance` |

`Tolerance`：`absolute` 与 `relative` 有限非负且至少一个为正；判据 `difference <= absolute + relative * scale`。

`BudgetOptions`（值域搜索）：`max_evaluations` 默认 10000，`target_value` 默认 `None`。

`StopOptions`、`Tolerance` 与 `BudgetOptions` 提供公开的 `validate()`：解入口在回调之前调用，拒绝非正预算、非有限目标值、负容差与全零容差，返回 `Error::InvalidInput`。

`ArmijoOptions`：1、0.5、0.2、60（依次为初步长、收缩因子、充分下降系数、试探上限）。

`StrongWolfeOptions`：`sufficient_decrease = 1e-4`、`curvature = 0.9`、`initial_step = 1`、`maximum_step = 1e20`、`max_evaluations = 80`。

`ScalarOptions`：`interval_tolerance = {absolute: 1e-8, relative: sqrt(ε)}`。

docs.rs API：[`StopOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.StopOptions.html)、[`Tolerance`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.Tolerance.html)、[`BudgetOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/struct.BudgetOptions.html)、[`ArmijoOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/line_search/struct.ArmijoOptions.html)、[`StrongWolfeOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/wolfe/struct.StrongWolfeOptions.html)、[`ScalarOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/line_search/struct.ScalarOptions.html)。

## 20.3 各求解器选项

| 选项类型 | 默认值 |
| --- | --- |
| `LbfgsOptions` | `history_size = 10`、`curvature_tolerance = 1e-10`，其余为停止/强 Wolfe 默认 |
| `NewtonCgOptions` | `max_cg_iterations = 100`、`cg_tolerance = 0.1` |
| `SteihaugOptions` | `max_iterations = 100`、`relative_tolerance = 0.1` |
| `TrustRegionCgOptions` | 半径 1→100、接受阈值 0.1、子问题 `SteihaugOptions::default()` |
| `TrustRegionOptions` | `initial_radius = 1`、`maximum_radius = 2`、`acceptance_threshold = 0.15` |
| `LmOptions` | `initial_damping = 1e-3`、`minimum_damping = 1e-15`、`acceptance_ratio = 1e-4`、`max_damping_trials = 40` |
| `derivative_free::Options` | 预算 10000、`max_iterations = 2000`、`initial_step = 0.1`、`step_tolerance = 1e-8` |
| `DeOptions` | 种群 40、代数 1000、`weight = 0.8`、`crossover = 0.9`、种子 0、预算 10000 |
| `PsoOptions` | 种群 40、代数 1000、`inertia = 0.7`、`cognitive = 1.5`、`social = 1.5`、`velocity_limit = 0.2`、种子 0、预算 10000 |
| `ConstrainedOptions` | `feasibility_tolerance = 1e-6`、`max_inner_iterations = 1000`、`initial_penalty = 2`、外层 `Options::default()` |
| `SqpOptions` | 子问题迭代 1000、子问题评估 10000、恢复迭代 100、恢复下降 0.1、恢复阻尼 1e-3 |

取值域：

| 量 | 允许范围 |
| --- | --- |
| `StrongWolfeOptions` | \\(0<c_1<c_2<1\\)，`initial_step ≤ maximum_step` |
| `NewtonCgOptions::cg_tolerance` | \\((0,1)\\) |
| `SteihaugOptions::relative_tolerance` | \\((0,1)\\) |
| `TrustRegionOptions::acceptance_threshold` | \\([0,0.75)\\) |
| `TrustRegionCgOptions::acceptance_threshold` | \\([0,0.25)\\) |
| `LmOptions::acceptance_ratio` | \\([0,1)\\) |
| `DeOptions::weight` | \\((0,2]\\) |
| `DeOptions::crossover` | \\([0,1]\\) |
| `PsoOptions::inertia` | \\([0,1)\\) |
| `PsoOptions::velocity_limit` | \\((0,1]\\) |
| `derivative_free::Options::initial_step` | \\((0,1]\\) |
| `Broyden { phi }` | \\([0,1]\\) |

各求解器选项类型公开 `validate()`：`LbfgsOptions`、`NewtonCgOptions`、`StrongWolfeOptions`、`SteihaugOptions`、`TrustRegionCgOptions`、`derivative_free::Options`。入口在首次回调之前调用该检查，覆盖预算、越界参数与容差。

docs.rs API：[`LbfgsOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/lbfgs/struct.LbfgsOptions.html)、[`NewtonCgOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/newton_cg/struct.NewtonCgOptions.html)、[`SteihaugOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/steihaug/struct.SteihaugOptions.html)、[`TrustRegionCgOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/local/steihaug/struct.TrustRegionCgOptions.html)、[`TrustRegionOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/trust_region/struct.TrustRegionOptions.html)、[`LmOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/least_squares/struct.LmOptions.html)、[`derivative_free::Options`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/struct.Options.html)、[`DeOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.DeOptions.html)、[`PsoOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.PsoOptions.html)、[`ConstrainedOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/struct.ConstrainedOptions.html)、[`SqpOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/struct.SqpOptions.html)。

## 20.4 报告类型

| 类型 | 关键字段 |
| --- | --- |
| `Solution` | `x`、`value`、`gradient_norm`、`iterations`、`status`、`termination_reason`、`evaluations` |
| `GlobalSolution` | 上述点/值/计数 + `generations`、`seed`、`diversity`、`termination_reason: SearchTermination` |
| `derivative_free::Solution` | `x`、`value`、`iterations`、`evaluations`、`termination_reason` |
| `ScalarSolution` | `x`、`value`、`bracket`、`iterations`、`status`、`termination_reason`、`evaluations` |
| `QuadraticSolution` | `solution`、`equality_multipliers`、`inequality_multipliers`、`constraint_violation` |
| `ConstrainedSolution` | `solution`、乘子、`constraint_violation`、`complementarity`、`inner_iterations` |
| `SqpSolution` | `constrained`、`restoration` |

`gradient_norm` 的族别语义：

| 求解器族 | `gradient_norm` |
| --- | --- |
| 无约束与信赖域 | \\(\lVert\nabla f\rVert\\) |
| 有界投影梯度 | 梯度映射 \\(\lVert x-P(x-g)\rVert\\) |
| 自适应 QR LM | \\(\lVert D^{-1}J^\top r\rVert\\) |
| 约束方法 | 拉格朗日驻点范数 \\(\lVert\nabla_xL\rVert\\) |
| QP | KKT 驻点范数 |
| 标量搜索 | 不评估梯度，错误检查点中为 NaN |

docs.rs API：[`Solution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.Solution.html)、[`GlobalSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.GlobalSolution.html)、[`derivative_free::Solution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/struct.Solution.html)、[`ScalarSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/line_search/struct.ScalarSolution.html)、[`QuadraticSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/quadratic/struct.QuadraticSolution.html)、[`ConstrainedSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/struct.ConstrainedSolution.html)、[`SqpSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/constrained/struct.SqpSolution.html)。

## 20.5 状态枚举

`Status`：`Converged`、`MaxIterations`、`MaxEvaluations`、`Stagnated`、`Failed`。

`TerminationReason`：

| 变体 | 映射状态 | 触发 |
| --- | --- | --- |
| `GradientTolerance` | `Converged` | 驻点范数达标 |
| `KktTolerance` | `Converged` | KKT 三条件达标 |
| `IntervalTolerance` | `Converged` | 标量区间达标 |
| `MaxIterations` | `MaxIterations` | 外层迭代上限 |
| `MaxEvaluations` | `MaxEvaluations` | 目标预算上限 |
| `ObjectiveStagnation` | `Stagnated` | 值容差触发 |
| `StepStagnation` | `Stagnated` | 步长容差触发 |
| `Failed` | `Failed` | 错误检查点标记 |

`SearchTermination`（值域方法）：`TargetReached`、`MaxEvaluations`、`MaxIterations`、`Stagnated`、`Cancelled`。

docs.rs API：[`Status`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/enum.Status.html)、[`TerminationReason`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/enum.TerminationReason.html)、[`SearchTermination`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/enum.SearchTermination.html)。

## 20.6 评估计数

`EvaluationCounts` 七个字段：

| 字段 | 计入内容 |
| --- | --- |
| `objective` | 目标调用；最小二乘的残差调用；QP 模型状态 |
| `gradient` | 梯度请求；最小二乘雅可比 |
| `hessian` | 稠密 Hessian 或 Hessian-向量乘积 |
| `constraints` | 非线性约束值或 QP 约束状态 |
| `residuals` | 残差向量请求 |
| `jacobian` | 残差/约束雅可比请求 |
| `subproblem` | 合成子问题评估，不计入外层目标预算 |

值/梯度联合请求在两个类别各计一次。只有 `objective` 消耗 `max_evaluations`。

docs.rs API：[`EvaluationCounts`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/struct.EvaluationCounts.html)。

## 20.7 错误与恢复

| 变体 | 含义 |
| --- | --- |
| `InvalidInput(&'static str)` | 选项/定义域/方向不合法 |
| `DimensionMismatch { context, expected, actual }` | 形状错误，向量记作 `(n,1)` |
| `NonFinite(&'static str)` | 非有限输入/输出/中间量 |
| `MissingHessian` | 稠密牛顿法缺少解析 Hessian |
| `SingularSystem` | 线性系统奇异、不相容或无法求解 |
| `Infeasible` | 约束系统或线性化子问题不可行 |
| `LineSearchFailed { evaluations, last_step }` | 无接受步长 |
| `IterationLimit { solver, iterations }` | 嵌套求解器迭代耗尽 |
| `SubproblemStopped { solver, reason, iterations }` | 子问题未达收敛判据 |
| `EvaluationBudgetExceeded` | 内部预算信号，存在有效状态时转为报告 |
| `SearchStopped(SearchTermination)` | 停止后的值域评估请求 |
| `SearchFailure { source, last_point, evaluations }` | 值域搜索失败 + 最佳点 |
| `Evaluation { operation, source }` | 应用回调错误，`source` 为显示消息 |
| `SolverFailure { solver, source, last_solution }` | 局部求解器失败 + 完整检查点 |

恢复方法：

```rust
use nlopt4r::{Method, Options, Vector, minimize};

let problem = (
    |x: &Vector| x[0] * x[0],
    |x: &Vector| Vector::from_vec(vec![2.0 * x[0]]),
);
match minimize(&problem, &Vector::from_element(1, 1.0), Method::Bfgs, &Options::default()) {
    Ok(report) => println!("status {:?}, f = {}", report.status, report.value),
    Err(error) => {
        if let Some(point) = error.last_point() {
            eprintln!("best value-only point: {}", point.value);
        }
        if let Some(report) = error.last_solution() {
            eprintln!("checkpoint {:?}", report.status);
        }
        eprintln!("root cause: {}", error.root_cause());
    }
}
```

规则：

- `root_cause()` 展开 `SolverFailure`/`SearchFailure` 包装；
- `last_solution()` 返回 `SolverFailure` 的完整局部检查点；
- `last_point()` 返回值域搜索的最佳有效点；
- 检查点是完整评估过的状态，用作重启初值；预算耗尽时未必是见过的最小目标点；
- `Evaluation` 的 `operation` 取值：`"objective"`、`"gradient"`、`"Hessian"`、`"residuals"`、`"Jacobian"`、`"constraints"`、`"observer"`。

docs.rs API：[`Error`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/enum.Error.html)。

## 20.8 配置迁移

旧版本位于 `Options` 顶层的停止字段已移入 `Options::stopping`；`TrustRegionOptions.solver` 已改为 `TrustRegionOptions.stopping`；QP 接收 `&options.stopping`；约束共享判据位于 `ConstrainedOptions.solver.stopping`。

## 20.9 教材与程序对照

课程资料《最优化方法及其 Matlab 程序设计》（马昌凤，2010）是外部学习参考，未包含在本仓库或 crate 中。下表并列教材章节、作为数学参考的 Matlab 程序名与 nlopt4r 的对应入口。程序名仅为出处标注，不是随仓库分发的源码文件。

| 教材章节 | Matlab 程序 | nlopt4r 入口与构件 |
| --- | --- | --- |
| 1 最优化理论基础 | `fun.m`、`gfun.m`、`Hess.m` | `StopOptions`、`TerminationReason`；第 1 章 |
| 2 线搜索技术 | `golds.m`、`qmin.m`、`armijo.m` | `line_search::{minimize_scalar_with_options, armijo}`；第 2 章 |
| 3 最速下降法和牛顿法 | `grad.m`、`dampnm.m`、`revisenm.m` | `Method::{SteepestDescent, DampedNewton, ModifiedNewton}`；第 3–4 章 |
| 4 共轭梯度法 | `frcg.m` | `Method::FletcherReeves`；第 3 章 |
| 5 拟牛顿法 | `bfgs.m`、`dfp.m`、`sr1.m`、`broyden.m` | `Method::{Bfgs, Dfp, Sr1, Broyden}`；第 4 章 |
| 6 信赖域方法 | `trustq.m`、`trustm.m` | `trust_region::{subproblem, minimize}`、`local::{steihaug, trust_region_cg}`；第 5 章 |
| 7 非线性最小二乘问题 | `lmm.m` | `least_squares::{levenberg_marquardt, levenberg_marquardt_with_options}`；第 7 章 |
| 8 最优性条件 | 理论推导 | `ConstrainedSolution` 的三类 KKT 诊断量；第 1 章 |
| 9 罚函数法 | `multphr.m` | `constrained::augmented_lagrangian`；第 11 章 |
| 10 可行方向法 | 理论推导 | `bounded::{projected_gradient, projected_gradient_norm}`、`quadratic::minimize`；第 8、10 章 |
| 11 二次规划 | `qpact.m`、`qlag.m`、`callqpact.m` | `quadratic::{QuadraticProgram, minimize, equality_constrained}`；第 10 章 |
| 12 序列二次规划法 | `sqpm.m`、`qpsubp.m`、`newtlagr.m`、`lagsqp.m` | `constrained::{sqp_with_restoration, minimize}`；第 11 章 |

第 2、3、5、7、10、11 章含为本书绘制的原创示意图，用于说明所引推导；图注给出对应的教材节号与程序文件。

## 理论背景

- 停止判据的数学定义：见[第 12 章](theory-stopping.md)。
- 各求解器的收敛量：见第 3–11 章对应小节。
