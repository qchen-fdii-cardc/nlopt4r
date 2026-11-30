# 17. 全局搜索与无导数方法

本章覆盖三类接口：有界箱体上的差分进化与粒子群、有界无导数局部搜索、以及统一的预算与观察者机制。理论部分见第 8 章与第 9 章。

## 17.1 公共输入：`Bounds` 与 `value_only`

三类方法都要求有限箱体约束：

docs.rs API：[`Bounds`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/problem/struct.Bounds.html)、[`value_only`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/fn.value_only.html)。

```rust
use nlopt4r::Bounds;

let bounds = Bounds::uniform(3, -4.0, 4.0)?;          // 同一下界与上界
let bounds = Bounds::new(
    vec![-4.0, -1.0], vec![4.0, 1.0],
)?;                                                   // 逐坐标界
Ok::<(), nlopt4r::Error>(())
```

目标函数以 `value_only` 传入：

```rust
use nlopt4r::{EvaluationError, value_only};

let sphere = value_only(|x: &[f64]| {
    Ok::<_, EvaluationError>(x.iter().map(|v| v * v).sum())
});
```

`value_only` 在收到梯度请求时返回显式错误；三个模块只请求目标值。

## 17.2 差分进化

```rust,ignore
pub fn differential_evolution<P: Evaluator + ?Sized>(
    p: &P,
    bounds: &Bounds,
    options: &DeOptions,
) -> Result<GlobalSolution, Error>
```

docs.rs API：[`differential_evolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/fn.differential_evolution.html)、[`DeOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.DeOptions.html)。

算法状态：

- 种群 \\(N\\) 个候选，同步更新：全部捐赠向量取上一代个体；
- 变异 \\(v_i=x_{r_0}+F(x_{r_1}-x_{r_2})\\)，三个捐赠索引互异且排除目标索引；
- 二项交叉至少保留一个捐赠坐标；
- 选择规则为“不劣即接受”（平局接受候选）；
- 越界坐标按中点修复：向目标点与该坐标边界的中点回拉。

`DeOptions` 默认值：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `budget` | `BudgetOptions::default()` | 10000 次目标调用，无目标值 |
| `seed` | 0 | ChaCha8 种子 |
| `population_size` | 40 | 至少 4 |
| `max_generations` | 1000 | 零代仍执行初始化 |
| `weight` | 0.8 | \\(F\in(0,2]\\) |
| `crossover` | 0.9 | \\(CR\in[0,1]\\) |
| `initial_population` | `None` | 可给出精确规模、有限且可行的初始种群 |

```rust
use nlopt4r::{Bounds, Vector, value_only, global::{differential_evolution, DeOptions}};

let problem = value_only(|x: &[f64]| {
    Ok::<_, nlopt4r::EvaluationError>((x[0] - 0.3).powi(2) + (x[1] + 0.2).powi(2))
});
let mut options = DeOptions::default();
options.seed = 7;
options.budget.target_value = Some(1e-10);
let result = differential_evolution(&problem, &Bounds::uniform(2, -1.0, 1.0)?, &options)?;
assert!(result.target_reached());
Ok::<(), nlopt4r::Error>(())
```

## 17.3 粒子群

```rust,ignore
pub fn particle_swarm<P: Evaluator + ?Sized>(
    p: &P,
    bounds: &Bounds,
    options: &PsoOptions,
) -> Result<GlobalSolution, Error>
```

docs.rs API：[`particle_swarm`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/fn.particle_swarm.html)、[`PsoOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.PsoOptions.html)。

更新规则：

<div class="math">
$$
v_i \leftarrow \omega v_i + c_1 r_1 \odot (p_i-x_i) + c_2 r_2 \odot (g-x_i),
\qquad x_i \leftarrow P(x_i+v_i),
$$
</div>

其中 \\(p_i\\) 为个体最优，\\(g\\) 为上一代群体最优快照，\\(r_1,r_2\\) 为逐坐标独立均匀抽样。

- 速度逐坐标截断到 \\(\pm c_v\,(u_j-l_j)\\)；
- 位置投影到箱体；发生投影的坐标速度置零；
- 个体最优仅在严格改进时更新；
- 初速度为零。

`PsoOptions` 默认值：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `budget` | `BudgetOptions::default()` | 10000 次目标调用 |
| `seed` | 0 | ChaCha8 种子 |
| `population_size` | 40 | 至少 2 |
| `max_generations` | 1000 | 初始化另计 |
| `inertia` | 0.7 | \\(\omega\in[0,1)\\) |
| `cognitive` | 1.5 | \\(c_1\ge0\\) |
| `social` | 1.5 | \\(c_2\ge0\\) |
| `velocity_limit` | 0.2 | \\(c_v\in(0,1]\\) |
| `initial_population` | `None` | 精确规模的可行初始位置 |

## 17.4 观察者与取消

两个算法各有 `*_with_observer` 变体（`differential_evolution_with_observer` 与 `particle_swarm_with_observer`），观察者在每次有效评估后调用，返回 `Control::Continue` 或 `Control::Stop`：

docs.rs API：[`differential_evolution_with_observer`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/fn.differential_evolution_with_observer.html)、[`particle_swarm_with_observer`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/fn.particle_swarm_with_observer.html)、[`EvaluationEvent`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/struct.EvaluationEvent.html)、[`Control`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/enum.Control.html)、[`SearchTermination`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/enum.SearchTermination.html)。

```rust
use nlopt4r::{Bounds, value_only, core::{Control, EvaluationEvent, SearchTermination},
    global::{DeOptions, differential_evolution_with_observer}};

let problem = value_only(|x: &[f64]| Ok::<_, nlopt4r::EvaluationError>(x[0] * x[0]));
let mut observer = |event: &EvaluationEvent<'_>| {
    Ok(if event.evaluations.objective >= 5 { Control::Stop } else { Control::Continue })
};
let result = differential_evolution_with_observer(
    &problem,
    &Bounds::uniform(1, -1.0, 1.0)?,
    &DeOptions::default(),
    Some(&mut observer),
)?;
assert_eq!(result.termination_reason, SearchTermination::Cancelled);
assert_eq!(result.evaluations.objective, 5);
Ok::<(), nlopt4r::Error>(())
```

观察者返回错误时，搜索以最佳有效点作为检查点上报。

## 17.5 全局结果判读

docs.rs API：[`GlobalSolution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/global/struct.GlobalSolution.html)。

`GlobalSolution` 字段：

| 字段 | 含义 |
| --- | --- |
| `x`、`value` | 全部有效评估中的最优点与值 |
| `generations` | 完整代数，初始化与未完成代不计 |
| `evaluations` | 尝试调用计数 |
| `termination_reason` | `TargetReached`、`MaxEvaluations`、`MaxIterations`、`Stagnated` 或 `Cancelled` |
| `seed` | 本次运行种子 |
| `diversity` | 各坐标种群跨度除以定义域宽度后的最大值 |

`target_reached()` 仅对应 `TargetReached` 状态。返回点是评估过的最优点，但不是经过认证的全局最优解。第 13 章的实测表给出各类问题的经验命中率与 ERT。

## 17.6 有界无导数局部搜索

```rust,ignore
pub fn pattern_search<P: Evaluator + ?Sized>(
    p: &P,
    x0: &Vector,
    bounds: &Bounds,
    options: &Options,
) -> Result<Solution, Error>

pub fn nelder_mead<P: Evaluator + ?Sized>(
    p: &P,
    x0: &Vector,
    bounds: &Bounds,
    options: &Options,
) -> Result<Solution, Error>
```

docs.rs API：[`pattern_search`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/fn.pattern_search.html)、[`nelder_mead`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/fn.nelder_mead.html)、[`derivative_free::Options`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/struct.Options.html)、[`derivative_free::Solution`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/derivative_free/struct.Solution.html)。

- `pattern_search`：在当前最优点周围逐坐标试正负步，失败则步长减半；零宽坐标跳过，投影后不变的点不评估；
- `nelder_mead`：初始单纯形每自由坐标一个顶点，系数为反射 1、扩张 2、收缩 1/2、缩小 1/2；投影可能压缩单纯形；
- 初始点 `x0` 需要有限、维度正确且可行。

`derivative_free::Options` 默认值：

| 字段 | 默认 |
| --- | --- |
| `budget` | 10000 次目标调用 |
| `max_iterations` | 2000 |
| `initial_step` | 0.1（坐标宽度的比例，取值 \\((0,1]\\)） |
| `step_tolerance` | 1e-8（归一化步长/单纯形直径） |

```rust
use nlopt4r::{Bounds, Vector, value_only, derivative_free::{nelder_mead, Options}};

let problem = value_only(|x: &[f64]| Ok::<_, nlopt4r::EvaluationError>((x[0] - 0.25).powi(2)));
let mut options = Options::default();
options.budget.target_value = Some(1e-8);
let result = nelder_mead(&problem, &Vector::zeros(1), &Bounds::uniform(1, -1.0, 1.0)?, &options)?;
assert!(result.value <= 1e-8);
Ok::<(), nlopt4r::Error>(())
```

`Solution` 字段：`x`、`value`、`iterations`、`evaluations`、`termination_reason`。步长/直径降到阈值以下时报 `Stagnated`，该状态记录步长/直径低于阈值；最优性证书由独立判据给出。

## 17.7 预算与停止语义

docs.rs API：[`BudgetOptions`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/struct.BudgetOptions.html)、[`SearchTermination`](https://docs.rs/nlopt4r/1.0.1/nlopt4r/core/enum.SearchTermination.html)。

- `BudgetOptions.max_evaluations` 为严格上限，计数包含初始化与失败回调；
- `target_value` 出现时，任意有效点达到 \\(f(x)\le\\) 目标即停；
- `max_generations = 0` 仍执行初始种群评估；
- 观察者取消发生在下一次目标调用之前；
- 全部停止都以 `SearchTermination` 报告；梯度收敛状态保留给梯度判据。

## 理论背景

- 差分进化与粒子群：见[第 9 章](theory-global.md)。
- 模式搜索与 Nelder-Mead：见[第 8 章](theory-bounded-df.md)。
- 预算、目标值与取消：见[第 12 章](theory-stopping.md)。
- 基准协议与实测命中率：见[第 13 章](theory-benchmarking.md)。
