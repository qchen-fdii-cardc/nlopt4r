# 9. 全局搜索：DE 与 PSO

nlopt4r 的全局搜索在有限箱上运行，读取目标值，使用显式种子的随机流。两个种群算法分别为同步差分进化（DE/rand/1/bin）与惯性权重全局最优粒子群（PSO）。

## 9.1 差分进化

`global::differential_evolution` 的每代流程：

1. 初始化：在箱内均匀采样 `population_size` 个点，或校验调用方提供的初始种群；
2. 对每个目标个体 \\(i\\)，抽取三个互异供体 \\(a,b,c\\)（供体集合排除 \\(i\\)）；
3. 变异向量

<div class="math">
$$
v=x_a+F\,(x_b-x_c);
$$
</div>

4. 二项交叉：每个坐标以概率 \\(CR\\) 取变异分量，至少强制一个坐标取变异分量（\\(CR=0\\) 时同样成立）；
5. 越界修复：变异分量低于下界时取

<div class="math">
$$
\text{repaired}=l_j+\tfrac12\,(x_{i,j}-l_j),
$$
</div>

高于上界时取

<div class="math">
$$
\text{repaired}=u_j+\tfrac12\,(x_{i,j}-u_j);
$$
</div>

6. 选择：试探目标值不高于当前个体值时替换。

全部供体读取上一代种群，更新为同步模式。参数默认值与有效范围：

| 字段 | 默认值 | 有效范围 |
| --- | --- | --- |
| `population_size` | 40 | \\(\ge 4\\) |
| `max_generations` | 1000 | 非负整数 |
| `weight`（\\(F\\)） | 0.8 | \\(0<F\le2\\) |
| `crossover`（\\(CR\\)） | 0.9 | \\(0\le CR\le1\\) |
| `seed` | 0 | 任意 64 位无符号整数 |
| `budget.max_evaluations` | 10000 | 正整数 |
| `budget.target_value` | `None` | 有限值 |

## 9.2 粒子群

`global::particle_swarm` 的速度与位置更新为

<div class="math">
$$
v_i\leftarrow w\,v_i+c_1 r_1\odot(p_i-x_i)+c_2 r_2\odot(g-x_i),
$$
</div>
<div class="math">
$$
x_i\leftarrow x_i+v_i,
$$
</div>

其中 \\(p_i\\) 为个体历史最优，\\(g\\) 为当前代开始时记录的全局最优快照，\\(r_1,r_2\\) 为逐坐标独立均匀抽样。

实现细节：

- 速度初值为零；
- 速度分量截断到 \\(\pm v_{\max,j}\\)，其中 \\(v_{\max,j}=c_v\,(u_j-l_j)\\)，系数 \\(c_v\\) 由 `velocity_limit` 给出；
- 位置投影到箱内；被投影的坐标速度置零；
- 个体最优仅在目标值严格下降时更新；等值保留较早的最优；
- 全局最优按代更新，代内全部粒子读取同一快照。

参数默认值与有效范围：

| 字段 | 默认值 | 有效范围 |
| --- | --- | --- |
| `population_size` | 40 | \\(\ge 2\\) |
| `max_generations` | 1000 | 非负整数 |
| `inertia`（\\(w\\)） | 0.7 | \\(0\le w<1\\) |
| `cognitive`（\\(c_1\\)） | 1.5 | 有限非负 |
| `social`（\\(c_2\\)） | 1.5 | 有限非负 |
| `velocity_limit` | 0.2 | \\(0<v\le1\\) |
| `seed` | 0 | 任意 64 位无符号整数 |

## 9.3 随机性与复现

两个入口使用 `rand_chacha 0.9` 的 ChaCha8 流，种子由 `seed` 字段给出。初始化采样使用归一化坐标

<div class="math">
$$
x_i=l_i+s_i\,(u_i-l_i),\qquad s_i\sim U[0,1].
$$
</div>

复现条件包括：种子、依赖版本、浮点平台三者一致。相同种子在相同构建与平台上重现同一序列。

## 9.4 报告与多样性

`GlobalSolution` 的字段：

| 字段 | 含义 |
| --- | --- |
| `x`、`value` | 最优已评估点及其目标值 |
| `generations` | 完成的代数（初始化与未完成代不计入） |
| `evaluations` | 回调计数（含初始化） |
| `termination_reason` | `TargetReached`、`MaxEvaluations`、`MaxIterations`、`Stagnated` 或 `Cancelled` |
| `seed` | 本次运行的种子 |
| `diversity` | 各坐标最大跨度与箱宽之商的最大值 |

`target_reached()` 检验终止原因是否为 `TargetReached`，即目标值达到调用方给定的 `target_value`。

## 9.5 预算与取消

- 目标预算为严格上限：初始化或代内部分完成时预算用尽，返回当前最优已评估点；
- `_with_observer` 变体在每次有效评估后调用观察者；`Control::Stop` 在当前评估后取消；观察者错误作为错误上抛并保留最优点；
- 取消、预算与代数上限为普通报告，字段 `termination_reason` 记录具体原因。

## 软件接口

- `DeOptions`、`PsoOptions`、`differential_evolution`、`particle_swarm`：见[第 17 章](help-global.md)。
- 观察者与 `EvaluationContext`：见[第 21 章](help-extension.md)。
- 基准协议与实测结果：见[第 13 章](theory-benchmarking.md)。
- docs.rs API：[`global`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/global/index.html)。

## 参考

- R. Storn, K. Price, “Differential Evolution—A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces,” *J. Global Optim.* 11 (1997), 341–359.
- J. Kennedy, R. Eberhart, “Particle swarm optimization,” *Proc. IEEE ICNN* 4 (1995), 1942–1948.
- Y. Shi, R. Eberhart, “A modified particle swarm optimizer,” *Proc. IEEE ICEC* (1998), 69–73.
