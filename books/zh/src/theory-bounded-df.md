# 8. 有界与无导数局部搜索

本章覆盖有限箱约束上的三类局部方法：投影梯度（读取梯度）、坐标模式搜索与 Nelder–Mead 单纯形（读取目标值）。三类方法都保持试探点可行。

## 8.1 箱与投影

约束为

<div class="math">
$$
l_i\le x_i\le u_i,\qquad i=1,\dots,n,
$$
</div>

端点有限且有序，\\(l_i=u_i\\) 表示固定坐标。投影算子与梯度映射的定义见第 1.3 节。

`Bounds` 的构造校验：

- 维度非空且首尾长度一致；
- 每个端点有限，下界不超过上界，宽度有限；
- 归一化坐标 \\(u_i=(x_i-l_i)/(u_i-l_i)\\) 用于随机采样；固定坐标的归一化值取 0。

## 8.2 投影梯度

`bounded::projected_gradient` 的迭代：

1. 初始点投影到箱内；
2. 计算梯度 \\(g_k\\)；
3. 取投影方向的负映射 \\(d_k=P(x_k-g_k)-x_k\\)；
4. 沿可行线段 \\(x_k+\alpha d_k\\) 执行 Armijo 回溯，每个试探点先投影；
5. 停止判据为 \\(\|G(x_k)\|\le\tau_g\\)。

步长 \\(\alpha\le1\\) 时，箱的凸性与投影不等式给出

<div class="math">
$$
g_k^\top d_k\le-\|d_k\|^2,
$$
</div>

回溯在该线段上提供充分下降。固定坐标的映射分量恒为零，迭代保持固定值。

默认参数沿用 `Options`：Armijo 初始步长 1、收缩 0.5、\\(c_1=0.2\\)、60 次试探；梯度容差 \\(10^{-6}\\)。

## 8.3 坐标模式搜索

`derivative_free::pattern_search` 在归一化步长 \\(h\\) 下轮询坐标方向：

1. 对每个自由坐标 \\(i\\)，评估 \\(x\pm h\,(u_i-l_i)\\)，试探点投影到箱内；
2. 轮询后取全部已评估点中的最优点；
3. 轮询未改进时 \\(h\leftarrow h/2\\)；
4. \\(h\le\tau_{\text{step}}\\) 或全部坐标固定时停止，终止原因记为 `Stagnated`。

默认参数：`initial_step=0.1`，`step_tolerance=1e-8`，`max_iterations=2000`，目标预算 10000。工作向量 \\(O(n)\\)。

网格收缩的报告描述步长序列的停止位置；驻点判据由梯度类方法提供。

## 8.4 Nelder–Mead 单纯形

`derivative_free::nelder_mead` 维护 \\(n+1\\) 个顶点的单纯形：

- 顶点按目标值排序；
- 反射系数 1，扩张系数 2，收缩系数 1/2，整体收缩系数 1/2；
- 所有新顶点投影到箱内；固定坐标从单纯形构造中移除；
- 归一化直径低于 `step_tolerance` 时停止，终止原因记为 `Stagnated`；
- 预算在初始化或收缩阶段用尽时返回当前最优有效点。

单纯形存储为 \\(O(n^2)\\)。边界投影可以令单纯形在边界处退化，此时直径判据给出停滞报告。

## 8.5 报告与预算

两类无导数方法返回 `derivative_free::Solution`：

| 字段 | 含义 |
| --- | --- |
| `x`、`value` | 最优已评估点及其目标值 |
| `iterations` | 完成的轮询/单纯形迭代数 |
| `evaluations` | 目标调用计数（梯度计数保持零值） |
| `termination_reason` | `TargetReached`、`MaxEvaluations`、`MaxIterations`、`Stagnated` 或 `Cancelled` |

`BudgetOptions::target_value` 提供目标值停止条件：最优值达到目标时提前返回 `TargetReached`。

## 软件接口

- `bounded::projected_gradient` 与 `Bounds`：见[第 16 章](help-local.md)与[第 21 章](help-extension.md)。
- `derivative_free::{pattern_search, nelder_mead, Options}`：见[第 17 章](help-global.md)。
- `SearchTermination` 枚举：见[第 20 章](help-reference.md)。
- docs.rs API：[`projected_gradient`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/bounded/fn.projected_gradient.html)、[`Bounds`](https://docs.rs/nlopt4r/1.0.0/nlopt4r/problem/struct.Bounds.html)。

## 参考

- D. P. Bertsekas, *Nonlinear Programming*, 2nd ed., 1999, Chapter 2 (gradient projection).
- J. A. Nelder, R. Mead, “A simplex method for function minimization,” *Computer Journal* 7 (1965), 308–313.
- R. P. Brent, *Algorithms for Minimization without Derivatives*, 1973.
