# 导言

本书记录 **nlopt4r** 的数学方法、接口用法与实测结果。nlopt4r 是一个纯 Rust 的非线性优化库，crate 版本 `1.0.1`，最低 Rust 版本 1.88，使用 edition 2024。全部求解器以 `f64` 动态向量为输入，运行期依赖为 `nalgebra`、`rand` 与 `rand_chacha` 三个 Rust crate。

本书对应已发布的 1.0.1 公共 API。代码摘录、默认值与命令示例均按 1.0.1 源码核对。

## 发布与 API 文档

crate 已发布到 [crates.io](https://crates.io/crates/nlopt4r)：

```toml
[dependencies]
nlopt4r = "1.0.1"
```

生成的 API 文档位于 <https://docs.rs/nlopt4r/1.0.1/nlopt4r/>。帮助章中的接口名链接到 docs.rs 上对应的条目页。

## 全书结构

全书分为两个部分，共 22 章：

- **第一部分：理论讲义**（第 1–13 章）给出各求解器族的数学模型、更新公式、停止判据与参考基准。
- **第二部分：软件帮助**（第 14–22 章）给出函数签名、选项默认值、报告字段、错误分类与可运行示例。

两个部分的章节按求解器族一一对应。理论章末尾的“软件接口”一节列出该族的入口函数，并链接到对应的帮助章节；帮助章开头的“理论背景”一节回链到对应的理论章节。

## 求解器总览

| 问题类型 | 入口函数 | 所需导数 |
| --- | --- | --- |
| 无约束光滑问题，中小规模 | `minimize` + `Method` | 梯度；Newton 变体另需 Hessian |
| 无约束光滑问题，大规模 | `local::lbfgs` | 梯度 |
| Hessian-向量乘积可用 | `local::newton_cg`、`local::trust_region_cg` | 梯度与 HVP |
| 小规模稠密信赖域 | `trust_region::minimize` | 梯度与 Hessian |
| 有限箱约束，有梯度 | `bounded::projected_gradient` | 梯度 |
| 有限箱约束，无导数局部搜索 | `derivative_free::{pattern_search, nelder_mead}` | 目标值 |
| 有限箱约束，多峰全局搜索 | `global::{differential_evolution, particle_swarm}` | 目标值 |
| 残差与 Jacobian | `least_squares::levenberg_marquardt_with_options` | Jacobian |
| 凸二次规划 | `quadratic::minimize` | 模型数据 |
| 非线性约束 | `constrained::sqp_with_restoration`、`constrained::augmented_lagrangian` | 梯度、约束 Jacobian |

上表的完整入口列表、参数与示例见第 16–19 章。

## 记号约定

全书使用统一的数学记号：

- \\(x\in\mathbb{R}^n\\) 为决策变量，\\(f(x)\\) 为目标函数，\\(g=\nabla f(x)\\) 为梯度，\\(H=\nabla^2 f(x)\\) 为 Hessian。
- 标准约束形式为 \\(h(x)=0\\)（等式）与 \\(g(x)\ge0\\)（不等式），每个约束对应 Jacobian 的一行。
- 拉格朗日函数为 \\(L(x,\mu,\lambda)=f(x)-\mu^\top h(x)-\lambda^\top g(x)\\)，其中 \\(\lambda\ge0\\)。
- 最小二乘的目标为 \\(f(x)=\lVert r(x)\rVert^2/2\\)，梯度为 \\(g=J^\top r\\)，Jacobian \\(J\\) 的形状为“残差数 × 变量数”。
- 二次规划的目标为 \\(x^\top Hx/2+c^\top x\\)，等式 \\(A\_e x=b\_e\\)，不等式 \\(A\_i x\ge b\_i\\)。
- 评价计数 `EvaluationCounts` 分类记录目标、梯度、Hessian、约束、残差、Jacobian 与子问题模型的调用次数。

## 站点与语言切换

中文书位于站点根目录，英文书位于 `/en/` 子目录。顶部菜单栏右侧的 **English** 按钮打开当前章节的英文页；英文页的 **中文** 按钮返回对应中文页。两本书的章节文件一一对应，文件名相同。

## 本地构建与发布

站点使用 mdBook 0.5.4 构建：

```sh
cargo install mdbook --version 0.5.4 --locked
mdbook build books/zh && mdbook build books/en
python3 -m http.server 8000 -d book   # 打开 http://localhost:8000/
```

发布由 GitHub Actions 手动触发：**Actions → Deploy nlopt4r book to GitHub Pages → Run workflow**。工作流构建两本书并发布 `book/` 目录。发布前可在本地用 wrkflw 演练构建任务，命令见第 22 章。

## 运行示例

仓库自带两个可运行示例，请在仓库检出目录中运行；依赖 crates.io 包的下游应用不提供 `cargo run --example`。第 13 章的实测基准表来自独立的 `nlopt4r-bench` 基准工具，而不是这两个示例：

```sh
cargo run --example rosenbrock
cargo run --example global_search
```

`rosenbrock` 使用 BFGS 最小化二维 Rosenbrock 函数；`global_search` 在三维球函数上比较 DE 与 PSO。两个示例都检查已知解或目标值，并以非零退出码报告未达到的情况。

已发布的 API 文档位于 <https://docs.rs/nlopt4r/1.0.1/nlopt4r/>；在本地可用 `cargo doc -p nlopt4r --no-deps --open` 生成同样的文档。
