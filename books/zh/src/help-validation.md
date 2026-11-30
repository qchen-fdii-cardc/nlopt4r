# 22. 验证、基准与站点构建

本章汇总仓库的检查命令、基准运行方式与本书的构建/发布流程。已发布的 crate 位于 <https://crates.io/crates/nlopt4r>，API 文档位于 <https://docs.rs/nlopt4r/1.0.0/nlopt4r/>。

## 22.1 日常检查

```sh
cargo test
cargo test --release
cargo fmt --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc -p nlopt4r --no-deps
cargo test -p nlopt4r --doc
```

- `cargo test` 运行求解器包的集成测试、单元测试与 doctest；
- `cargo test --workspace` 还会运行基准、原生对照与扩展示例包；原生对照测试需要 CMake 与 C 编译器；
- `--release` 用优化构建复核数值测试；
- `clippy` 覆盖全部目标，警告视为错误；
- rustdoc 检查拒绝缺失文档与失效链接；
- doctest 编译并运行公开示例。

当前 1.0.0 计数：求解器集成测试 90 条、求解器单元测试 3 条、求解器 doctest 16 条、原生对照 10 条、基准工具测试 28 条。扩展示例没有测试。早期版本的 118 条历史基线记录在 `docs/BENCHMARK_RESULTS.md`。

## 22.2 原生对照与 NIST

原生对照测试需要 CMake 与 C 编译器，构建捆绑的 NLopt C 库：

```sh
cargo test -p nlopt4r-reference
cargo test --release -p nlopt4r-reference
```

该依赖只属于未发布的对照工具包；默认 `cargo test` 与下游构建保持纯 Rust。

NIST 认证数据的非线性最小二乘验证：

```sh
cargo test -p nlopt4r --test nist
```

## 22.3 覆盖率测量

```sh
cargo llvm-cov -p nlopt4r --json --output-path target/coverage-full.json
```

已记录的基准版本历史结果：行覆盖 90.05%（3331/3699）、函数覆盖 93.91%（262/279）、区域覆盖 88.34%（5546/6278），不含 doctest 与原生工具。分支覆盖未插桩，因此不声称分支覆盖百分比。

## 22.4 基准工具

`tools/bench` 为未发布的 `nlopt4r-bench` 可执行程序：

```sh
cargo run --release --locked -p nlopt4r-bench -- \
  --suite smoke --algorithms bfgs,lbfgs,de,pso --seeds 0..30 \
  --dimension 4 --budget-per-dimension 1000 --output target/smoke.jsonl
cargo run -p nlopt4r-bench -- --summarize target/smoke.jsonl
```

| 选项 | 含义 |
| --- | --- |
| `--suite smoke\|smooth\|global` | 问题组 |
| `--algorithms ...` | 算法注册表：`bfgs`、`lbfgs`、`de`、`pso`、`pattern-search`、`nelder-mead`、`external-pattern` |
| `--seeds 0..30` | 优化器种子区间，含右端减一 |
| `--dimension N` | 可变维问题维度；固定维问题保持自身维度 |
| `--budget-per-dimension N` | 目标预算 = 该值 × 实际维度 |
| `--output path.jsonl\|.csv` | 记录文件，已有文件不覆盖 |
| `--summarize path` | 离线汇总，接受两种格式 |

变换与噪声开关：

| 选项 | 默认 | 作用 |
| --- | --- | --- |
| `--shift on\|off` | `off` | 把已知极小点平移到种子选定的内点 |
| `--rotate on\|off` | `off` | 施加种子选定的正交旋转 |
| `--instance-seed N` | 0 | 问题实例种子，独立于优化器种子 |
| `--noise none\|gaussian\|uniform\|laplace` | `none` | 观测噪声分布 |
| `--noise-level SIGMA` | 0 | 目标值单位下的标准差 |
| `--noise-seed N` | 0 | 噪声实验种子 |

配对实验：同实例种子、同优化器种子，分别运行开关的四种组合。噪声实验示例：

```sh
cargo run --release --locked -p nlopt4r-bench -- \
  --suite smoke --algorithms de,pso --seeds 0..30 \
  --dimension 2 --budget-per-dimension 2000 \
  --shift on --rotate on --instance-seed 42 \
  --noise gaussian --noise-level 0.01 --noise-seed 17 \
  --output target/noisy.jsonl
cargo run --release --locked -p nlopt4r-bench -- --summarize target/noisy.jsonl
```

指标定义：

- 目标值 \\(= f_{\text{ref}}+10^{-6}(1+|f_{\text{ref}}|)\\)；
- ERT = 成功运行首达评估数与失败运行实际消耗评估数之和 ÷ 成功数；
- 零成功对应无穷 ERT；
- 噪声实验区分“访问命中”与“返回推荐命中”。

汇总按预算、目标、环境元数据分组，不合并不同配置。协议全文见 `docs/BENCHMARKS.md`，30 种子实测表见 `docs/BENCHMARK_RESULTS.md`。

Criterion 内核检查：

```sh
cargo bench --bench kernels
CARGO_NET_OFFLINE=true cargo bench --bench kernels -- --test
```

## 22.5 构建本书

需要 mdBook 0.5.4：

```sh
cargo install mdbook --version 0.5.4 --locked
mdbook build books/zh
mdbook build books/en
python3 -m http.server 8000 -d book
```

- 中文书输出到 `book/`，英文书输出到 `book/en/`；
- 站点根地址 `http://localhost:8000/` 为中文，`http://localhost:8000/en/` 为英文；
- 顶栏语言按钮在 `/x.html` 与 `/en/x.html` 之间切换，保留锚点；
- 单独预览一种语言可用 `mdbook serve books/zh` 或 `mdbook serve books/en`。

构建检查：

```sh
mdbook build books/zh && mdbook build books/en
cargo build -p nlopt4r
for f in books/zh/src/*.md; do
  rustdoc --test "$f" --extern nlopt4r=target/debug/libnlopt4r.rlib \
    -L dependency=target/debug/deps --edition 2024
done
```

`rustdoc --test` 编译每个代码块：签名展示块标记 `ignore`，可运行示例执行并与当前 API 对照。英文书使用同一命令。

## 22.6 手动发布到 GitHub Pages

工作流 `.github/workflows/pages.yml` 只支持手动触发：

1. 打开仓库 **Actions → Deploy nlopt4r book to GitHub Pages → Run workflow**；
2. 工作流安装 mdBook 0.5.4，构建两种语言，上传 `book/`；
3. `deploy-pages` 发布到 GitHub Pages（Source 选择 GitHub Actions，强制 HTTPS）。

本地预演（安装 [wrkflw](https://github.com/bahdotsh/wrkflw)）：

```sh
WRKFLW_SKIP_ACTIONS=actions/upload-pages-artifact \
  wrkflw run --runtime emulation --job build .github/workflows/pages.yml
```

预演覆盖 checkout、固定版本 mdBook 安装与两次书籍构建；上传步骤在 wrkflw 中跳过，由 GitHub 原生执行。预演报告为部分通过。

发布前检查清单：

- `mdbook build books/zh` 与 `mdbook build books/en` 成功；
- 书中可运行代码块经 `rustdoc --test` 通过；
- 本地 HTTP 服务下语言切换与目录链接可达；
- 工作流文件保持 `workflow_dispatch` 单一触发方式。

## 22.7 文档索引

| 文件 | 内容 |
| --- | --- |
| `docs/BENCHMARKS.md` | 基准协议、选项、错误语义 |
| `docs/BENCHMARK_RESULTS.md` | 实测基线、配对实验、覆盖与验证计数 |
| `docs/NIST.md` | 认证最小二乘验证 |
| `docs/THEORY.md` | 方法假设、复杂度与参考文献 |
| `docs/SCALABLE_LOCAL.md` | L-BFGS、Newton-CG、Steihaug |
| `docs/FOUNDATIONS.md` | 预算、观察者与外部算法示例 |
| `docs/ROBUSTNESS.md` | 自适应 QR LM、投影梯度、SQP 恢复 |
| `docs/GLOBAL.md` | DE/PSO 参数与种子协议 |
| `docs/ROADMAP.md` | 后续扩展项 |

## 理论背景

- 基准指标与实测结果：见[第 13 章](theory-benchmarking.md)。
- 覆盖测量与验证计数的解释：见[第 13 章](theory-benchmarking.md)与[第 12 章](theory-stopping.md)。
