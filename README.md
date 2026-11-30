# nlopt4r

nlopt4r is a pure-Rust nonlinear optimization library covering smooth local
solvers, trust-region and matrix-free methods, bounded derivative-free search,
differential evolution and particle swarm, nonlinear least squares, convex
quadratic programming and nonlinear constraints. It is a solver library, **not**
a binding to the upstream NLopt C library.

Version 1.0.1 was published to [crates.io](https://crates.io/crates/nlopt4r) on
2026-11-30. The crate requires Rust 1.88 (edition 2024) and is dual-licensed
under MIT OR Apache-2.0. Runtime dependencies are the pure-Rust crates
`nalgebra` 0.34, `rand` 0.9 and `rand_chacha` 0.9.

- API documentation: <https://docs.rs/nlopt4r/1.0.1/nlopt4r/>
- Theory and software-help book (Chinese at the root, English under `/en/`):
  <https://www.windtunnel.cn/nlopt4r/>
- Repository and issue tracker:
  <https://github.com/qchen-fdii-cardc/nlopt4r>

## Installation

```toml
[dependencies]
nlopt4r = "1.0.1"
```

For a local checkout, replace the version with a path dependency:

```toml
[dependencies]
nlopt4r = { path = "../optimization/nlopt" }
```

## Quick start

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
        return Err("optimization did not converge".into());
    }
    println!("x = {}, f = {}", result.x, result.value);
    Ok(())
}
```

`Vector` and `Matrix` are dynamically sized nalgebra `f64` types. There are no
hard-coded objectives, dimensions, global mutable settings, file I/O or native
runtime libraries. Capturing and borrowing closures work. Implement `Objective`
for application types, pass `(value, gradient)` closure tuples, or use
`(value, gradient, hessian)` for Newton methods. Solvers accept borrowed trait
objects as well as concrete problem types.

## Solver coverage

| Problem class | Entry points | Derivatives |
| --- | --- | --- |
| Dense smooth unconstrained | `minimize` with `Method::{SteepestDescent, NormalizedGradient, FletcherReeves, Bfgs, Dfp, Sr1, Broyden, DampedNewton, ModifiedNewton}` | Gradient; Newton variants also Hessian |
| Scalar and line search | `line_search::{armijo, minimize_scalar, minimize_scalar_with_options}`, `local::strong_wolfe` | Values; strong Wolfe also gradients |
| Dense trust region | `trust_region::{minimize, subproblem}` | Gradient and Hessian |
| Large-scale smooth unconstrained | `local::lbfgs`, `local::newton_cg`, `local::trust_region_cg`, `local::steihaug` | Gradient; Newton-CG/Steihaug also Hessian-vector products |
| Finite box | `bounded::projected_gradient`, `derivative_free::{pattern_search, nelder_mead}` | Gradient, or values only |
| Finite box, multimodal | `global::{differential_evolution, particle_swarm}` | Values only |
| Nonlinear least squares | `least_squares::{levenberg_marquardt, levenberg_marquardt_with_options}` | Residuals and Jacobian |
| Convex QP | `quadratic::{minimize, equality_constrained}` | Model data |
| Nonlinear constraints | `constrained::{minimize, sqp_with_restoration, augmented_lagrangian}` | Gradient and constraint Jacobians; exact equality methods also a Lagrangian Hessian |

Implemented algorithms include Armijo backtracking, strong-Wolfe search,
Fletcher–Reeves conjugate gradients, guarded BFGS/DFP/SR1/Broyden updates,
modified and damped Newton, dense spectral trust regions, strong-Wolfe L-BFGS,
truncated Newton-CG, Steihaug truncated CG, projected gradient, coordinate
pattern search, Nelder–Mead, synchronous DE/rand/1/bin, inertia-weight
global-best PSO, legacy normal-equation Levenberg–Marquardt, adaptive
column-scaled QR Levenberg–Marquardt, an active-set QP solver with phase I,
SQP with Powell-damped BFGS and an L1 merit search, SQP with feasibility
restoration, Newton–Lagrange and stabilized Lagrange-SQP equality methods, and
the PHR augmented Lagrangian.

The methods are dense and local unless stated otherwise. DE and PSO require
finite boxes and do not handle nonlinear constraints. The QP solver requires a
symmetric positive-semidefinite Hessian, supports redundant consistent
constraints and rejects inconsistent or numerically unsolvable systems; it is
not a general linear-programming or unbounded-QP solver. SQP without restoration
requires feasible linearized constraint subproblems. No solver certifies a
global nonlinear optimum, supplies automatic differentiation, or issues
production-grade infeasibility/unboundedness certificates.

## Stopping, budgets and reports

`StopOptions` holds the shared local-solver controls: `max_iterations`
(default 5000), `max_evaluations` (optional strict objective-call cap),
`gradient_tolerance` (default `1e-6`), and optional step/value stagnation
tolerances. Stagnation criteria are disabled by default and report
`Stagnated`, not convergence.

`max_evaluations` counts attempted objective evaluations, including rejected
trials and failed callbacks, and is never exceeded. Combined value/gradient
calls count once in each category. Least-squares residual calls count as
objective calls; Jacobian calls also count as gradient calls. QP uses
`&StopOptions`; trust regions use `TrustRegionOptions::stopping`; scalar search
uses `ScalarOptions`; value-domain global search uses `BudgetOptions`.

Reports include `termination_reason` and per-class `evaluations` together with
the point, value, stationarity norm and iteration count. Iteration or budget
exhaustion returns a non-converged status. Always inspect `converged()` or
`status` before treating a result as an optimum.

All solvers return `Result`. Invalid options, dimension mismatches, missing
derivatives, non-finite callback results and failed searches are explicit
errors. When a valid checkpoint exists, `Error::last_solution()` (local) or
`Error::last_point()` (value-domain) exposes it with `Status::Failed`; use it
as a restart guess, not as a claimed optimum. Callback panics are not caught.
Analytic derivative correctness is the caller's responsibility.

## Callback interfaces

The original `Objective` trait and tuple closures work through an automatic
adapter. For expensive application callbacks, use `Function` or implement
`Evaluator` directly; input/output slices avoid callback-side gradient
allocation, while the solver itself still uses dense vectors and matrices.

```rust
use nlopt4r::{EvaluationError, Function, Method, Options, minimize, Vector};

let target = [3.0, -2.0];
let problem = Function::new(|x: &[f64], gradient: Option<&mut [f64]>| {
    if let Some(g) = gradient {
        for i in 0..x.len() { g[i] = x[i] - target[i]; }
    }
    Ok::<_, EvaluationError>(
        0.5 * x.iter().zip(target).map(|(x, t)| (x - t).powi(2)).sum::<f64>()
    )
});
let result = minimize(&problem, &Vector::zeros(2), Method::Bfgs, &Options::default())?;
```

Fill every requested gradient entry; incomplete or non-finite output is an
error. `Function::with_hessian` supplies a fallible analytic Hessian. Callback
errors can use `"message".into()` or `EvaluationError::new(application_error)`.
`Evaluator::evaluate` permits shared value/gradient computation, while
value-only trials pass `None`. Existing least-squares and constrained types can
override `try_residuals`, `try_jacobian`, `try_constraints` or
`try_lagrangian_hessian` to surface application failures without panics.

## Solver-specific interfaces

### Nonlinear least squares

Pass `(residuals, jacobian)` closures or implement
`least_squares::LeastSquares`, then call
`least_squares::levenberg_marquardt(&problem, &x0, &options)` for the legacy
normal-equation method, or `levenberg_marquardt_with_options` with `LmOptions`
for the adaptive column-scaled QR method. The Jacobian has shape
"residuals × variables"; square, overdetermined and underdetermined systems are
supported. The reported objective is half the squared residual norm.
Convergence tests a stationarity norm, so an inconsistent system can converge
with a nonzero residual. `tests/nist.rs` checks the adaptive method against the
certified NIST StRD Misra1a data without downloading files.

### Bounds and global search

`Bounds::new` validates finite ordered bounds; equal endpoints fix coordinates.
DE and PSO are seeded, derivative-free, budgeted and synchronous, with
`*_with_observer` cancellation variants. They do not include local polishing or
nonlinear constraints. `target_reached()` means that the supplied target value
was reached; it is not a global-optimality certificate.

### Quadratic programming

Construct `quadratic::QuadraticProgram` with objective `0.5*x'H*x + c'x`,
equalities `Ae*x = be`, and inequalities `Ai*x >= bi`. Call
`quadratic::minimize(&qp, &x0, &stopping)` or
`quadratic::equality_constrained(&h, &c, &a, &b)`. Phase I handles infeasible
initial points. Linear systems use checked LU, then an SVD least-norm fallback;
inconsistent or numerically unsolvable systems return `SingularSystem`.

### Nonlinear constraints

Implement `constrained::ConstrainedProblem` and return `Constraints` from its
`constraints` method. Equalities are `h(x) = 0`; inequalities are
`g(x) >= 0`; Jacobians have one row per constraint. `Constraints::empty`,
`equalities_only`, `inequalities_only`, `linear` and `from_nonpositive` build
validated constraint sets. Multipliers use
`L = f - mu'h - lambda'g` with `lambda >= 0`. Convergence requires
stationarity, feasibility and complementarity together.

`constrained::minimize` selects SQP, Newton–Lagrange or stabilized
Lagrange-SQP. `sqp_with_restoration` adds an explicit feasibility restoration
phase with recorded `RestorationEvent`s. `augmented_lagrangian` implements PHR
with positive penalty updates `mu <- mu - rho*h`,
`lambda <- max(0, lambda - rho*g)` and a BFGS inner solve. The exact
equality methods reject inequalities. These are local methods; they do not
certify second-order or global optimality.

## Relationship to the MATLAB course programs

The implementations were developed from published mathematical descriptions.
The following table records the MATLAB programs used as mathematical references
and the closest nlopt4r entries. It does not indicate source-code translation,
and no MATLAB source, generated data, textbook text or scanned figure is
redistributed in this repository or crate.

| Rust API | MATLAB reference |
| --- | --- |
| `minimize`, `Method::SteepestDescent` / `NormalizedGradient` | `grad.m` / `gradd.m` |
| `Method::DampedNewton` / `ModifiedNewton` | `dampnm.m` / `revisenm.m` |
| `Method::FletcherReeves` | `frcg.m`, with periodic restarts |
| `Method::Bfgs`, `Dfp`, `Sr1`, `Broyden { phi }` | quasi-Newton programs |
| `line_search::armijo` | `armijo.m` |
| `line_search::minimize_scalar`, `GoldenSection` / `Parabolic` | `golds.m` / `qmin.m` |
| `trust_region::minimize` / `subproblem` | `trustm.m` / `trustq.m` |
| `least_squares::levenberg_marquardt` | `lmm.m` |
| `quadratic::equality_constrained` / `minimize` | `qlag.m` / `qpact.m` |
| `constrained::minimize`, `Method::Sqp` | `sqpm.m`, `qpsubp.m` |
| `constrained::Method::NewtonLagrange` / `LagrangeSqp` | `newtlagr.m` / `lagsqp.m` |
| `constrained::augmented_lagrangian` | `multphr.m`, `mpsi.m`, `dmpsi.m` |

Behavioral departures are deliberate: failed Armijo searches return an error
instead of taking the reference fallback's unchecked full step; quasi-Newton
methods use guarded curvature updates and a descent safeguard; parabolic search
uses safeguarded bounded interpolation; trust-region subproblems use symmetric
eigendecomposition including indefinite hard cases; QP and SQP share an
active-set subproblem solver with phase-I support; PHR differentiates its
projected inequality penalty consistently; exact equality methods use
caller-supplied Lagrangian Hessians rather than example-specific expressions.

## Validation and benchmarks

Current local checks:

```sh
cargo test
cargo test --release
cargo fmt --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc -p nlopt4r --no-deps
cargo test -p nlopt4r --doc
```

As of 1.0.1, the solver package has 90 integration tests, 3 unit tests and 16
doctests. The unpublished native-reference package has 10 tests and the
benchmark tool has 28 tests; `cargo test` runs the solver package only, so use
`cargo test --workspace` to include the tools. The native-reference tests
require CMake and a C compiler to build the bundled NLopt C library:

```sh
cargo test -p nlopt4r-reference
cargo test --release -p nlopt4r-reference
```

The [`nlopt`](https://crates.io/crates/nlopt) wrapper is a dependency of the
unpublished reference tooling, not of the solver package. Default tests and
downstream builds are pure Rust. Comparison tests cover unconstrained methods,
scalar searches, trust regions including indefinite cases, rectangular least
squares, QP, exact equality methods, SQP and PHR; they verify correctness
conditions with explicit tolerances, not performance parity.

The benchmark harness (`nlopt4r-bench`) contains a catalog of 35 independently
verified objectives, supports smoke/smooth/global suites, recorded shift and
rotation instances, reproducible observation noise, JSONL/CSV output,
failure-inclusive expected running time (ERT), and an external algorithm
adapter. The 30-seed measurements and their exact source revisions are in
[`docs/BENCHMARK_RESULTS.md`](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/BENCHMARK_RESULTS.md).
Those tables are historical observations from the recorded revisions, not
portable wall-time claims. The measured coverage baseline was produced with
`cargo llvm-cov`; branch coverage was not instrumented.

Repository guides:

- [Foundations and external algorithms](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/FOUNDATIONS.md)
- [DE and PSO](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/GLOBAL.md)
- [Scalable local methods](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/SCALABLE_LOCAL.md)
- [Robust local solvers](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/ROBUSTNESS.md)
- [NIST certified least squares](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/NIST.md)
- [Solver selection and mathematical foundations](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/THEORY.md)
- [Benchmark protocol](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/BENCHMARKS.md)
- [Release and extension plan](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/ROADMAP.md)
- [Manual versioning and release checklist](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/docs/RELEASING.md)

## Book and deployment

The bilingual mdBook combines theory chapters and software-help chapters. The
Chinese book is served at the site root and the English book under `/en/`; the
menu bar switches between matching chapters.

```sh
cargo install mdbook --version 0.5.4 --locked
mdbook build books/zh && mdbook build books/en
python3 -m http.server 8000 -d book   # open http://localhost:8000/
```

Deployment is manual only: open **Actions → Deploy nlopt4r book to GitHub Pages
→ Run workflow**. The workflow builds both books and publishes `book/` through
GitHub Pages (Source: GitHub Actions; HTTPS enforced). The validation workflow
is also restricted to manual `workflow_dispatch` runs.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/LICENSE-APACHE))
- MIT license ([LICENSE-MIT](https://github.com/qchen-fdii-cardc/nlopt4r/blob/master/LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
