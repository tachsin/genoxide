//! # genoxide
//!
//! Optimization for Rust (and Python): evolutionary, local, gradient-based, Bayesian and
//! multi-objective methods in one library. A seed gives the same results, to the bit, on every platform and
//! thread count, parallel or not.
//!
//! | Problem | Method |
//! |---|---|
//! | Yes / no choices, integers, orders (subsets, schedules, tours) | the genetic algorithm [`Ga`], [`LocalSearch`](algorithm::LocalSearch) |
//! | Real numbers in a box, no gradient | [`Cmaes`](algorithm::Cmaes), [`De`](algorithm::De), [`Pso`](algorithm::Pso), [`Es`](algorithm::Es), [`NelderMead`](algorithm::NelderMead) |
//! | Smooth functions with a gradient | [`Lbfgsb`](algorithm::Lbfgsb), and [`FirstOrder`](algorithm::FirstOrder) (Adam, momentum) for millions of variables |
//! | Many variables, few inequality constraints, with gradients | [`Mma`](algorithm::Mma) (MMA and GCMMA) |
//! | An expensive function: tens to a few hundred evaluations, in batches or asynchronously, with constraints, of real or integer genes | [`Bo`](algorithm::Bo), Bayesian optimization, with the Gaussian processes of [`model::gp`] |
//! | A smooth problem solved in stages (a smoothing, sharpness or penalty changed step by step) | [`Continuation`](algorithm::Continuation) around a local method, its state kept |
//! | Several objectives at once | [`Nsga2`](multi::Nsga2), [`Nsga3`](multi::Nsga3), [`Moead`](multi::Moead), [`SmsEmoa`](multi::SmsEmoa) |
//! | Programs and formulas | [`gp`]: tree genetic programming |
//! | A neural network's weights | [`nn`] with [`Cmaes`](algorithm::Cmaes) |
//!
//! For AI coding assistants, [AGENTS.md](https://github.com/tachsin/genoxide/blob/main/AGENTS.md)
//! is a complete guide in one page, with a program for every method, each run in CI.
//!
//! **Alpha, pre-1.0:** the API changes between 0.x versions. See the
//! [roadmap](https://github.com/tachsin/genoxide/blob/main/ROADMAP.md) for what is planned.
//!
//! ```
//! use genoxide::prelude::*;
//!
//! // OneMax: find the genome with the most ones
//! let ga = Ga::builder(Binary::new(100)?)
//!     .population_size(100)
//!     .select(Tournament::new(3)?)
//!     .crossover(UniformCrossover::new())
//!     .mutate(BitFlip::per_gene(0.01)?)
//!     .seed(42)
//!     .build()?;
//! let outcome = Engine::new(ga, |genome: &Bits| genome.count_ones() as f64)
//!     .stop_when(Stop::target(100.0).or(Stop::generations(1_000)))
//!     .run()?;
//! println!("best: {:?} after {} generations", outcome.best_fitness(), outcome.generations());
//! # Ok::<(), genoxide::Error>(())
//! ```
//!
//! The building blocks:
//!
//! - [`Error`]: all errors: invalid settings are errors, not panics
//! - [`StreamRng`]: portable, seedable random numbers with independent streams
//! - [`Fitness`] and [`Objective`]: totally ordered fitness values, with an invalid state and
//!   constraint violations ([`constraint`], Deb's feasibility rules)
//! - [`genome`]: genomes and the spaces they live in, e.g. bit-packed [`Binary`](genome::Binary)
//! - [`Individual`] and [`Population`]: genomes with their fitness and age
//! - [`operator`]: selection, crossover and mutation
//! - [`algorithm`]: algorithms as ask / tell state machines: the genetic algorithm [`Ga`],
//!   [`LocalSearch`](algorithm::LocalSearch) (hill climbing, simulated annealing, tabu search),
//!   evolution strategies [`Es`](algorithm::Es), CMA-ES [`Cmaes`](algorithm::Cmaes), differential
//!   evolution [`De`](algorithm::De), particle swarm optimization [`Pso`](algorithm::Pso), and
//!   the island model [`Islands`](algorithm::Islands), and [`SteadyGa`](algorithm::SteadyGa) for
//!   asynchronous evaluation
//! - [`Engine`]: runs an algorithm with stop conditions, parallel or [batch](engine::Batch)
//!   evaluation and cancellation; [`AsyncEngine`](engine::AsyncEngine) evaluates asynchronously
//! - [`gradient`]: gradients for gradient-based methods, supplied with the fitness
//!   ([`Differentiable`](gradient::Differentiable)) or by finite differences
//! - [`gp`]: tree genetic programming, strongly typed: programs and formulas as genomes, with
//!   subtree crossover and mutation
//! - [`nn`]: neural networks whose weights are a genome, a multilayer perceptron and an Elman
//!   recurrent network, for neuroevolution
//! - [`multi`]: multi-objective optimization: NSGA-II, NSGA-III, SPEA2, MOEA/D, SMS-EMOA, the
//!   [`MultiEngine`](multi::MultiEngine), Pareto dominance and non-dominated sorting
//! - [`observer`]: statistics, hall of fame, progress lines and custom callbacks
//! - [`problems`]: single-objective test problems from the literature, with their bounds, known
//!   optima and references, and [control tasks](problems::control) that balance poles on a cart
//! - [`prelude`]: everything above in one import
//! - [`math`]: `sin`, `cos`, `exp`, `powf`, `powi` and the like, the same to the bit on every platform, for
//!   fitness functions that must give the same results everywhere
//!
//! Cargo features:
//!
//! - `parallel` (default): parallel fitness evaluation with rayon
//! - `tracing`: a span per run, an event per generation and one at the end, with the target
//!   `genoxide`, from the three engines
//! - `serde`: `Serialize` and `Deserialize` for algorithms and their parts, and `checkpoint`, to
//!   save a run and resume it exactly
//! - `cli`: the `genoxide` program, which runs an optimization described in a TOML or JSON file
//!   with any program as the fitness function, see
//!   [docs/cli.md](https://github.com/tachsin/genoxide/blob/main/docs/cli.md)
//! - `wasm_js`: for browsers and Node, the target `wasm32-unknown-unknown`, which needs it: random
//!   seeds and the time come from JavaScript. Seeded runs give the same results as everywhere
//!   else. Without threads there, evaluation is on one thread, and an
//!   [`AsyncEngine`](engine::AsyncEngine)'s run is an error. On other targets it changes nothing
//!
//! For Python, the [`genoxide` package on PyPI](https://pypi.org/project/genoxide/) runs the
//! algorithms with fitness functions in Python and numpy. Its source is in
//! [python/](https://github.com/tachsin/genoxide/tree/main/python).

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::missing_errors_doc, clippy::missing_panics_doc)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/tachsin/genoxide/main/assets/brand/logo.svg",
    html_favicon_url = "https://raw.githubusercontent.com/tachsin/genoxide/main/assets/brand/logo-32.png"
)]

pub mod algorithm;
#[cfg(feature = "serde")]
pub mod checkpoint;
pub(crate) mod clock;
pub mod constraint;
pub mod engine;
pub mod error;
pub mod fitness;
pub mod genome;
pub mod gp;
pub mod gradient;
pub mod individual;
pub(crate) mod linalg;
pub mod math;
pub mod model;
pub mod multi;
pub mod neat;
pub mod nn;
pub mod observer;
pub mod operator;
pub mod population;
pub mod prelude;
pub mod problems;
pub mod rng;
#[cfg(feature = "serde")]
mod serde_arrays;

pub use algorithm::{Algorithm, Ga};
pub use engine::{Engine, Evaluated, Outcome, Stop, StopReason};

pub use error::{Error, Result};
pub use fitness::{Fitness, Objective};
pub use individual::Individual;
pub use population::Population;
pub use rng::StreamRng;

// the Rust code in the README and the guide for AI assistants runs as doctests, so it can't drift
// from the API
#[cfg(all(doctest, feature = "parallel"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(all(doctest, feature = "parallel", feature = "serde"))]
#[doc = include_str!("../AGENTS.md")]
struct AgentsDoctests;
