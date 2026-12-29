# Features

What genoxide has on main; [docs.rs](https://docs.rs/genoxide) documents the latest release. The [API documentation](https://docs.rs/genoxide) has the details, and [AGENTS.md](../AGENTS.md) has decision tables and templates.

## Properties

| | |
|---|---|
| **Checked settings** | Invalid settings are errors from `build()`, before anything runs. An operator that doesn't fit the genome is a compile error. |
| **Reproducible** | The same seed gives the same result, on any number of threads, on 32- or 64-bit machines and on every operating system (with `genoxide::math` in place of `f64::sin` and the like in a fitness function). |
| **Safe** | `#![forbid(unsafe_code)]`: memory safety from the compiler, and parallel code without data races. |
| **Fast** | Compiled Rust, bit-packed binary genomes, parallel or batch evaluation, and parallel breeding. |

## Genomes

- Binary (bit-packed)
- Integer and real, bounded per gene
- Permutation
- Real with a self-adaptive step size
- Latin hypercube samples of real genomes (`Real::latin_hypercube`, McKay et al. 1979), for initial designs and starting populations
- Trees of a genetic program, strongly typed

## Genetic algorithms

- **Selection:** tournament, roulette, stochastic universal sampling, rank, truncation, random; against bloat in variable-size genomes, lexicographic parsimony, double tournament and Tarpeian.
- **Crossover:**
  - binary, integer and real genomes: one-point, two-point, k-point, uniform
  - real genomes: SBX, blend (BLX-α), arithmetic
  - permutations: order (OX1), partially mapped (PMX), cycle (CX), edge recombination
- **Mutation:**
  - bit-flip, uniform, Gaussian, polynomial, self-adaptive Gaussian
  - permutations: swap, inversion (2-opt), insertion, scramble
- **Schemes:** generational with elitism, steady-state, (μ+λ), (μ,λ), and memetic (Lamarckian local search on the best parents).
- **Parameter control:** a GA's rates and operators can be changed between generations, e.g. to anneal the mutation step or raise it when the search stagnates.
- **Parallel breeding:** crossover and mutation on all cores, each pair of parents on a random stream of its own, so a seeded run gives the same results on any number of threads. For large populations and operators that do real work per gene, when evaluation is fast. Differential evolution's trials and an evolution strategy's offspring can be made in parallel the same way.

## Genetic programming

- **Trees** (`gp`): programs and formulas as genomes, made of your own primitives (an enum) with typed arguments and results (Montana's strongly typed GP), terminals and ephemeral random constants (uniform, integers, a choice of values, or normal, as Keijzer's). Stored as flat arrays in prefix order, so copying, comparing, hashing and saving a tree never recurse; read and written as text, e.g. `add(x, mul(x, 0.5))`.
- **Initialization:** full, grow and ramped half-and-half (Koza's default, depths 2 to 6, with duplicates redrawn), always within the limits: Koza's depth of 17 and a size of 1024 nodes.
- **Operators:** subtree crossover with Koza's 90% bias to function nodes, whose second point keeps both children within the limits, and one-point crossover; subtree, point, hoist, shrink and constant mutation, alone or mixed by weight. A picked node always changes.
- **Bloat control:** Koza's depth limit and a size limit, and selections that favor smaller trees: lexicographic parsimony pressure, double tournament and Tarpeian.
- **Symbolic regression** (`gp::regression`): mathematical primitives (arithmetic, the inverse, the analytic quotient, Koza's protected division, logarithm and square root, `sin`, `exp` and the like, the same bits on every platform), training and test samples, and a fitness function that evaluates a tree on all the points at once in a workspace per thread: the RMSE, MSE or MAE, after Keijzer's linear scaling by default. A tree that isn't finite at a point is invalid.
- **Problems:** Koza's Boolean multiplexer and even-parity functions, and Koza's regression problems (the quartic and two more polynomials) and Nguyen-1 to 12 (polynomials, sines and cosines, logarithms, a square root, and four of two variables), each with its paper's function set and sampling.
- **Evaluation:** a stack machine for values of any type, the same on columns of all the data's points at once (several times faster, the same results to the bit), and a top-down walk for interpreters.
- Runs on the genetic algorithms, islands and the multi-objective algorithms, with checkpoints and parallel breeding.
- **In Python** (`gx.gp`): trees of genoxide's built-in primitives, those of symbolic regression and the Boolean problems, or of your own (`gx.gp.PrimitiveSetBuilder`: types, functions, terminals and constants, strongly typed), with the representation, its initialization and limits, every tree operator, the selections against bloat for any genome, and Koza's even ramped half-and-half for the initial population. The regression error, the test problems and the Boolean problems run in Rust without the GIL, alone or with the size as a second objective for NSGA-II; a Python function of a tree works too. A tree of your own primitives is evaluated by Python functions, one call per node on numpy columns of all the points (`tree.evaluate(x, functions)`), or point by point, or by your own interpreter of its nodes; the set is data, so it checkpoints, and the functions are given again on resume. On a GA, islands of GAs and NSGA-II, with checkpoints; a seeded Python run repeats the Rust one to the bit.

## Neuroevolution

- **Networks** (`nn`): a multilayer perceptron and an Elman recurrent network whose weights are a `Real` genome, for CMA-ES or any real-valued method; tanh, logistic, ReLU and linear units, with or without biases; forward passes without allocation, the same bits on every platform.
- **Control tasks** (`problems::control`): the cart-pole and the double pole, with and without velocities, with Florian's corrected equations and the settings of Gomez et al. (2008), integrated by Runge-Kutta with portable `sin` and `cos`; their success criteria, and Gruau et al.'s damping fitness and generalization test. Driven by a `Policy`: a network or a closure.
- **NEAT** (`neat`): networks whose structure evolves with their weights (Stanley and Miikkulainen 2002), from minimal networks up: innovation numbers that align genes in crossover, speciation by compatibility distance, explicit fitness sharing (normalized for any objective, or the paper's raw form), species champions and stagnation, and new nodes and connections. The paper's settings by default; feed-forward and recurrent networks compiled once for evaluation without allocation, and usable as control policies. Seeded runs and checkpoints are reproducible.
- CMA-ES's step size can be bounded below (Igel 2003), for fitness functions that stop pointing at the goal near their best.
- **OpenAI's evolution strategy** (`OpenEs`, Salimans et al. 2017): for networks of thousands of weights and more, where CMA-ES's covariance can't be afforded. Mirrored samples, centered-rank fitness shaping, Adam or SGD with momentum, weight decay, the mean optionally evaluated; linear cost per sample, and parallel breeding with the same results on any thread count.
- **In Python:** `gx.Neat` (its networks, `gx.neat.Network`, evaluated in Rust, feed-forward or recurrent, and usable as control policies; its species in a control), `gx.OpenEs`, the networks (`gx.nn`, forward passes in Rust without the GIL), the control tasks and `Balance`, a network's fitness on a task evaluated in Rust (`gx.problems.control`), and genoxide's portable math (`gx.math`): a seeded Python run repeats the Rust one to the bit.

## Other single-objective methods

- **Evolution strategies:** (μ/ρ +, λ)-ES with intermediate or dominant recombination. Self-adapted step sizes: one, or one per gene.
- **CMA-ES:** IPOP and BIPOP restarts, or, opt-in, a run that ends when it converges (`Restarts::Stop`, `StopReason::Converged`), and sep-CMA-ES for high dimensions.
- **Differential evolution:** rand/1, best/1, and current-to-pbest/1 with an archive. Fixed, dithered or adaptive parameters (JADE, SHADE, L-SHADE).
- **Particle swarm optimization:** global or ring topology, constriction coefficients, velocity limits.
- **Local search:** hill climbing (first-improvement or best-of-k, with plateau moves), simulated annealing, tabu search, iterated local search. Any mutation serves as the neighborhood.
- **Nelder-Mead** (`NelderMead`): the simplex method without derivatives, with the steps and tie rules of Lagarias et al. (1998) and Gao and Han's (2012) adaptive coefficients by default; points mirrored back into the bounds, convergence by the simplex's size relative to its first step (an absolute first step for wide boxes) (`StopReason::Converged`), random restarts, and speculative asks that evaluate an iteration's four trial points in one parallel round.
- **L-BFGS-B** (`Lbfgsb`): the limited-memory BFGS method with bounds of Byrd, Lu, Nocedal and Zhu (1995), the generalized Cauchy point, the subspace step with Morales and Nocedal's (2011) projection, and the Moré-Thuente line search; gradients supplied or by finite differences (`Gradients::Auto`, the source and the evaluations it costs reported); convergence by the projected gradient, the relative decrease or a failed line search (`StopReason::Converged`); random restarts. O(m · n) memory and work per iteration and no allocation after the first, for millions of variables; in Python (`gx.Lbfgsb`, with `gradient=`) and the `genoxide` program (`type = "lbfgsb"`, and a gradient protocol for fitness programs).
- **First-order methods** (`FirstOrder`): steps along the gradient without a line search, for smooth problems with up to millions of variables, by a `first_order::Step` rule: gradient descent, Polyak's momentum, Nesterov's accelerated gradient (Sutskever et al.'s form), Adam (Kingma and Ba's Algorithm 1, with its bias correction) and AdamW (Loshchilov and Hutter's decoupled weight decay, Algorithm 2). One gradient per generation, supplied or by finite differences in the same round; points projected onto the bounds; convergence by the projected gradient or the step (`StopReason::Converged`); a learning rate and a schedule multiplier set by `control`, for schedules; an invalid point stepped back from; random restarts; re-evaluation that keeps the velocity and Adam's averages. O(n) memory and work per step, and no allocation after the first step (tested at a million genes); in Python (`gx.FirstOrder`, with `gradient=`) and the `genoxide` program (`type = "first-order"`, with the gradient protocol).
- **MMA and GCMMA** (`Mma`): Svanberg's method of moving asymptotes and its globally convergent form, for smooth problems with very many variables (millions) and few inequality constraints, from the gradients of the score and of every constraint: convex separable approximations with moving asymptotes and the notes' default constants, solved through their dual in the constraints' multipliers (O(n·m) per iteration, no n × n matrix, nothing allocated after the first iteration, the sums in fixed chunks, optionally in parallel with the same bits); artificial variables that keep every subproblem feasible; GCMMA's inner iterations for convergence from any start; convergence by the KKT residual or the step (`StopReason::Converged`); a restoration step onto the feasible side of the active constraints at the end; multipliers, asymptotes and the KKT residual to read, re-evaluation and checkpoints. Reproduces the 2002 paper's table 8.1 and the 1987 paper's cantilever beam.
- **Continuation** (`Continuation`, the `Continue` trait): a local method run through stages of one problem, a parameter of the fitness function changed between them by a closure (a smoothing, a p-norm's p, a penalty weight), each stage ending when the method has converged or after its budget of generations, and the run only after the last (`StopReason::Converged`). Each stage starts by evaluating the point again on the changed function, with the method's state kept (`Keep::State`: Adam's averages and step count, MMA's asymptotes, a Nelder-Mead simplex, a CMA-ES distribution; L-BFGS-B's pairs optionally) or only the point (`Keep::Point`). Each stage's generations, evaluations, best value and end reported by a callback and after the run; checkpoints that resume in their stage; nothing allocated per step (tested at a million genes); in Python (`gx.Continuation` around `FirstOrder`, `Lbfgsb` or `Mma`, with Python stage callbacks).
- **Bayesian optimization** (`Bo`): for expensive black-box functions, tens to a few hundred evaluations. An initial design (the initial genomes, then a Latin hypercube; 2(n + 1) points by default), then a point per generation: a Gaussian process fitted to every evaluation, and the acquisition function (log-EI by default, EI, PI through its logarithm, or the confidence bound, settable during a run) maximized from 1,000 raw samples by L-BFGS-B with its analytic gradient from the best 10 and the best point so far, on rayon with the winner by value then start. A point is never asked twice; invalid points enter the model at the worst value; an output transform (`bo::Output::Log`) for values over orders of magnitude. Reproducible to the bit on any platform and thread count, re-evaluation and checkpoints; the model that chose each point and its acquisition readable during a run; in Python (`gx.Bo`, `gx.RunningBo`) and the `genoxide` program (`type = "bo"`).
  - **Batches** (`.batch(q)`): q points per generation, each chosen after the ones before it are added to the model with a fantasized value, the Kriging believer or the constant liar with the lowest, mean or highest value (Ginsbourger, Le Riche and Carraro 2010), evaluated at once by `Engine::parallel`.
  - **Asynchronous evaluation:** `Bo` is `Incremental`, so an `AsyncEngine` gives each worker a point as soon as it's done, chosen with the points still being evaluated fantasized; reproducible with one worker; a checkpoint keeps the pending points. `Incremental` and the `AsyncEngine` gained the extras (`prepare`, `wants`, `receive_evaluation`).
  - **Constraints:** the values of `Constrained` fitness functions and of the constrained test problems, a Gaussian process per constraint, and the acquisition weighed by the probability of feasibility (Gardner et al. 2014); before a feasible point, that probability alone.
  - **Integer genomes:** the genes rounded inside the kernel (Garrido-Merchán and Hernández-Lobato 2020), the acquisition maximized on the lattice by a hill climb (every point of a small lattice at once), the run finished once the lattice is evaluated.
- **Gaussian processes** (`model::gp`, unstable for one release): regression with a constant mean, an ARD Matérn 5/2 or squared exponential kernel, no noise by default (the model interpolates a deterministic function) or learned noise, inputs scaled to the unit cube and outputs standardized; hyperparameters by maximum marginal likelihood (Rasmussen and Williams, eq. 2.30 and 5.9) with genoxide's L-BFGS-B from fixed and seeded random starts; the posterior mean and variance with their gradients; Cholesky factorizations with a growing jitter. In Python as `gx.model.gp`.
- **Test problems** (`problems`): Sphere, the axis-parallel ellipsoid, Schwefel 1.2 and 2.26, Rastrigin, Rosenbrock, Ackley, Griewank, Levy, Zakharov, Styblinski-Tang, Michalewicz, Himmelblau, Branin, Goldstein-Price, the six-hump camel, Hartmann's functions in 3 and 6 dimensions, Shekel's with 5, 7 and 10 wells, Easom, the eggholder, Schaffer's F6, Schwefel 2.21 and 2.22, Dixon-Price, Trid, Powell's singular function, Beale, Booth, Matyas, Bohachevsky's three functions, the three-hump camel, Langermann, Shekel's foxholes, Kowalik, the sum of different powers, the step function, the quartic (with or without noise), Yao, Liu and Lin's two penalized functions, the high-conditioned elliptic, the bent cigar, the discus, BBOB's different powers, Büche-Rastrigin, the non-continuous Rastrigin, Weierstrass, Katsuura, HappyCat, HGBat, Schaffer's F7 and the rotated hyper-ellipsoid, each with its bounds, known optimum (or best known, for those found numerically) and reference, in Rust and Python, and the analytic gradient of all but seven (the eggholder, Schwefel 2.21 and 2.22, the step function, the non-continuous Rastrigin, Katsuura and the noisy quartic, whose derivative is undefined or 0 on sets of positive measure); and shift and rotation wrappers, generated from a seed, for CEC- and BBOB-style instances of any of them, which pass on the wrapped problem's gradient (by the chain rule), constraint values and Jacobian.
- **Binary and combinatorial test problems** (`problems::binary`), maximized, on bit strings: OneMax and LeadingOnes (Droste, Jansen and Wegener), Deb and Goldberg's deceptive trap in blocks of any size, with any slopes (Ackley's included), Mitchell, Forrest and Holland's royal roads R1 and R2 and their forms of any size, Kauffman and Weinberger's NK landscapes with adjacent or random neighbors, and the 0/1 knapsack with Pisinger's eleven generated instance classes (uncorrelated, weakly, strongly, inverse strongly and almost strongly correlated, subset sum, similar weights, spanner, multiple strongly correlated, profit ceiling and circle) or given items. NK landscapes and knapsack instances are drawn from a seed with the portable random numbers, the same on every platform, and their optimum is computed exactly: by dynamic programming (the knapsack, and NK landscapes with adjacent neighbors) or by evaluating every string in Gray code order (small NK landscapes). In Rust and Python.
- **Constrained test problems:** CEC 2006's g01-g24 (`problems::cec2006`), and the engineering design problems (`problems::engineering`): the welded beam in two forms, the pressure vessel, the tension/compression spring, the speed reducer, the gear train (integer), the three-bar truss, the cantilever beam and the car side impact, each with its optimum or best known solution and references, in Rust and Python. Those with inequalities only give their constraints' values one by one to the algorithms that use them.

## Multi-objective

- **Algorithms:** NSGA-II, NSGA-III, SPEA2, MOEA/D, SMS-EMOA; MOEA/D-DE (Li and Zhang, 2009), differential evolution in place of MOEA/D's crossover, for Pareto sets whose genes are linked and for constrained problems, checked against the paper's F2.
- **With:** constraints, duplicate elimination, a Pareto archive.
- **Indicators:** hypervolume, IGD, IGD+, GD, spread.
- **Test problems** (`multi::problems`): ZDT1-6 (ZDT5 on bit strings), DTLZ1-7, WFG1-9 (any number of objectives, checked against the authors' toolkit), Schaffer's two, Fonseca and Fleming's, Kursawe's, Poloni's and Viennet's three, and the constrained BNH, SRN, TNK, OSY and CONSTR, each with its optimal front where it's known and its reference, in Rust and Python.
- **Constrained test problems of tunable difficulty** (`multi::problems`): CTP1-8 (Deb, Pratap and Meyarivan), whose constraints make the front disconnected, a set of points or hidden behind infeasible bands, and Jain and Deb's constrained DTLZ problems C1-DTLZ1, C1-DTLZ3, C2-DTLZ2, convex C2-DTLZ2, C3-DTLZ1 and C3-DTLZ4 for any number of objectives, with their fronts, in Rust and Python.
- **More test problems** (`multi::problems`): Deb and Jain's convex DTLZ2, scaled DTLZ1 and DTLZ2 and inverted DTLZ1, and Ma and Wang's constrained MW1-14, with fronts derived from their definitions, in Rust and Python.
- **Advanced constrained suites** (`multi::problems`): the DTLZ report's constrained DTLZ8 and DTLZ9, Li et al.'s DC-DTLZ problems (DC1-DC3 on DTLZ1 and DTLZ3, constraints on the decision variables) and Fan et al.'s DAS-CMOP1-9, whose difficulty triplet (the paper's sixteen, or any) sets how hard their constraints make diversity, feasibility and convergence, with fronts derived or sampled from their definitions, in Rust and Python.
- **Engineering design problems with several objectives** (`multi::problems::engineering`): the two-bar and four-bar trusses, the welded beam, the disc brake and the speed reducer (two objectives), the car side impact, the rocket injector, vehicle crashworthiness and conceptual marine design (three) and water resource planning (five), the trusses' and water resource planning's fronts derived from their definitions, in Rust and Python.

## Engine

- **Stop conditions:** target, generations, evaluations, time, stagnation, custom.
- **Evaluation:**
  - parallel
  - batch: a whole generation in one call, for SIMD, GPUs or remote services
  - asynchronous: for slow fitness functions whose time varies
- **Island model:** GA or DE islands, with ring, fully connected or random migration, or isolated islands that never migrate (e.g. different settings side by side, or independent starts) run as one algorithm.
- **Parameter control:** change an algorithm's rates, operators and coefficients between generations, e.g. an annealed mutation step or a decreasing inertia weight, from the engine's `control` hook (in Python, `run(..., control=...)`); each island on a schedule of its own.
- **A fitness function that changes during a run:** the algorithms re-evaluate what they keep, e.g. after adapting penalty weights, without comparing old and new values, in Rust and Python.
- **Extras with the fitness:** a fitness function returns what it computed along with the fitness (`Evaluated`), e.g. the terms of a penalty or a secondary measure; the engines keep it for the population and the best, for observers, the hall of fame and the outcome, without evaluating again and without changing the search.
- **Gradients for gradient-based methods:** a fitness function supplies the gradient of its score along with it (`Differentiable` wraps a closure; a batch form takes a generation's gradients in one flat buffer), or an algorithm estimates it by forward or central differences, with the steps of Gill, Murray, Saunders and Wright, every point inside the bounds and fixed genes skipped, evaluated in one parallel or batch round; `gradient::check` tests a hand-written gradient against central differences. Algorithms ask for gradients only when they need them: the engine's path for every other algorithm is unchanged.
- **Acquisition functions** (`algorithm::bo::acquisition`), the building blocks of Bayesian optimization for any surrogate model that gives a mean and a standard deviation: expected improvement, its logarithm computed stably where it underflows (Ament et al. 2023's LogEI), the probability of improvement and the upper confidence bound. Portable `erf`, `erfc` and the scaled `erfcx` in `genoxide::math`.
- **Constraints:** Deb's feasibility rules (a fitness function returns a score and a constraint violation), and penalty functions. A fitness function can also give each inequality constraint's value and the constraint Jacobian (`Constrained`, a closure), for the methods that use them, such as MMA, while every other algorithm takes it as a score and a violation.
- **Cancellation**, and **checkpoints** to resume a run (`serde` feature).
- **Observers:** statistics per generation, hall of fame, progress lines, `tracing`.

## Beyond Rust

- **Python:** `pip install genoxide`, with numpy genomes and vectorized fitness functions. See [python/README.md](../python/README.md).
- **Command line:** the `genoxide` program runs an optimization described in a TOML or JSON file. The fitness function is any program, in any language, that reads a genome per line and writes its fitness. See [cli.md](cli.md).
- **Browsers:** genoxide runs in web pages and Node (`wasm32-unknown-unknown`) with the feature `wasm_js`: `cargo add genoxide --features wasm_js`. A seeded run gives the same results there, to the bit. Evaluation is on one thread, and the asynchronous engine, which needs threads, returns an error.

  ```text
  cargo install genoxide --features cli
  genoxide run sphere.toml
  ```

## Examples

Each example in [examples/](../examples/) is a folder with the same program in Rust and Python, and a README that cites the problem's source and its known optimum.

```text
cargo run --release --example one_max             # binary genome, GA
cargo run --release --example leading_ones        # the (1+1) evolutionary algorithm, Θ(n²) steps
cargo run --release --example deceptive_trap      # fully deceptive blocks, solved by two-point crossover
cargo run --release --example royal_road_r1       # hill climbing beats a GA on the royal road R1
cargo run --release --example royal_road_r2       # the hierarchical royal road R2, a GA
cargo run --release --example nk_landscape        # an NK landscape, iterated local search against exhaustive search
cargo run --release --example knapsack            # Pisinger's knapsack instances, Deb's rules and dynamic programming
cargo run --release --example n_queens            # permutation, (μ+λ)
cargo run --release --example tsp_berlin52        # TSPLIB berlin52, simulated annealing with 2-opt moves
cargo run --release --example jobshop_ft06        # job shop ft06, permutation with repetition
cargo run --release --example rastrigin           # real-valued, CMA-ES with IPOP restarts and L-SHADE
cargo run --release --example himmelblau          # four global minima, by restarts of a local search
cargo run --release --example nelder_mead         # Rosenbrock from (-1.2, 1), the Nelder-Mead simplex method
cargo run --release --example nelder_mead_himmelblau  # four global minima, by Nelder-Mead with random restarts
cargo run --release --example lbfgsb              # Rosenbrock in 100 dimensions, L-BFGS-B, analytic gradient against forward differences
cargo run --release --example lbfgsb_bounds       # a minimum on the bound, landed on exactly by L-BFGS-B
cargo run --release --example polish              # SHADE on Rastrigin, then L-BFGS-B from its best to f = 0
cargo run --release --example adam                # 100,000 values smoothed to the exact answer, by Adam with a schedule
cargo run --release --example mma                 # a million variables and one constraint, by MMA, to the closed-form minimum
cargo run --release --example continuation        # a tilted Rastrigin through 6 Gaussian smoothings, L-BFGS-B, to the global minimum
cargo run --release --example bayesian_optimization  # Branin in 31 evaluations, a Gaussian process and log-EI, then a polish of its mean
cargo run --release --example bo_hartmann6           # Hartmann 6-D in batches of 4 evaluated in parallel: 15 rounds where one point a round takes 36
cargo run --release --example bo_asynchronous        # 4 workers on evaluations of uneven duration, each new point chosen with the pending ones fantasized
cargo run --release --example bo_constrained         # Gramacy et al.'s toy problem to within 1e-5 by the probability of feasibility
cargo run --release --example pressure_vessel     # constrained mixed discrete-continuous design, SHADE
cargo run --release --example welded_beam         # constrained design in two forms, SHADE
cargo run --release --example gear_train          # integer genome, genetic algorithm
cargo run --release --example zdt1                # two objectives, NSGA-II, hypervolume
cargo run --release --example bnh                 # two objectives and two constraints, NSGA-II, IGD+
cargo run --release --example kursawe             # a disconnected front, SPEA2 and NSGA-II
cargo run --release --example dtlz2_3obj          # three objectives, NSGA-III, hypervolume
cargo run --release --example xor_neuroevolution  # a 2-2-1 neural network's weights, CMA-ES
cargo run --release --example xor_neat            # NEAT evolves a network's structure and weights for XOR
cargo run --release --example koza_quartic        # genetic programming finds x^4 + x^3 + x^2 + x exactly
cargo run --release --example double_pole         # a network balances two poles for 100,000 steps, CMA-ES
cargo run --release --example double_pole_no_velocities  # the same with a recurrent network, no velocities
cargo run --release --example two_spirals         # 2,545 weights tell two spirals apart, OpenAI's ES
cargo run --release --example multiplexer_11      # Koza's 11-multiplexer, all 2048 cases, double tournament
cargo run --release --example abs_typed           # strongly typed GP: |x| from a comparison and a conditional
cargo run --release --example nguyen_all          # Nguyen's twelve regression problems, with and without linear scaling
cargo run --release --example accuracy_and_size   # NSGA-II on trees: the front of error against size
cargo run --release --example asynchronous        # a slow fitness function, asynchronous evaluation
cargo run --release --manifest-path examples/gpu/Cargo.toml  # neuroevolution on the GPU, with wgpu
python examples/tsp_berlin52/main.py              # the same in Python, for all but asynchronous and gpu
```
