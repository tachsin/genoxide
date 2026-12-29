//! Seeded runs of several algorithms, each summed up to the bit in a line of text. The tests compare
//! the lines with `expected.txt`, natively and in a browser: the same file for both.

use genoxide::Objective::Minimize;
use genoxide::genome::Genome;
use genoxide::neat::{Neat, Network};
use genoxide::prelude::*;
use genoxide::problems::{Branin, Problem};
use genoxide::{checkpoint, math};
use std::f64::consts::TAU;

/// Every run, a line each.
pub fn runs() -> Result<String> {
    let lines = [
        ga_binary()?,
        ga_permutation()?,
        de()?,
        cmaes()?,
        neat()?,
        bo()?,
        nsga2()?,
    ];
    Ok(lines.concat())
}

// a line: the run's name, generations and evaluations, and a hash of the bits of `numbers`
fn line(
    name: &str,
    generations: u64,
    evaluations: u64,
    numbers: impl IntoIterator<Item = f64>,
) -> String {
    // FNV-1a
    let hash = numbers
        .into_iter()
        .flat_map(|number| number.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{name}: {generations} generations, {evaluations} evaluations, {hash:016x}\n")
}

fn summary<G: Genome>(
    name: &str,
    outcome: &Outcome<G>,
    genome: impl IntoIterator<Item = f64>,
) -> String {
    let best = outcome.best_fitness().score().expect("a valid best");
    let numbers = [best].into_iter().chain(genome);
    line(name, outcome.generations(), outcome.evaluations(), numbers)
}

// Rastrigin's function, with genoxide's portable cosine
fn rastrigin(x: &Reals) -> f64 {
    x.iter()
        .map(|xi| 10.0 + xi * xi - 10.0 * math::cos(TAU * xi))
        .sum()
}

/// OneMax: a genetic algorithm that the tests seed and stop as they like.
pub fn one_max(seed: Option<u64>) -> Result<impl Algorithm<Genome = Bits>> {
    let ga = Ga::builder(Binary::new(100)?)
        .population_size(50)
        .select(Tournament::new(3)?)
        .crossover(UniformCrossover::new())
        .mutate(BitFlip::per_gene(0.01)?);
    match seed {
        Some(seed) => ga.seed(seed).build(),
        None => ga.build(),
    }
}

fn ga_binary() -> Result<String> {
    let engine = Engine::new(one_max(Some(1))?, |x: &Bits| x.count_ones() as f64);
    // in browsers rayon has one thread, the one that asks
    #[cfg(feature = "parallel")]
    let engine = engine.parallel(true);
    let outcome = { engine }.stop_when(Stop::generations(30)).run()?;
    let genes: Vec<f64> = outcome.best_genome().iter().map(f64::from).collect();
    Ok(summary("GA, bits", &outcome, genes))
}

fn ga_permutation() -> Result<String> {
    let ga = Ga::builder(Permutation::new(40)?)
        .population_size(60)
        .select(Tournament::new(3)?)
        .crossover(EdgeRecombinationCrossover)
        .mutate(InversionMutation)
        .minimize()
        .seed(2)
        .build()?;
    // a tour of 40 points on a spiral
    let point = |city: usize| {
        let angle = city as f64 * 2.4;
        let radius = city as f64;
        (radius * math::cos(angle), radius * math::sin(angle))
    };
    let length = |tour: &Order| {
        (0..tour.len())
            .map(|i| {
                let (a, b) = (point(tour[i]), point(tour[(i + 1) % tour.len()]));
                ((a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)).sqrt()
            })
            .sum::<f64>()
    };
    let outcome = Engine::new(ga, length)
        .stop_when(Stop::generations(40))
        .run()?;
    let genes: Vec<f64> = outcome
        .best_genome()
        .iter()
        .map(|&city| city as f64)
        .collect();
    Ok(summary("GA, permutation", &outcome, genes))
}

fn de() -> Result<String> {
    // half of the run, saved and loaded: the checkpoint's bytes work there too
    let de = De::builder(Real::uniform(8, -5.12..=5.12)?)
        .minimize()
        .seed(3)
        .build()?;
    let mut engine = Engine::new(de, rastrigin).stop_when(Stop::generations(25));
    engine.run()?;
    let mut bytes = Vec::new();
    checkpoint::save(&engine.into_algorithm(), &mut bytes)?;
    let de: De = checkpoint::load(bytes.as_slice())?;
    let outcome = Engine::new(de, rastrigin)
        .stop_when(Stop::generations(50))
        .run()?;
    let genes: Vec<f64> = outcome.best_genome().to_vec();
    Ok(summary("DE, resumed", &outcome, genes))
}

fn cmaes() -> Result<String> {
    let cmaes = Cmaes::builder(Real::uniform(8, -5.12..=5.12)?)
        .restarts(cmaes::Restarts::Ipop)
        .minimize()
        .seed(4)
        .build()?;
    let outcome = Engine::new(cmaes, rastrigin)
        .stop_when(Stop::evaluations(4_000))
        .run()?;
    let genes: Vec<f64> = outcome.best_genome().to_vec();
    Ok(summary("CMA-ES", &outcome, genes))
}

fn neat() -> Result<String> {
    let xor = |network: &Network| {
        let mut evaluator = network
            .feed_forward()
            .expect("feed-forward by construction");
        let mut output = [0.0];
        let error: f64 = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
        .iter()
        .map(|[a, b, target]| {
            evaluator.activate(&[*a, *b], &mut output);
            (output[0] - target).abs()
        })
        .sum();
        (4.0 - error) * (4.0 - error)
    };
    let neat = Neat::builder(2, 1).seed(5).build()?;
    let outcome = Engine::new(neat, xor)
        .stop_when(Stop::generations(40))
        .run()?;
    let weights: Vec<f64> = outcome
        .best_genome()
        .connections()
        .iter()
        .map(|c| c.weight())
        .collect();
    Ok(summary("NEAT", &outcome, weights))
}

fn bo() -> Result<String> {
    let bo = Bo::builder(Branin.representation())
        .minimize()
        .seed(6)
        .build()?;
    let outcome = Engine::new(bo, Branin)
        .stop_when(Stop::evaluations(15))
        .run()?;
    let genes: Vec<f64> = outcome.best_genome().to_vec();
    Ok(summary("Bayesian optimization", &outcome, genes))
}

fn nsga2() -> Result<String> {
    let zdt1 = |x: &Reals| {
        let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
        [x[0], g * (1.0 - (x[0] / g).sqrt())]
    };
    let nsga2 = Nsga2::builder(Real::uniform(10, 0.0..=1.0)?, [Minimize, Minimize])
        .population_size(40)
        .crossover(SimulatedBinaryCrossover::new(15.0)?)
        .mutate(PolynomialMutation::per_gene(0.1, 20.0)?)
        .seed(7)
        .build()?;
    let outcome = MultiEngine::new(nsga2, zdt1)
        .stop_when(Stop::generations(40))
        .run()?;
    let front: Vec<f64> = outcome.front_values().into_iter().flatten().collect();
    Ok(line(
        "NSGA-II",
        outcome.generations(),
        outcome.evaluations(),
        front,
    ))
}
