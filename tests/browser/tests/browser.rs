//! Natively `cargo test`; in Node and browsers as in CI's job `browser`.

use genoxide::prelude::*;
use genoxide_browser_tests::{one_max, runs};
use std::time::Duration;
#[cfg(target_family = "wasm")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A change to the seeded results is a breaking change (CONTRIBUTING.md): only with one, put the
/// lines this test prints in `expected.txt`.
#[test]
fn seeded_runs_give_the_same_bits_everywhere() {
    let actual = runs().expect("valid settings");
    // Git may check the file out with Windows' line ends
    let expected = include_str!("expected.txt").replace("\r\n", "\n");
    assert!(
        actual == expected,
        "expected:\n{expected}\nactual:\n{actual}"
    );
}

#[test]
fn without_a_seed_every_run_differs() {
    let best = || {
        let ga = one_max(None).expect("valid settings");
        let mut engine = Engine::new(ga, |x: &Bits| x.count_ones() as f64);
        engine = engine.stop_when(Stop::generations(1));
        engine.run().expect("a run").best_genome().to_string()
    };
    // 100 random bits: equal by chance once in far more runs than there will ever be
    assert_ne!(best(), best());
}

#[test]
fn the_time_passes_and_stops_a_run() {
    let limit = Duration::from_millis(50);
    let ga = one_max(Some(1)).expect("valid settings");
    let outcome = Engine::new(ga, |x: &Bits| x.count_ones() as f64)
        .stop_when(Stop::time(limit))
        .run()
        .expect("a run");
    assert_eq!(outcome.stop_reason(), StopReason::Time);
    assert!(outcome.elapsed() >= limit, "{:?}", outcome.elapsed());
}

/// Browsers have no threads for it: an error, not a panic.
#[cfg(target_family = "wasm")]
#[test]
fn the_asynchronous_engine_is_an_error() {
    let ga = Ga::builder(Real::uniform(3, -5.12..=5.12).expect("valid bounds"))
        .population_size(10)
        .select(Tournament::new(3).expect("a valid size"))
        .crossover(UniformCrossover::new())
        .mutate(UniformMutation::per_gene(0.3).expect("a valid rate"))
        .minimize()
        .seed(1)
        .build_steady()
        .expect("valid settings");
    let error = AsyncEngine::new(ga, |x: &Reals| x.iter().sum::<f64>())
        .stop_when(Stop::evaluations(100))
        .run()
        .expect_err("no threads");
    assert!(
        matches!(
            &error,
            Error::InvalidSetting {
                setting: "workers",
                ..
            }
        ),
        "{error}"
    );
}
