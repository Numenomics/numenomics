//! Single development case. The parent enforces the same deadline on both arms.
use numenomics_vnext::tce::experiment::{Policy, measure};
use paper_evals::{compute_rhat_ess, runners::run_method, sample_mean_sd, suites::build_targets};
use serde_json::json;
use std::io::{BufWriter, Write};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [name, seed, arm, path] = args.as_slice() else {
        panic!("expected TARGET SEED POLICY OUTPUT")
    };
    let policy = match arm.as_str() {
        "current" => Policy::Current,
        "capped" => Policy::Capped,
        _ => panic!("invalid policy"),
    };
    let target = build_targets(None)
        .into_iter()
        .find(|t| t.name() == name && !t.locked_ood())
        .expect("expected development target");
    eprintln!("benchmark_phase pilot");
    let (record, trace) = measure(policy, || {
        run_method(
            &target,
            "Cascade_vNext",
            seed.parse().expect("expected seed"),
        )
    });
    let mut row = serde_json::to_value(&record).unwrap();
    row["policy"] = json!(arm);
    row["route"] = json!(trace.readout.map(|_| "Tce"));
    row["phase_seconds"] = json!(trace.phases);
    row["readout"] = json!(trace.readout);
    row["polished"] = json!(trace.polished);
    if let Some(st) = &trace.stationary {
        row["kernel"] = json!(st.kernel);
        row["stationary_evals"] = json!(st.n_evals);
        row["trapped"] = json!(st.trapped);
        row["convergence"] = json!(st.convergence);
        // Same statistic as the local NUTS rows, after mapping back to target coordinates.
        row["original_split_rhat"] = json!(compute_rhat_ess(&st.chains, target.dim()).0);
    }
    if !trace.draws.is_empty() {
        let (mean, sd) = sample_mean_sd(&trace.draws, target.dim());
        row["mean"] = json!(mean);
        row["sd"] = json!(sd);
        if let Some((mu, sigma)) = target.ref_moments() {
            let error = |x: &[f64], y: &[f64]| {
                x.iter()
                    .zip(y)
                    .zip(&sigma)
                    .map(|((a, b), s)| (a - b).abs() / s.abs().max(1e-8))
                    .collect::<Vec<_>>()
            };
            row["mean_errors"] = json!(error(&mean, &mu));
            row["sd_errors"] = json!(error(&sd, &sigma));
        }
    }
    // Keep chain boundaries. The polished sample has no chain interpretation.
    let mut file = BufWriter::new(std::fs::File::create_new(path).unwrap());
    serde_json::to_writer(
        &mut file,
        &(trace.stationary.as_ref().map(|s| &s.chains), &trace.draws),
    )
    .unwrap();
    file.flush().unwrap();
    println!("{row}");
}
