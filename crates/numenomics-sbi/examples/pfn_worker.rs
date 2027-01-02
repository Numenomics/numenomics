//! Legacy JSON Lines bridge for `numenomics.pfn_worker.v2` (requires `legacy-pfn`).
//! Superseded by `examples/pfn_v2_worker.rs` (`numenomics.pfn_v2_worker.v1`).
#![allow(deprecated)]

use std::io::{self, BufRead, Write};

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::pfn::{
    Context, DYADIC_M, DeFinettiEpistemicPFN, FROZEN_SCHEMA, FrozenPfn, JointPrediction, PfnConfig,
    Query, TrainingState, TrainingTask, VisibleSpec,
};
use serde::Deserialize;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Ping,
    Init {
        seed: u64,
        #[serde(default)]
        config: PfnConfig,
    },
    TrainBatch {
        tasks: Vec<TrainingTask>,
    },
    Freeze,
    Load {
        artifact: Box<FrozenPfn>,
    },
    Predict {
        spec: VisibleSpec,
        context: Context,
        queries: Vec<Query>,
    },
    EvalProbes {
        spec: VisibleSpec,
        context: Context,
        queries: Vec<Query>,
        probe_y: Vec<f64>,
        probe_p: Vec<f64>,
        linear_weights: Vec<f64>,
        #[serde(default)]
        n_draws: usize,
        #[serde(default)]
        draw_seed: u64,
    },
}

#[derive(Default)]
enum Worker {
    #[default]
    Empty,
    Training(Box<(DeFinettiEpistemicPFN, TrainingState)>),
    Frozen(Box<FrozenPfn>),
}

impl Worker {
    fn snapshot(&self) -> Result<FrozenPfn> {
        match self {
            Self::Training(state) => Ok(state.0.clone().freeze()?),
            Self::Frozen(model) => Ok((**model).clone()),
            Self::Empty => Err("init or load a PFN first".into()),
        }
    }

    fn predict(
        &self,
        spec: &VisibleSpec,
        context: &Context,
        queries: &[Query],
    ) -> Result<JointPrediction> {
        let snapshot;
        let model = if let Self::Frozen(model) = self {
            model.as_ref()
        } else {
            snapshot = self.snapshot()?;
            &snapshot
        };
        Ok(model.condition(context, spec)?.predict(queries)?)
    }

    fn handle(&mut self, line: &str) -> Result<Value> {
        let mut response = match serde_json::from_str(line)? {
            Request::Ping => json!({"protocol":"numenomics.pfn_worker.v2","dyadic_m":DYADIC_M}),
            Request::Init { seed, config } => {
                let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
                let model = DeFinettiEpistemicPFN::new(config, &mut rng)?;
                let state = model.training_state();
                *self = Self::Training(Box::new((model, state)));
                json!({})
            }
            Request::TrainBatch { tasks } => {
                let Self::Training(state) = self else {
                    return Err("init a trainable PFN before train_batch".into());
                };
                let (model, optimizer) = state.as_mut();
                serde_json::to_value(model.train_batch(&tasks, optimizer)?)?
            }
            Request::Freeze => {
                let model = self.snapshot()?;
                let result = json!({"schema":FROZEN_SCHEMA,"train_steps":model.train_steps(),"train_tasks":model.train_tasks(),"artifact":model});
                *self = Self::Frozen(Box::new(model));
                result
            }
            Request::Load { artifact } => {
                *self = Self::Frozen(artifact);
                json!({})
            }
            Request::Predict {
                spec,
                context,
                queries,
            } => {
                let prediction = self.predict(&spec, &context, &queries)?;
                let mut table = serde_json::to_value(prediction.table())?;
                table["continuous_law"] = serde_json::to_value(prediction.continuous_law())?;
                if prediction.continuous_law().is_some() {
                    table["continuous_law"]["kind"] = json!("elliptical_mixture");
                }
                table
            }
            Request::EvalProbes {
                spec,
                context,
                queries,
                probe_y,
                probe_p,
                linear_weights,
                n_draws,
                draw_seed,
            } => {
                let law = self.predict(&spec, &context, &queries)?;
                probes(
                    &law,
                    &probe_y,
                    &probe_p,
                    &linear_weights,
                    n_draws,
                    draw_seed,
                )?
            }
        };
        response["ok"] = json!(true);
        Ok(response)
    }
}

fn probes(
    law: &JointPrediction,
    y: &[f64],
    p: &[f64],
    weights: &[f64],
    n_draws: usize,
    seed: u64,
) -> Result<Value> {
    let joint = law.log_prob(y)?;
    let moments = law.linear_moments(weights)?;
    if n_draws.saturating_add(p.len()).saturating_mul(y.len()) > 1 << 24
        || p.iter().any(|&v| !(v > 0. && v < 1.))
    {
        return Err("invalid probe dimensions or probabilities".into());
    }
    let mut log_probs = Vec::new();
    let mut cdfs = Vec::new();
    let mut crps = Vec::new();
    let mut quantiles = Vec::new();
    for (j, &value) in y.iter().enumerate() {
        let marginal = law.marginal(j)?;
        log_probs.push(marginal.log_prob(value)?);
        cdfs.push(marginal.cdf(value)?);
        crps.push(marginal.crps(value)?);
        quantiles.push(
            p.iter()
                .map(|&v| marginal.quantile(v))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        );
    }
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
    let draws = (0..n_draws)
        .map(|_| law.draw(&mut rng))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(
        json!({"joint_log_prob":joint,"marginal_log_probs":log_probs,"marginal_cdfs":cdfs,
        "marginal_crps":crps,"marginal_quantiles":quantiles,"linear_mean":moments.mean,
        "linear_var":moments.variance,"draws":draws}),
    )
}

fn main() -> io::Result<()> {
    let mut worker = Worker::Empty;
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let response = worker
            .handle(&line?)
            .unwrap_or_else(|e| json!({"ok":false,"error":e.to_string()}));
        serde_json::to_writer(&mut stdout, &response)?;
        writeln!(stdout)?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_sbi::pfn::synthetic;

    #[test]
    fn disabled_continuous_head_stays_null_on_v2() {
        let mut worker = Worker::Empty;
        worker
            .handle(r#"{"cmd":"init","seed":1,"config":{"emit_continuous_law":false}}"#)
            .unwrap();
        let task = synthetic::nig(1);
        let prediction = worker.handle(&json!({
            "cmd":"predict", "spec":task.spec, "context":task.context, "queries":task.queries
        }).to_string()).unwrap();
        assert_eq!(prediction.get("continuous_law"), Some(&Value::Null));
    }

    #[test]
    fn protocol_recovers_from_errors_and_replays_frozen_predictions() {
        let mut worker = Worker::Empty;
        assert!(worker.handle("{").is_err());
        let task = synthetic::nig(23);
        let mut request = json!({
            "cmd":"predict", "spec":task.spec, "context":task.context, "queries":task.queries
        });
        assert!(worker.handle(&request.to_string()).is_err());
        let ping = worker.handle(r#"{"cmd":"ping"}"#).unwrap();
        assert_eq!(ping["protocol"], "numenomics.pfn_worker.v2");
        worker
            .handle(r#"{"cmd":"init","seed":123,"config":{}}"#)
            .unwrap();
        let train = json!({"cmd":"train_batch","tasks":[task]}).to_string();
        let report = worker.handle(&train).unwrap();
        assert_eq!(report["total_steps"], 1);
        let frozen = worker.handle(r#"{"cmd":"freeze"}"#).unwrap();
        assert!(worker.handle(&train).is_err());
        let table = worker.handle(&request.to_string()).unwrap();
        assert_eq!(table["n_queries"], 4);
        assert_eq!(table["dyadic_m"], DYADIC_M);
        assert_eq!(table["continuous_law"]["kind"], "elliptical_mixture");
        assert_eq!(frozen["schema"], "numenomics.frozen_pfn.v1");
        let mut fresh = Worker::Empty;
        let mut load = json!({"cmd":"load","artifact":frozen["artifact"]});
        fresh.handle(&load.to_string()).unwrap();
        assert_eq!(fresh.handle(&request.to_string()).unwrap(), table);
        request["cmd"] = json!("eval_probes");
        request["probe_y"] = json!(task.outcomes);
        request["probe_p"] = json!([0.1, 0.5, 0.9]);
        request["linear_weights"] = json!([1., -1., 1., -1.]);
        request["n_draws"] = json!(8);
        request["draw_seed"] = json!(12345);
        let probes = worker.handle(&request.to_string()).unwrap();
        load["artifact"]["schema"] = json!("incompatible");
        assert!(fresh.handle(&load.to_string()).is_err());
        assert_eq!(fresh.handle(&request.to_string()).unwrap(), probes);
        request["queries"][0]["outcome"] = json!(0.1);
        assert!(fresh.handle(&request.to_string()).is_err());
    }
}
