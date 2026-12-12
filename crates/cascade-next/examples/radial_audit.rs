//! Separate pilot replay over a line-oriented log-density and gradient oracle.
//! This diagnostic never supplies draws to the scoring harness.
use cascade_next::{Density, Search, audit_radial};
use std::io::{self, Write};

struct Oracle;

fn read_values() -> Vec<f64> {
    let mut line = String::new();
    io::stdin().read_line(&mut line).unwrap();
    line.split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect()
}

impl Density for Oracle {
    fn evaluate(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let mut out = io::stdout().lock();
        write!(out, "{}", if grad.is_some() { "grad" } else { "lp" }).unwrap();
        for v in x {
            write!(out, " {v}").unwrap();
        }
        writeln!(out).unwrap();
        out.flush().unwrap();
        let result = read_values();
        if let Some(g) = grad {
            g.copy_from_slice(&result[1..]);
        }
        result[0]
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let d = args[0].parse().unwrap();
    let seed = args[1].parse().unwrap();
    let (local, search) = match args[2].as_str() {
        "local_tails" => (true, None),
        "guided" => (true, Some(Search::Guided)),
        "random_ray" => (true, Some(Search::Random)),
        "ensemble" => (false, None),
        _ => panic!("unsupported diagnostic"),
    };
    let n: usize = args[3].parse().unwrap();
    let accepted = audit_radial(&Oracle, d, seed, local, search, |count, score| {
        println!("probe {count}");
        io::stdout().flush().unwrap();
        for _ in 0..n {
            let x = read_values();
            assert_eq!(x.len(), d);
            println!("score {}", score(&x));
        }
    });
    println!("accepted {accepted}");
}
