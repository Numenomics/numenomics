use cascade_next::{Density, Search, Transport, sample_local_tails, sample_search};
use std::cell::Cell;

#[derive(Default)]
struct Student(Cell<usize>);

impl Density for Student {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        // Six dimensions and three degrees of freedom.
        self.0.set(self.0.get() + 1);
        let squared = x.iter().map(|v| v * v).sum::<f64>();
        if let Some(g) = gradient {
            for (dst, src) in g.iter_mut().zip(x) {
                *dst = -9. * src / (3. + squared);
            }
        }
        -4.5 * (squared / 3.).ln_1p()
    }
}

#[test]
fn radial_target_preserves_parent_draws_and_charges_probes() {
    let target = Student::default();
    let parent = sample_local_tails(&target, 6, 48, 10_000, 817).unwrap();
    assert_eq!(parent.proposal, Transport::Radial);
    assert_eq!(target.0.replace(0), parent.evaluations);
    for search in [Search::Guided, Search::Random] {
        let run = sample_search(&target, 6, 48, 10_000, 817, search).unwrap();
        assert_eq!(run.proposal, Transport::Radial);
        assert_eq!(run.draws, parent.draws);
        assert_eq!(run.evaluations, parent.evaluations + 96);
        assert_eq!(target.0.replace(0), run.evaluations);
    }
}
