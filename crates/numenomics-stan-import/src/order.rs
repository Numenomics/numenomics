//! Stable topological order.

use std::collections::BTreeSet;

/// Orders `0..deps.len()` so that every item follows its dependencies. Among
/// items that are ready, the lowest index goes first, so an order that is
/// already valid is unchanged.
///
/// # Errors
/// Returns one dependency cycle, each item depending on the next.
pub(crate) fn topological(deps: &[BTreeSet<usize>]) -> Result<Vec<usize>, Vec<usize>> {
    let mut missing: Vec<usize> = deps.iter().map(BTreeSet::len).collect();
    let mut dependents = vec![Vec::new(); deps.len()];
    for (item, item_deps) in deps.iter().enumerate() {
        for &dep in item_deps {
            dependents[dep].push(item);
        }
    }
    let mut ready: BTreeSet<usize> = (0..deps.len()).filter(|&i| missing[i] == 0).collect();
    let mut order = Vec::with_capacity(deps.len());
    while let Some(item) = ready.pop_first() {
        order.push(item);
        for &next in &dependents[item] {
            missing[next] -= 1;
            if missing[next] == 0 {
                ready.insert(next);
            }
        }
    }
    let Some(start) = (0..deps.len()).find(|&i| missing[i] > 0) else {
        return Ok(order);
    };
    // Every blocked item has a blocked dependency, so this walk must repeat.
    let mut path = vec![start];
    loop {
        let last = path[path.len() - 1];
        let next = deps[last]
            .iter()
            .copied()
            .find(|&d| missing[d] > 0)
            .expect("a blocked item has a blocked dependency");
        if let Some(first) = path.iter().position(|&i| i == next) {
            return Err(path.split_off(first));
        }
        path.push(next);
    }
}

#[cfg(test)]
mod tests {
    use super::topological;
    use std::collections::BTreeSet;

    fn deps(edges: &[&[usize]]) -> Vec<BTreeSet<usize>> {
        edges.iter().map(|d| d.iter().copied().collect()).collect()
    }

    #[test]
    fn keeps_a_valid_order_and_moves_only_what_must_move() {
        assert_eq!(topological(&deps(&[&[], &[0], &[]])), Ok(vec![0, 1, 2]));
        assert_eq!(
            topological(&deps(&[&[], &[0, 3], &[1], &[]])),
            Ok(vec![0, 3, 1, 2])
        );
    }

    #[test]
    fn reports_the_cycle_without_items_that_only_lead_to_it() {
        assert_eq!(topological(&deps(&[&[1], &[2], &[1]])), Err(vec![1, 2]));
        assert_eq!(topological(&deps(&[&[0]])), Err(vec![0]));
    }
}
