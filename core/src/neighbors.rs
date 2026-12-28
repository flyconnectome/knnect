//! Exact nearest neighbours of all rows of a table, using all processor cores.

use crate::knn::{Best, Metric, Rows, Shard, Table};
use rayon::prelude::*;

/// Rows in one shard. More of them make better use of each column that is looked up, as long
/// as the running scores (4 bytes per row) stay in the processor cache.
const SHARD: usize = 65_536;
/// Queries that are handled together.
const BATCH: usize = 64;

/// A shard with rows of a single group.
struct Part {
    shard: Shard,
    /// The number of each row in the table, ascending.
    ids: Vec<u32>,
    group: usize,
}

/// Finds the `k` nearest neighbours of each row in every group, not counting the row itself.
///
/// `groups` gives the group of each row, as a number below `n_groups`. With more than one group,
/// neighbours cannot all come from the same one where groups differ systematically, as
/// connectomes do.
///
/// Returns the row numbers and distances of `k * n_groups` neighbours per row, nearest first. Of
/// equally near ones, those with the lowest numbers are kept. Missing ones are `u32::MAX`,
/// infinitely far away.
pub fn neighbors(rows: Rows, cols: usize, k: usize, metric: Metric, groups: &[u32], n_groups: usize) -> (Vec<u32>, Vec<f32>) {
    search(rows, cols, k, metric, groups, n_groups, SHARD)
}

fn search(
    rows: Rows, cols: usize, k: usize, metric: Metric, groups: &[u32], n_groups: usize, shard: usize,
) -> (Vec<u32>, Vec<f32>) {
    let (n, width) = (rows.len(), k * n_groups);
    let (mut indices, mut distances) = (vec![u32::MAX; n * width], vec![f32::INFINITY; n * width]);
    if n == 0 || width == 0 {
        return (indices, distances);
    }
    let mut members = vec![vec![]; n_groups];
    for (i, &g) in groups.iter().enumerate() {
        members[g as usize].push(i as u32);
    }
    let parts: Vec<Part> = members
        .par_iter()
        .enumerate()
        .flat_map_iter(|(group, ids)| ids.chunks(shard).map(move |ids| (group, ids)))
        .map(|(group, ids)| {
            let own = Table::pick(rows, ids);
            Part { shard: Shard::new(own.rows(), cols, metric, &[], cols), ids: ids.to_vec(), group }
        })
        .collect();
    let largest = parts.iter().map(|p| &p.shard).max_by_key(|s| s.len()).expect("there are rows");
    let start = || (largest.scratch(), (0..n_groups).map(|_| Best::new(k)).collect::<Vec<_>>(), vec![]);
    let batches = indices.par_chunks_mut(BATCH * width).zip(distances.par_chunks_mut(BATCH * width));
    batches.enumerate().for_each_init(start, |(scratch, best, all), (batch, (idx, dist))| {
        for (j, (idx, dist)) in idx.chunks_exact_mut(width).zip(dist.chunks_exact_mut(width)).enumerate() {
            let q = batch * BATCH + j;
            best.iter_mut().for_each(Best::clear);
            for p in &parts {
                let own = p.ids.binary_search(&(q as u32)).ok();
                p.shard.nearest(rows, q, own, scratch, &mut best[p.group], |i| p.ids[i]);
            }
            all.clear();
            all.extend(best.iter().flat_map(|b| &b.items));
            all.sort_unstable_by(|a: &(f32, u32), b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (&(d, i), (idx, dist)) in all.iter().zip(idx.iter_mut().zip(dist)) {
                (*idx, *dist) = (i, d);
            }
        }
    });
    (indices, distances)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_of_shards_does_not_matter() {
        // Whole numbers, so that there are ties
        let values: Vec<f32> = (0..200u32).map(|i| (1 + i * i % 7) as f32).collect();
        let indices: Vec<u32> = (0..200).flat_map(|i| [i % 5, 5 + i % 3]).take(200).collect();
        let indptr: Vec<u32> = (0..=100).map(|i| 2 * i).collect();
        let rows = Rows { indptr: &indptr, indices: &indices, values: &values };
        let groups: Vec<u32> = (0..100).map(|i| i % 3).collect();
        let find = |shard| search(rows, 8, 4, Metric::Cosine, &groups, 3, shard);
        assert!(find(SHARD).0.iter().all(|&i| i < 100));
        for shard in [1, 7, 33] {
            assert_eq!(find(shard), find(SHARD));
        }
    }
}
