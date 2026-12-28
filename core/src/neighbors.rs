//! Exact nearest neighbours of all rows of a table, using all processor cores.

use crate::knn::{Best, Metric, Rows, Shard};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Rows in one shard. Small enough for the running scores to stay in the processor cache.
const SHARD: usize = 8192;
/// Queries that are handled together.
const BATCH: usize = 64;

/// A shard with rows of a single group.
struct Part {
    shard: Shard,
    /// The number of each row in the table, ascending.
    ids: Vec<u32>,
    group: usize,
}

/// The nearest neighbours of each row, `width` per row, nearest first. Of equally near ones,
/// those with the lowest number are kept. Missing ones are `u32::MAX`, infinitely far away.
pub struct Neighbors {
    pub width: usize,
    pub indices: Vec<u32>,
    pub distances: Vec<f32>,
}

/// Finds the `k` nearest neighbours of each row, not counting the row itself.
///
/// With `groups`, which gives the group of each row as a number below `n_groups`, finds `k`
/// neighbours in *every* group. Otherwise, neighbours may all come from the same group where
/// groups differ systematically, as connectomes do.
pub fn neighbors(rows: Rows, cols: usize, k: usize, metric: Metric, groups: Option<(&[u32], usize)>) -> Neighbors {
    let n = rows.len();
    let n_groups = groups.map_or(1, |g| g.1);
    let mut members = vec![vec![]; n_groups];
    for i in 0..n {
        members[groups.map_or(0, |g| g.0[i] as usize)].push(i as u32);
    }
    let chunks: Vec<(usize, &[u32])> =
        members.iter().enumerate().flat_map(|(g, ids)| ids.chunks(SHARD).map(move |c| (g, c))).collect();
    let build = |&(group, ids): &(usize, &[u32])| {
        let (indptr, indices, values) = pick(rows, ids);
        let part = Rows { indptr: &indptr, indices: &indices, values: &values };
        Part { shard: Shard::new(part, cols, metric, &[], cols), ids: ids.to_vec(), group }
    };
    #[cfg(feature = "parallel")]
    let parts: Vec<Part> = chunks.par_iter().map(build).collect();
    #[cfg(not(feature = "parallel"))]
    let parts: Vec<Part> = chunks.iter().map(build).collect();

    let width = k * n_groups;
    let mut out = Neighbors { width, indices: vec![u32::MAX; n * width], distances: vec![f32::INFINITY; n * width] };
    if n == 0 || width == 0 {
        return out;
    }
    let start = || {
        let largest = parts.iter().max_by_key(|p| p.ids.len()).expect("there are rows");
        (largest.shard.scratch(), (0..n_groups).map(|_| Best::new(k)).collect::<Vec<_>>(), vec![])
    };
    let search = |(scratch, best, all): &mut (_, Vec<Best>, Vec<(f32, u32)>), (batch, (idx, dist)): (usize, (&mut [u32], &mut [f32]))| {
        for (j, (idx, dist)) in idx.chunks_exact_mut(width).zip(dist.chunks_exact_mut(width)).enumerate() {
            let q = batch * BATCH + j;
            best.iter_mut().for_each(Best::clear);
            for part in &parts {
                part.shard.distances(rows, q, scratch);
                if let Ok(own) = part.ids.binary_search(&(q as u32)) {
                    scratch.distances[own] = f32::INFINITY;
                }
                let best = &mut best[part.group];
                for (&d, &i) in scratch.distances.iter().zip(&part.ids) {
                    if d < best.worst {
                        best.add(d, i);
                    }
                }
            }
            all.clear();
            all.extend(best.iter().flat_map(|b| &b.items));
            all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (&(d, i), (idx, dist)) in all.iter().zip(idx.iter_mut().zip(dist)) {
                (*idx, *dist) = (i, d);
            }
        }
    };
    let size = BATCH * width;
    #[cfg(feature = "parallel")]
    out.indices
        .par_chunks_mut(size)
        .zip(out.distances.par_chunks_mut(size))
        .enumerate()
        .for_each_init(start, search);
    #[cfg(not(feature = "parallel"))]
    {
        let mut state = start();
        let batches = out.indices.chunks_mut(size).zip(out.distances.chunks_mut(size));
        batches.enumerate().for_each(|b| search(&mut state, b));
    }
    out
}

fn pick(rows: Rows, ids: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let (mut indptr, mut indices, mut values) = (vec![0], vec![], vec![]);
    for &i in ids {
        let (a, b) = (rows.indptr[i as usize] as usize, rows.indptr[i as usize + 1] as usize);
        indices.extend_from_slice(&rows.indices[a..b]);
        values.extend_from_slice(&rows.values[a..b]);
        indptr.push(indices.len() as u32);
    }
    (indptr, indices, values)
}
