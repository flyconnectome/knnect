//! Exact cosine nearest neighbours for sparse rows.
//!
//! The candidate rows are split into shards, one per worker, and every query goes to
//! every shard. A worker therefore holds only its share of the data, and the array of
//! running scores is small enough to stay in the processor cache.

/// A column with at least one value per this many rows is stored in full, because adding
/// a full column uses SIMD and beats following a list of row numbers.
const DENSE_ONE_IN: usize = 6;

enum Column {
    Empty,
    Sparse(Vec<u32>, Vec<f32>),
    Dense(Vec<f32>),
}

/// A block of candidate rows, indexed by column. Rows must have unit length.
pub struct Shard {
    n: usize,
    columns: Vec<Column>,
}

impl Shard {
    pub fn new(indptr: &[u32], indices: &[u32], values: &[f32], n_cols: usize) -> Self {
        let n = indptr.len() - 1;
        let mut counts = vec![0usize; n_cols];
        for &c in indices {
            counts[c as usize] += 1;
        }
        let mut columns: Vec<Column> = counts
            .iter()
            .map(|&c| match c {
                0 => Column::Empty,
                c if c * DENSE_ONE_IN >= n => Column::Dense(vec![0.0; n]),
                c => Column::Sparse(Vec::with_capacity(c), Vec::with_capacity(c)),
            })
            .collect();
        for row in 0..n {
            for p in indptr[row] as usize..indptr[row + 1] as usize {
                match &mut columns[indices[p] as usize] {
                    Column::Dense(v) => v[row] = values[p],
                    Column::Sparse(ix, v) => {
                        ix.push(row as u32);
                        v.push(values[p]);
                    }
                    Column::Empty => unreachable!(),
                }
            }
        }
        Shard { n, columns }
    }

    /// The `k` nearest candidates of each query, nearest first.
    ///
    /// `offset` is the global number of the shard's first row and `query_offset` that of
    /// the first query; a query never matches itself. Unused places get `u32::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn query(
        &self,
        indptr: &[u32],
        indices: &[u32],
        values: &[f32],
        k: usize,
        offset: usize,
        query_offset: usize,
        out_idx: &mut [u32],
        out_dist: &mut [f32],
    ) {
        let mut scores = vec![0f32; self.n];
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        for q in 0..indptr.len() - 1 {
            scores.fill(0.0);
            for p in indptr[q] as usize..indptr[q + 1] as usize {
                let w = values[p];
                match &self.columns[indices[p] as usize] {
                    Column::Empty => {}
                    Column::Dense(v) => {
                        for (s, x) in scores.iter_mut().zip(v) {
                            *s += w * x;
                        }
                    }
                    Column::Sparse(ix, v) => {
                        for (&i, &x) in ix.iter().zip(v) {
                            // SAFETY: row numbers were created from 0..self.n in `new`.
                            unsafe { *scores.get_unchecked_mut(i as usize) += w * x };
                        }
                    }
                }
            }
            let own = (query_offset + q).wrapping_sub(offset);
            if own < self.n {
                scores[own] = f32::NEG_INFINITY;
            }
            best.clear();
            let mut worst = f32::NEG_INFINITY;
            for (i, &s) in scores.iter().enumerate() {
                if s > worst || (best.len() < k && s > f32::NEG_INFINITY) {
                    let at = best.partition_point(|&(b, _)| b >= s);
                    best.insert(at, (s, i as u32));
                    best.truncate(k);
                    if best.len() == k {
                        worst = best[k - 1].0;
                    }
                }
            }
            for j in 0..k {
                let (d, i) = match best.get(j) {
                    Some(&(s, i)) => ((1.0 - s).max(0.0), i + offset as u32),
                    None => (f32::INFINITY, u32::MAX),
                };
                out_idx[q * k + j] = i;
                out_dist[q * k + j] = d;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares two shards, merged, with a direct calculation.
    #[test]
    fn matches_brute_force() {
        let (n, m, k) = (60usize, 25usize, 5usize);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut rows = vec![vec![0f32; m]; n];
        for r in rows.iter_mut() {
            for (c, x) in r.iter_mut().enumerate() {
                // Uneven columns, so that both storage kinds are used.
                if next() < 0.02 + 0.6 * (c as f32 / m as f32) {
                    *x = next() + 0.1;
                }
            }
            r[m - 1] += 0.1;
            let len = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter_mut().for_each(|x| *x /= len);
        }
        let csr = |part: &[Vec<f32>]| {
            let (mut p, mut ix, mut v) = (vec![0u32], vec![], vec![]);
            for r in part {
                for (c, &x) in r.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    ix.push(c as u32);
                    v.push(x);
                }
                p.push(ix.len() as u32);
            }
            (p, ix, v)
        };
        let (qp, qi, qv) = csr(&rows);
        let mut merged: Vec<Vec<(f32, u32)>> = vec![vec![]; n];
        for (lo, hi) in [(0, 23), (23, n)] {
            let (p, i, v) = csr(&rows[lo..hi]);
            let shard = Shard::new(&p, &i, &v, m);
            let (mut oi, mut od) = (vec![0u32; n * k], vec![0f32; n * k]);
            shard.query(&qp, &qi, &qv, k, lo, 0, &mut oi, &mut od);
            for q in 0..n {
                merged[q].extend((0..k).map(|j| (od[q * k + j], oi[q * k + j])));
            }
        }
        for q in 0..n {
            merged[q].sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut want: Vec<f32> = (0..n)
                .filter(|&o| o != q)
                .map(|o| {
                    1.0 - rows[q]
                        .iter()
                        .zip(&rows[o])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect();
            want.sort_by(f32::total_cmp);
            for j in 0..k {
                assert!((merged[q][j].0 - want[j].max(0.0)).abs() < 1e-5);
                assert_ne!(merged[q][j].1 as usize, q);
            }
        }
    }
}
