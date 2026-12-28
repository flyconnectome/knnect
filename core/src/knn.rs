//! Exact nearest neighbours for sparse rows.
//!
//! The candidate rows are split into shards, one per worker, and every query goes to
//! every shard. A worker therefore holds only its share of the data, and the array of
//! running scores is small enough to stay in the processor cache.
//!
//! Rows may stand for shifted ones: `shift` is subtracted from every row, zeros included.
//! Scaling features to a mean of zero would otherwise turn a sparse table into a full one.

/// A column with at least one value per this many rows is stored in full, because adding
/// a full column uses SIMD and beats following a list of row numbers.
const DENSE_ONE_IN: usize = 6;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Metric {
    Euclidean,
    Cosine,
    Cityblock,
    Correlation,
    Chebyshev,
}

impl Metric {
    /// The order of `METRICS` in the Python interface and in `metrics.ts` of bigclust-web.
    pub fn from_number(n: u32) -> Self {
        [Self::Euclidean, Self::Cosine, Self::Cityblock, Self::Correlation, Self::Chebyshev]
            [n as usize]
    }
}

enum Column {
    Empty,
    Sparse(Vec<u32>, Vec<f32>),
    Dense(Vec<f32>),
}

/// Sparse rows: row `i` is `indptr[i]` to `indptr[i + 1]` of `indices` and `values`.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub indptr: &'a [u32],
    pub indices: &'a [u32],
    pub values: &'a [f32],
}

impl<'a> Rows<'a> {
    pub fn len(&self) -> usize {
        self.indptr.len() - 1
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f32)> + 'a {
        let (a, b) = (self.indptr[i] as usize, self.indptr[i + 1] as usize);
        self.indices[a..b].iter().map(|&c| c as usize).zip(self.values[a..b].iter().copied())
    }
}

/// Sparse rows that own their values.
pub struct Table {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

impl Table {
    /// Copies some rows, in the order given.
    pub fn pick(rows: Rows, ids: &[u32]) -> Self {
        let mut t = Table { indptr: vec![0], indices: vec![], values: vec![] };
        for &i in ids {
            let (a, b) = (rows.indptr[i as usize] as usize, rows.indptr[i as usize + 1] as usize);
            t.indices.extend_from_slice(&rows.indices[a..b]);
            t.values.extend_from_slice(&rows.values[a..b]);
            t.indptr.push(t.indices.len() as u32);
        }
        t
    }

    pub fn rows(&self) -> Rows<'_> {
        Rows { indptr: &self.indptr, indices: &self.indices, values: &self.values }
    }
}

/// What a distance needs to know about each row, besides what it shares with the other.
/// The meaning depends on the metric; see `Shard::totals`.
#[derive(Clone, Copy, Default)]
struct Totals {
    size: f64,
    offset: f64,
    mean: f64,
}

/// A block of candidate rows, indexed by column.
pub struct Shard {
    n: usize,
    metric: Metric,
    columns: Vec<Column>,
    shift: Vec<f32>,
    shift_square: f64,
    shift_sum: f64,
    width: f64,
    totals: Vec<Totals>,
    /// For the Chebyshev distance: the values of each row, largest first.
    ranked: Vec<Vec<(u32, f32)>>,
    /// Group and core distance of each row, for `outside`.
    group: Vec<u32>,
    core: Vec<f32>,
}

/// The nearest candidates so far, nearest first. Of equally near ones, those with the lowest
/// numbers are kept.
pub(crate) struct Best {
    k: usize,
    pub(crate) items: Vec<(f32, u32)>,
    /// Only what comes before this is among the nearest.
    worst: (f32, u32),
}

/// Never kept, as nothing is infinitely near the start.
const NOTHING: (f32, u32) = (f32::INFINITY, 0);

impl Best {
    pub(crate) fn new(k: usize) -> Self {
        Best { k, items: Vec::with_capacity(k + 1), worst: NOTHING }
    }

    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.worst = NOTHING;
    }

    #[inline]
    fn offer(&mut self, d: f32, number: impl FnOnce() -> u32) {
        if d > self.worst.0 {
            return;
        }
        let new = (d, number());
        if new < self.worst {
            let at = self.items.partition_point(|b| *b < new);
            self.items.insert(at, new);
            self.items.truncate(self.k);
            if self.items.len() == self.k {
                self.worst = self.items[self.k - 1];
            }
        }
    }
}

/// Space to calculate in, kept between queries.
pub(crate) struct Scratch {
    single: Vec<f32>,
    double: Vec<f64>,
    seen: Vec<u32>,
    own: Vec<f32>,
    distances: Vec<f32>,
}

impl Shard {
    /// `shift` has one value per column, or is empty. `width` is the number of columns to
    /// count for the correlation.
    pub fn new(rows: Rows, n_cols: usize, metric: Metric, shift: &[f32], width: usize) -> Self {
        let n = rows.len();
        let mut counts = vec![0usize; n_cols];
        for &c in rows.indices {
            counts[c as usize] += 1;
        }
        let columns: Vec<Column> = counts
            .iter()
            .map(|&c| match c {
                0 => Column::Empty,
                c if c * DENSE_ONE_IN >= n && metric != Metric::Chebyshev => Column::Dense(vec![0.0; n]),
                c => Column::Sparse(Vec::with_capacity(c), Vec::with_capacity(c)),
            })
            .collect();
        let mut s = Shard {
            n,
            metric,
            columns,
            shift: shift.to_vec(),
            shift_square: shift.iter().map(|&v| v as f64 * v as f64).sum(),
            shift_sum: shift.iter().map(|&v| v as f64).sum(),
            width: width as f64,
            totals: vec![],
            ranked: vec![],
            group: vec![],
            core: vec![],
        };
        for i in 0..n {
            s.totals.push(s.totals_of(rows, i));
            for (c, v) in rows.row(i) {
                match &mut s.columns[c] {
                    Column::Dense(d) => d[i] = v,
                    Column::Sparse(ix, d) => {
                        ix.push(i as u32);
                        d.push(v);
                    }
                    Column::Empty => unreachable!(),
                }
            }
        }
        if metric == Metric::Chebyshev {
            s.ranked = (0..n).map(|i| ranked(rows, i)).collect();
        }
        s
    }

    fn totals_of(&self, rows: Rows, i: usize) -> Totals {
        let (mut sum, mut square, mut across, mut absolute) = (0f64, 0f64, 0f64, 0f64);
        for (c, v) in rows.row(i) {
            let v = v as f64;
            sum += v;
            square += v * v;
            absolute += v.abs();
            if !self.shift.is_empty() {
                across += v * self.shift[c] as f64;
            }
        }
        // Of the row after the shift. Rows without a direction, or whose values are all the same for
        // the correlation, get 0 and with that the distance 1 from all others.
        let (sum, shifted) = (sum - self.shift_sum, square - 2.0 * across + self.shift_square);
        let inverse = |square: f64| if square > 1e-12 * shifted.max(1e-30) { 1.0 / square.sqrt() } else { 0.0 };
        match self.metric {
            Metric::Euclidean => Totals { size: square, ..Default::default() },
            Metric::Cityblock => Totals { size: absolute, ..Default::default() },
            Metric::Chebyshev => Totals::default(),
            Metric::Cosine => Totals { size: inverse(shifted), offset: across, mean: 0.0 },
            Metric::Correlation => Totals {
                size: inverse(shifted - sum * sum / self.width),
                offset: across,
                mean: sum,
            },
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub(crate) fn scratch(&self) -> Scratch {
        let double = matches!(self.metric, Metric::Euclidean | Metric::Cityblock);
        let chebyshev = self.metric == Metric::Chebyshev;
        Scratch {
            single: vec![0.0; if double { 0 } else { self.n }],
            double: vec![0.0; if double { self.n } else { 0 }],
            seen: vec![0; if chebyshev { self.n } else { 0 }],
            own: vec![0.0; if chebyshev { self.columns.len() } else { 0 }],
            distances: vec![0.0; self.n],
        }
    }

    /// Fills `s.distances` with the distances of a query to all candidates.
    fn distances(&self, queries: Rows, q: usize, s: &mut Scratch) {
        let own = self.totals_of(queries, q);
        match self.metric {
            Metric::Cosine | Metric::Correlation => {
                let scores = &mut s.single;
                // Scaled first, so that single precision is enough.
                let scale = own.size as f32;
                self.add_shared(queries, q, scores, |v| v * scale, |w, x| w * x);
                if self.shift.is_empty() && self.metric == Metric::Cosine {
                    for ((d, &x), t) in s.distances.iter_mut().zip(scores.iter()).zip(&self.totals) {
                        *d = (1.0 - x * t.size as f32).max(0.0);
                    }
                    return;
                }
                for ((d, &x), t) in s.distances.iter_mut().zip(scores.iter()).zip(&self.totals) {
                    let rest = self.shift_square - own.offset - t.offset - own.mean * t.mean / self.width;
                    *d = (1.0 - (x as f64 + rest * own.size) * t.size).max(0.0) as f32;
                }
            }
            Metric::Euclidean => {
                let scores = &mut s.double;
                self.add_shared(queries, q, scores, |v| v as f64, |v, x| v * x as f64);
                for ((d, &x), t) in s.distances.iter_mut().zip(scores.iter()).zip(&self.totals) {
                    *d = (own.size + t.size - 2.0 * x).max(0.0).sqrt() as f32;
                }
            }
            Metric::Cityblock => {
                let scores = &mut s.double;
                // How much less two shared values add than they would on their own.
                let less = |v: f64, x: f32| (v - x as f64).abs() - v.abs() - (x as f64).abs();
                self.add_shared(queries, q, scores, |v| v as f64, less);
                for ((d, &x), t) in s.distances.iter_mut().zip(scores.iter()).zip(&self.totals) {
                    *d = (own.size + t.size + x).max(0.0) as f32;
                }
            }
            Metric::Chebyshev => self.chebyshev(queries, q, s),
        }
    }

    /// For each candidate, adds up `term` over the columns in which it and the query have values.
    #[inline]
    fn add_shared<T: Copy + Default + std::ops::AddAssign>(
        &self, queries: Rows, q: usize, scores: &mut [T], prepare: impl Fn(f32) -> T, term: impl Fn(T, f32) -> T,
    ) {
        scores.fill(T::default());
        for (c, v) in queries.row(q) {
            let v = prepare(v);
            match &self.columns[c] {
                Column::Empty => {}
                Column::Dense(d) => {
                    for (s, &x) in scores.iter_mut().zip(d) {
                        *s += term(v, x);
                    }
                }
                Column::Sparse(ix, d) => {
                    for (&i, &x) in ix.iter().zip(d) {
                        // SAFETY: row numbers were created from 0..self.n in `new`.
                        unsafe { *scores.get_unchecked_mut(i as usize) += term(v, x) };
                    }
                }
            }
        }
    }

    fn chebyshev(&self, queries: Rows, q: usize, s: &mut Scratch) {
        let mine = ranked(queries, q);
        s.distances.fill(0.0);
        s.seen.fill(0);
        for (rank, &(c, v)) in mine.iter().enumerate() {
            s.own[c as usize] = v;
            if let Column::Sparse(ix, d) = &self.columns[c as usize] {
                for (&i, &x) in ix.iter().zip(d) {
                    let i = i as usize;
                    s.distances[i] = s.distances[i].max((v - x).abs());
                    if rank < 32 {
                        s.seen[i] |= 1 << rank;
                    }
                }
            }
        }
        for i in 0..self.n {
            // The largest value of each side that the other does not have.
            let first = (!s.seen[i]).trailing_zeros() as usize;
            if first < 32 {
                if let Some(&(_, v)) = mine.get(first) {
                    s.distances[i] = s.distances[i].max(v.abs());
                }
            } else {
                let has = |c: u32| self.ranked[i].iter().any(|r| r.0 == c);
                if let Some(&(_, v)) = mine[32..].iter().find(|r| !has(r.0)) {
                    s.distances[i] = s.distances[i].max(v.abs());
                }
            }
            for &(c, v) in &self.ranked[i] {
                if v.abs() <= s.distances[i] {
                    break;
                }
                if s.own[c as usize] == 0.0 {
                    s.distances[i] = v.abs();
                }
            }
        }
        for &(c, _) in &mine {
            s.own[c as usize] = 0.0;
        }
    }

    /// Offers all candidates to `best`, except `own`, which is the query itself. `number` turns
    /// the position of a candidate into its number. The scratch space may be that of a larger
    /// shard.
    #[inline]
    pub(crate) fn nearest(
        &self, queries: Rows, q: usize, own: Option<usize>, s: &mut Scratch, best: &mut Best, number: impl Fn(usize) -> u32,
    ) {
        self.distances(queries, q, s);
        let distances = &mut s.distances[..self.n];
        if let Some(own) = own {
            distances[own] = f32::INFINITY;
        }
        for (i, &d) in distances.iter().enumerate() {
            best.offer(d, || number(i));
        }
    }

    /// The `k` nearest candidates of each query, nearest first.
    ///
    /// `offset` is the global number of the shard's first row and `query_offset` that of
    /// the first query; a query never matches itself. Unused places get `u32::MAX`.
    pub fn query(
        &self,
        queries: Rows,
        k: usize,
        offset: usize,
        query_offset: usize,
        out_idx: &mut [u32],
        out_dist: &mut [f32],
    ) {
        let mut s = self.scratch();
        let mut best = Best::new(k);
        for q in 0..queries.len() {
            let own = Some((query_offset + q).wrapping_sub(offset)).filter(|&own| own < self.n);
            best.clear();
            self.nearest(queries, q, own, &mut s, &mut best, |i| (i + offset) as u32);
            for j in 0..k {
                let (d, i) = best.items.get(j).copied().unwrap_or((f32::INFINITY, u32::MAX));
                out_idx[q * k + j] = i;
                out_dist[q * k + j] = d;
            }
        }
    }

    /// Prepares `outside`: which group each candidate is in, and its core distance.
    pub fn set_groups(&mut self, group: &[u32], core: &[f32]) {
        self.group = group.to_vec();
        self.core = core.to_vec();
    }

    /// For each query, the nearest candidate in another group. Two points are at least as
    /// far apart as the core distance of either.
    pub fn outside(
        &self,
        queries: Rows,
        offset: usize,
        group: &[u32],
        core: &[f32],
        out_idx: &mut [u32],
        out_dist: &mut [f32],
    ) {
        let mut s = self.scratch();
        for q in 0..queries.len() {
            self.distances(queries, q, &mut s);
            let (mut best, mut at) = (f32::INFINITY, u32::MAX);
            for i in 0..self.n {
                let d = s.distances[i].max(self.core[i]);
                if d < best && self.group[i] != group[q] {
                    (best, at) = (d, i as u32 + offset as u32);
                }
            }
            out_idx[q] = at;
            out_dist[q] = best.max(core[q]);
        }
    }

    /// The distances from each query to all candidates.
    pub fn all(&self, queries: Rows, out: &mut [f32]) {
        let mut s = self.scratch();
        for (q, out) in out.chunks_exact_mut(self.n).enumerate() {
            self.distances(queries, q, &mut s);
            out.copy_from_slice(&s.distances);
        }
    }

    /// For each query, the sum of its distances to the candidates of each group.
    pub fn sums(&self, queries: Rows, groups: usize, out: &mut [f64]) {
        let mut s = self.scratch();
        for q in 0..queries.len() {
            self.distances(queries, q, &mut s);
            let out = &mut out[q * groups..(q + 1) * groups];
            for (&d, &g) in s.distances.iter().zip(&self.group) {
                out[g as usize] += d as f64;
            }
        }
    }
}

fn ranked(rows: Rows, i: usize) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = rows.row(i).filter(|r| r.1 != 0.0).map(|(c, v)| (c as u32, v)).collect();
    out.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares two shards, merged, with a direct calculation.
    #[test]
    fn matches_brute_force() {
        let (n, m, k) = (60usize, 45usize, 5usize);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut full = vec![vec![0f32; m]; n];
        for r in full.iter_mut() {
            for (c, x) in r.iter_mut().enumerate() {
                // Uneven columns, so that both storage kinds are used.
                if next() < 0.02 + 1.2 * (c as f32 / m as f32) {
                    *x = next() * 2.0 - 0.7;
                }
            }
            r[m - 1] += 1.1;
        }
        let shift: Vec<f32> = (0..m).map(|_| next() - 0.4).collect();
        let pack = |rows: &[Vec<f32>]| {
            let (mut ptr, mut ix, mut v) = (vec![0u32], vec![], vec![]);
            for r in rows {
                for (c, &x) in r.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    ix.push(c as u32);
                    v.push(x);
                }
                ptr.push(ix.len() as u32);
            }
            (ptr, ix, v)
        };
        use Metric::*;
        for metric in [Euclidean, Cosine, Cityblock, Correlation, Chebyshev] {
            for moved in [false, true] {
                let own: Vec<Vec<f64>> = full
                    .iter()
                    .map(|r| r.iter().zip(&shift).map(|(x, s)| (x - if moved { *s } else { 0.0 }) as f64).collect())
                    .collect();
                let distance = |a: &[f64], b: &[f64]| -> f64 {
                    let pairs = || a.iter().zip(b);
                    let cosine = |a: &[f64], b: &[f64]| {
                        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                        1.0 - dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
                    };
                    let centred = |a: &[f64]| {
                        let mean = a.iter().sum::<f64>() / a.len() as f64;
                        a.iter().map(|x| x - mean).collect::<Vec<_>>()
                    };
                    match metric {
                        Euclidean => pairs().map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt(),
                        Cityblock => pairs().map(|(x, y)| (x - y).abs()).sum(),
                        Chebyshev => pairs().map(|(x, y)| (x - y).abs()).fold(0.0, f64::max),
                        Cosine => cosine(a, b),
                        Correlation => cosine(&centred(a), &centred(b)),
                    }
                };
                let (ptr, ix, v) = pack(&full);
                let queries = Rows { indptr: &ptr, indices: &ix, values: &v };
                let mut found: Vec<Vec<(f32, u32)>> = vec![vec![]; n];
                for (from, to) in [(0, 25), (25, n)] {
                    let (p, i, w) = pack(&full[from..to]);
                    let part = Rows { indptr: &p, indices: &i, values: &w };
                    let shard = Shard::new(part, m, metric, if moved { &shift } else { &[] }, m);
                    let (mut idx, mut dist) = (vec![0; n * k], vec![0.0; n * k]);
                    shard.query(queries, k, from, 0, &mut idx, &mut dist);
                    for q in 0..n {
                        found[q].extend((0..k).map(|j| (dist[q * k + j], idx[q * k + j])));
                    }
                }
                for q in 0..n {
                    found[q].sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut want: Vec<(f64, u32)> =
                        (0..n).filter(|&i| i != q).map(|i| (distance(&own[q], &own[i]), i as u32)).collect();
                    want.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for j in 0..k {
                        assert!(
                            (found[q][j].0 as f64 - want[j].0).abs() < 2e-5,
                            "{metric:?} moved {moved}, row {q}: {:?} instead of {:?}", found[q][j], want[j]
                        );
                    }
                }
            }
        }
    }
}
