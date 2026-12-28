//! Dendrograms from a neighbour graph.
//!
//! Always joins the two linked clusters that are closest, where clusters are linked if any
//! of their members are neighbours. Heights are exact, and no table of all distances is
//! needed. With every pair linked, the results are those of SciPy.

use crate::knn::Rows;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// One merge: the two clusters, their distance and the size of the result. Rows are clusters
/// `0..n`, and merge `i` makes cluster `n + i`, as in SciPy.
pub type Merge = (u32, u32, f64, u32);

/// How far apart clusters are.
trait Distance {
    /// Joins `a` and `b` into the next cluster.
    fn join(&mut self, a: usize, b: usize);
    /// Calls `found` with the distance from the newest cluster to each of `others`, given
    /// with the summed weights of the links in between.
    fn measure(&mut self, others: &[(u32, f64)], found: impl FnMut(u32, f64));
    /// Turns the distances above, which only need the right order, into heights.
    fn height(&self, d: f64) -> f64;
}

/// Average linkage. The weight of a link is how much closer than `far` two rows are, so that
/// pairs without a link add nothing.
struct Average {
    size: Vec<f64>,
    far: f64,
}

impl Distance for Average {
    fn join(&mut self, a: usize, b: usize) {
        self.size.push(self.size[a] + self.size[b]);
    }
    fn measure(&mut self, others: &[(u32, f64)], mut found: impl FnMut(u32, f64)) {
        let own = self.size[self.size.len() - 1];
        for &(c, w) in others {
            found(c, self.far - w / (own * self.size[c as usize]));
        }
    }
    fn height(&self, d: f64) -> f64 {
        d
    }
}

/// The sum of the rows in a cluster.
enum Sum {
    Sparse(Vec<u32>, Vec<f64>),
    Full(Vec<f64>),
}

/// Ward's method: by how much a merge increases the squared distances to the middle.
struct Ward {
    size: Vec<f64>,
    sums: Vec<Sum>,
    /// Squared length of each sum.
    square: Vec<f64>,
    /// The sum of the newest cluster in full, and the columns in which it has values.
    newest: Vec<f64>,
    filled: Vec<u32>,
}

impl Ward {
    fn new(rows: Rows, cols: usize, unit: bool) -> Self {
        let n = rows.len();
        let mut w = Ward {
            size: vec![1.0; n],
            sums: Vec::with_capacity(2 * n),
            square: Vec::with_capacity(2 * n),
            newest: vec![0.0; cols],
            filled: vec![],
        };
        for i in 0..n {
            let square: f64 = rows.row(i).map(|(_, v)| (v as f64).powi(2)).sum();
            let scale = if unit && square > 0.0 { 1.0 / square.sqrt() } else { 1.0 };
            let (ix, v) = rows.row(i).map(|(c, v)| (c as u32, v as f64 * scale)).unzip();
            w.sums.push(Sum::Sparse(ix, v));
            w.square.push(square * scale * scale);
        }
        w
    }

    /// Makes `i` the newest cluster, without changing anything else.
    fn unpack(&mut self, i: usize) {
        for &c in &self.filled {
            self.newest[c as usize] = 0.0;
        }
        self.filled.clear();
        self.add(i);
    }

    fn add(&mut self, i: usize) {
        let (newest, filled) = (&mut self.newest, &mut self.filled);
        let mut put = |c: u32, v: f64| {
            if v != 0.0 {
                if newest[c as usize] == 0.0 {
                    filled.push(c);
                }
                newest[c as usize] += v;
            }
        };
        match &self.sums[i] {
            Sum::Sparse(ix, v) => ix.iter().zip(v).for_each(|(&c, &v)| put(c, v)),
            Sum::Full(v) => v.iter().enumerate().for_each(|(c, &v)| put(c as u32, v)),
        }
    }

    fn distance(&self, own: (f64, f64), c: usize) -> f64 {
        let dot: f64 = match &self.sums[c] {
            Sum::Sparse(ix, v) => ix.iter().zip(v).map(|(&c, v)| self.newest[c as usize] * v).sum(),
            Sum::Full(v) => self.filled.iter().map(|&c| self.newest[c as usize] * v[c as usize]).sum(),
        };
        let ((a, aa), (b, bb)) = (own, (self.size[c], self.square[c]));
        (a * b / (a + b) * (aa / (a * a) + bb / (b * b) - 2.0 * dot / (a * b))).max(0.0)
    }
}

impl Distance for Ward {
    fn join(&mut self, a: usize, b: usize) {
        self.unpack(a);
        self.add(b);
        // Values can cancel out and come back, which would list a column twice.
        self.filled.sort_unstable();
        self.filled.dedup();
        let square = self.filled.iter().map(|&c| self.newest[c as usize].powi(2)).sum();
        let sum = if self.filled.len() * 4 > self.newest.len() {
            Sum::Full(self.newest.clone())
        } else {
            Sum::Sparse(self.filled.clone(), self.filled.iter().map(|&c| self.newest[c as usize]).collect())
        };
        (self.sums[a], self.sums[b]) = (Sum::Sparse(vec![], vec![]), Sum::Sparse(vec![], vec![]));
        self.size.push(self.size[a] + self.size[b]);
        self.square.push(square);
        self.sums.push(sum);
    }
    fn measure(&mut self, others: &[(u32, f64)], mut found: impl FnMut(u32, f64)) {
        let own = (self.size[self.size.len() - 1], self.square[self.square.len() - 1]);
        for &(c, _) in others {
            found(c, self.distance(own, c as usize));
        }
    }
    fn height(&self, d: f64) -> f64 {
        (2.0 * d).sqrt()
    }
}

/// Average linkage. `idx` and `dist` hold `k` neighbours for each of the `n` rows, and
/// `u32::MAX` marks a missing one. Pairs that are not neighbours count as `far` apart, and no
/// distance counts as larger than that.
pub fn average(idx: &[u32], dist: &[f32], k: usize, n: usize, far: f64) -> Vec<Merge> {
    let links = links(idx, k, n, |e| (far - dist[e] as f64).max(0.0));
    let mut d = Average { size: vec![1.0; n], far };
    let first = |i: usize, j: usize, w: f64, _: &mut Average| (i, j, far - w);
    let mut merges = join_linked(links, &mut d, n, first);
    join_rest(&mut merges, n, |_, _| far);
    merges
}

/// Ward's method, on the rows as they are or scaled to length 1 (`unit`), which makes it
/// follow the cosine distance.
pub fn ward(rows: Rows, cols: usize, idx: &[u32], k: usize, unit: bool) -> Vec<Merge> {
    let n = rows.len();
    let links = links(idx, k, n, |_| 1.0);
    let mut d = Ward::new(rows, cols, unit);
    let mut last = usize::MAX;
    let first = |i: usize, j: usize, _: f64, d: &mut Ward| {
        if last != i {
            d.unpack(i);
            last = i;
        }
        (i, j, d.distance((d.size[i], d.square[i]), j))
    };
    let mut merges = join_linked(links, &mut d, n, first);
    join_rest(&mut merges, n, |a, b| {
        d.unpack(a);
        let x = d.distance((d.size[a], d.square[a]), b);
        d.join(a, b);
        d.height(x)
    });
    merges
}

/// The links of each row, in both directions and each once. Where both rows list the other
/// with different weights, the larger one counts.
fn links(idx: &[u32], k: usize, n: usize, weight: impl Fn(usize) -> f64) -> Vec<Vec<(u32, f64)>> {
    let mut links = vec![vec![]; n];
    for (e, &j) in idx.iter().enumerate() {
        let i = e / k;
        if j != u32::MAX && j as usize != i {
            let w = weight(e);
            links[i].push((j, w));
            links[j as usize].push((i as u32, w));
        }
    }
    for l in &mut links {
        l.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        l.dedup_by_key(|x| x.0);
        l.shrink_to_fit();
    }
    links
}

/// A possible merge. Ties go to the clusters with the lowest numbers.
#[derive(PartialEq)]
struct Pair(f64, u32, u32);

impl Eq for Pair {}
impl PartialOrd for Pair {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pair {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1)).then(self.2.cmp(&o.2))
    }
}

/// Joins clusters until no links are left.
fn join_linked<D: Distance>(
    mut links: Vec<Vec<(u32, f64)>>,
    d: &mut D,
    n: usize,
    mut first: impl FnMut(usize, usize, f64, &mut D) -> (usize, usize, f64),
) -> Vec<Merge> {
    let mut start = vec![];
    for (i, linked) in links.iter().enumerate() {
        for &(j, w) in linked {
            if (j as usize) > i {
                let (a, b, x) = first(i, j as usize, w, d);
                start.push(Reverse(Pair(x, a as u32, b as u32)));
            }
        }
    }
    let mut queue = BinaryHeap::from(start);
    // The cluster that each cluster went into, or itself.
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut size = vec![1u32; n];
    let mut merges: Vec<Merge> = Vec::with_capacity(n.saturating_sub(1));
    // Links to clusters that no longer exist are updated only when needed.
    let (mut total, mut others) = (vec![0f64; 2 * n], vec![]);
    let mut height = 0f64;
    while let Some(Reverse(Pair(x, a, b))) = queue.pop() {
        if parent[a as usize] != a || parent[b as usize] != b {
            continue;
        }
        let new = parent.len() as u32;
        parent.push(new);
        (parent[a as usize], parent[b as usize]) = (new, new);
        // As not all pairs are considered, a merge can be lower than the one before.
        height = height.max(d.height(x));
        size.push(size[a as usize] + size[b as usize]);
        merges.push((a, b, height, size[new as usize]));
        d.join(a as usize, b as usize);

        let (mut own, less) = (std::mem::take(&mut links[a as usize]), std::mem::take(&mut links[b as usize]));
        own.extend(less);
        for &(c, w) in &own {
            let c = root(&mut parent, c);
            if c != new {
                if total[c as usize] == 0.0 {
                    others.push((c, 0.0));
                }
                total[c as usize] += w.max(f64::MIN_POSITIVE);
            }
        }
        for o in &mut others {
            o.1 = std::mem::take(&mut total[o.0 as usize]);
        }
        d.measure(&others, |c, x| queue.push(Reverse(Pair(x, c, new))));
        links.push(std::mem::take(&mut others));
    }
    merges
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

/// Joins what has no links to each other at the top, the largest first.
fn join_rest(merges: &mut Vec<Merge>, n: usize, mut height: impl FnMut(usize, usize) -> f64) {
    let mut size = vec![1u32; n];
    let mut top = vec![true; n + merges.len()];
    for &(a, b, _, s) in merges.iter() {
        size.push(s);
        (top[a as usize], top[b as usize]) = (false, false);
    }
    let mut left: Vec<u32> = (0..top.len() as u32).filter(|&i| top[i as usize]).collect();
    left.sort_by_key(|&i| Reverse(size[i as usize]));
    let mut highest = merges.last().map_or(0.0, |m| m.2);
    let mut left = left.into_iter();
    let Some(mut all) = left.next() else { return };
    for next in left {
        highest = height(all as usize, next as usize).max(highest);
        let s = size[all as usize] + size[next as usize];
        merges.push((all.min(next), all.max(next), highest, s));
        size.push(s);
        all = (size.len() - 1) as u32;
    }
}
