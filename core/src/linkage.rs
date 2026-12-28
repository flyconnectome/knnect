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
    /// The distance of two clusters, given the summed weights of the links between them and
    /// the sizes of all clusters. It only needs the right order. Fastest for the same `a` as
    /// in the last call.
    fn between(&mut self, a: usize, b: usize, weight: f64, size: &[f64]) -> f64;
    /// Turns a distance into a height.
    fn height(&self, d: f64) -> f64;
    /// Joins two clusters into the next one.
    fn join(&mut self, a: usize, b: usize);
}

/// Average linkage. The weight of a link is how much closer than `far` two rows are, so that
/// pairs without a link add nothing.
struct Average {
    far: f64,
}

impl Distance for Average {
    fn between(&mut self, a: usize, b: usize, weight: f64, size: &[f64]) -> f64 {
        self.far - weight / (size[a] * size[b])
    }
    fn height(&self, d: f64) -> f64 {
        d
    }
    fn join(&mut self, _: usize, _: usize) {}
}

/// The sum of the rows in a cluster.
enum Sum {
    Sparse(Vec<u32>, Vec<f64>),
    Full(Vec<f64>),
}

/// Ward's method: by how much a merge increases the squared distances to the middle.
struct Ward {
    sums: Vec<Sum>,
    /// Squared length of each sum.
    square: Vec<f64>,
    /// How many of the rows are empty, if rows have length 1. Each of them then stands for a
    /// direction of its own, so that it is as far from all others as unrelated rows are.
    empty: Vec<f64>,
    /// One cluster is unpacked: its sum in full, and the columns in which it has values.
    unpacked: usize,
    full: Vec<f64>,
    filled: Vec<u32>,
}

impl Ward {
    fn new(rows: Rows, cols: usize, unit: bool) -> Self {
        let n = rows.len();
        let mut w = Ward {
            sums: Vec::with_capacity(2 * n),
            square: Vec::with_capacity(2 * n),
            empty: Vec::with_capacity(2 * n),
            unpacked: usize::MAX,
            full: vec![0.0; cols],
            filled: vec![],
        };
        for i in 0..n {
            let square: f64 = rows.row(i).map(|(_, v)| (v as f64).powi(2)).sum();
            let scale = if unit && square > 0.0 { 1.0 / square.sqrt() } else { 1.0 };
            let (ix, v) = rows.row(i).map(|(c, v)| (c as u32, v as f64 * scale)).unzip();
            w.sums.push(Sum::Sparse(ix, v));
            let empty = if unit && square == 0.0 { 1.0 } else { 0.0 };
            w.square.push(square * scale * scale + empty);
            w.empty.push(empty);
        }
        w
    }

    fn unpack(&mut self, i: usize) {
        if self.unpacked != i {
            for &c in &self.filled {
                self.full[c as usize] = 0.0;
            }
            self.filled.clear();
            self.add(i);
            self.unpacked = i;
        }
    }

    fn add(&mut self, i: usize) {
        let (full, filled) = (&mut self.full, &mut self.filled);
        let mut put = |c: u32, v: f64| {
            if v != 0.0 {
                if full[c as usize] == 0.0 {
                    filled.push(c);
                }
                full[c as usize] += v;
            }
        };
        match &self.sums[i] {
            Sum::Sparse(ix, v) => ix.iter().zip(v).for_each(|(&c, &v)| put(c, v)),
            Sum::Full(v) => v.iter().enumerate().for_each(|(c, &v)| put(c as u32, v)),
        }
    }
}

impl Distance for Ward {
    fn between(&mut self, a: usize, b: usize, _: f64, size: &[f64]) -> f64 {
        self.unpack(a);
        let dot: f64 = match &self.sums[b] {
            Sum::Sparse(ix, v) => ix.iter().zip(v).map(|(&c, v)| self.full[c as usize] * v).sum(),
            Sum::Full(v) => self.filled.iter().map(|&c| self.full[c as usize] * v[c as usize]).sum(),
        };
        let (n, m) = (size[a], size[b]);
        let apart = self.square[a] / (n * n) + self.square[b] / (m * m) - 2.0 * dot / (n * m);
        (n * m / (n + m) * apart).max(0.0)
    }

    fn height(&self, d: f64) -> f64 {
        (2.0 * d).sqrt()
    }

    fn join(&mut self, a: usize, b: usize) {
        self.unpack(a);
        self.add(b);
        // Values can cancel out and come back, which would list a column twice.
        self.filled.sort_unstable();
        self.filled.dedup();
        self.unpacked = self.sums.len();
        let empty = self.empty[a] + self.empty[b];
        self.square.push(self.filled.iter().map(|&c| self.full[c as usize].powi(2)).sum::<f64>() + empty);
        self.empty.push(empty);
        self.sums.push(if self.filled.len() * 4 > self.full.len() {
            Sum::Full(self.full.clone())
        } else {
            Sum::Sparse(self.filled.clone(), self.filled.iter().map(|&c| self.full[c as usize]).collect())
        });
        for i in [a, b] {
            self.sums[i] = Sum::Sparse(vec![], vec![]);
        }
    }
}

/// Average linkage. `idx` and `dist` hold `k` neighbours for each row, and `u32::MAX` marks a
/// missing one. Pairs that are not neighbours count as `far` apart, and no distance counts as
/// larger than that.
pub fn average(idx: &[u32], dist: &[f32], k: usize, far: f64) -> Vec<Merge> {
    dendrogram(links(idx, k, |e| far - dist[e] as f64), Average { far })
}

/// Ward's method, on the rows as they are or scaled to length 1 (`unit`), which makes it
/// follow the cosine distance. Empty rows then count as unrelated to all others.
pub fn ward(rows: Rows, cols: usize, idx: &[u32], k: usize, unit: bool) -> Vec<Merge> {
    dendrogram(links(idx, k, |_| 1.0), Ward::new(rows, cols, unit))
}

/// The links of each row, in both directions and each once. Where both rows list the other
/// with different weights, the larger one counts. Only weights above zero make a link.
fn links(idx: &[u32], k: usize, weight: impl Fn(usize) -> f64) -> Vec<Vec<(u32, f64)>> {
    let mut links = vec![vec![]; idx.len() / k];
    for (e, &j) in idx.iter().enumerate() {
        let i = e / k;
        if j == u32::MAX || j as usize == i {
            continue;
        }
        let w = weight(e);
        if w > 0.0 {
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

/// The merges so far. Clusters are numbered in the order in which they are made.
struct Tree {
    /// The cluster that each cluster went into, or itself.
    parent: Vec<u32>,
    size: Vec<f64>,
    merges: Vec<Merge>,
}

impl Tree {
    /// Joins two clusters and returns the number of the new one.
    fn join(&mut self, a: u32, b: u32, height: f64) -> u32 {
        let new = self.parent.len() as u32;
        self.parent.push(new);
        (self.parent[a as usize], self.parent[b as usize]) = (new, new);
        self.size.push(self.size[a as usize] + self.size[b as usize]);
        // As not all pairs are considered, a merge can be lower than the one before.
        let height = self.merges.last().map_or(height, |m| m.2.max(height));
        self.merges.push((a.min(b), a.max(b), height, self.size[new as usize] as u32));
        new
    }

    fn is_top(&self, i: u32) -> bool {
        self.parent[i as usize] == i
    }

    /// The cluster that `i` is part of now.
    fn top(&mut self, mut i: u32) -> u32 {
        while !self.is_top(i) {
            let up = self.parent[self.parent[i as usize] as usize];
            self.parent[i as usize] = up;
            i = up;
        }
        i
    }
}

fn dendrogram(mut links: Vec<Vec<(u32, f64)>>, mut d: impl Distance) -> Vec<Merge> {
    let n = links.len();
    let mut tree = Tree {
        parent: (0..n as u32).collect(),
        size: vec![1.0; n],
        merges: Vec::with_capacity(n.saturating_sub(1)),
    };
    let mut queue = vec![];
    for (i, linked) in links.iter().enumerate() {
        for &(j, w) in linked.iter().filter(|l| l.0 as usize > i) {
            queue.push(Reverse(Pair(d.between(i, j as usize, w, &tree.size), i as u32, j)));
        }
    }
    let mut queue = BinaryHeap::from(queue);
    // The summed weights of the links to each cluster, and which clusters have any.
    let (mut total, mut others) = (vec![0f64; 2 * n], vec![]);
    while let Some(Reverse(Pair(x, a, b))) = queue.pop() {
        if !tree.is_top(a) || !tree.is_top(b) {
            continue;
        }
        let new = tree.join(a, b, d.height(x));
        d.join(a as usize, b as usize);
        // Links still name the clusters of when they were made, which may be part of others now.
        let (mut own, more) = (std::mem::take(&mut links[a as usize]), std::mem::take(&mut links[b as usize]));
        own.extend(more);
        for (c, w) in own {
            let c = tree.top(c);
            if c != new {
                if total[c as usize] == 0.0 {
                    others.push(c);
                }
                total[c as usize] += w;
            }
        }
        let mut own = Vec::with_capacity(others.len());
        for c in others.drain(..) {
            let w = std::mem::take(&mut total[c as usize]);
            queue.push(Reverse(Pair(d.between(new as usize, c as usize, w, &tree.size), c, new)));
            own.push((c, w));
        }
        links.push(own);
    }
    // Join what has no links to each other at the top, the largest first.
    let mut left: Vec<u32> = (0..tree.parent.len() as u32).filter(|&i| tree.is_top(i)).collect();
    left.sort_by(|&a, &b| tree.size[b as usize].total_cmp(&tree.size[a as usize]));
    if let Some((&first, rest)) = left.split_first() {
        rest.iter().fold(first, |all, &next| {
            let x = d.between(all as usize, next as usize, 0.0, &tree.size);
            d.join(all as usize, next as usize);
            tree.join(all, next, d.height(x))
        });
    }
    tree.merges
}
