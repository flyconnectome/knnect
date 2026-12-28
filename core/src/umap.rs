//! UMAP from a nearest-neighbour graph, following umap-learn's algorithm.
//!
//! Differences from umap-learn: small disconnected groups start at random places rather
//! than being laid out separately, and powers are approximated. Layouts are therefore
//! equivalent in quality but not identical.

const NEGATIVE_SAMPLES: f32 = 5.0;

pub struct Params {
    pub mix: f32,
    pub min_dist: f32,
    pub spread: f32,
    pub epochs: u32,
    pub seed: u32,
    /// How strongly to keep differences in density (densMAP). 0 for plain UMAP.
    pub density: f32,
}

pub struct Umap {
    n: usize,
    heads: Vec<u32>,
    tails: Vec<u32>,
    every: Vec<f32>,
    next: Vec<f32>,
    next_negative: Vec<f32>,
    pub xy: Vec<f32>,
    a: f32,
    b: f32,
    epoch: u32,
    epochs: u32,
    rng: Rng,
    density: Option<Density>,
}

/// densMAP: also makes groups that are tight in the data tight in the layout. Applies to
/// the last part of the epochs, as in umap-learn.
struct Density {
    weight: f32,
    /// Strength of each connection, in the order of `Umap::heads`.
    mu: Vec<f32>,
    mu_total: f32,
    /// How spread out each point's neighbours are in the data, standardised.
    target: Vec<f32>,
    /// The same in the layout, as of this epoch.
    now: Vec<f32>,
    phi: Vec<f32>,
    mean: f32,
    deviation: f32,
    covariance: f32,
}

const DENSITY_FROM: f32 = 0.7;
const DENSITY_SHIFT: f32 = 0.1;

impl Density {
    fn new(weight: f32, g: &Graph, mu: Vec<f32>) -> Self {
        let n = g.ptr.len() - 1;
        let (mut spread, mut sum) = (vec![0f64; n], vec![0f64; n]);
        for i in 0..n {
            for e in g.ptr[i]..g.ptr[i + 1] {
                let (w, d) = (g.weight[e] as f64, g.distance[e] as f64);
                spread[i] += w * d * d;
                sum[i] += w;
            }
        }
        // The graph lists connections in both directions, so one side has them all.
        let log: Vec<f64> = spread.iter().zip(&sum).map(|(s, m)| (1e-8 + s / m.max(1e-30)).ln()).collect();
        let mean = log.iter().sum::<f64>() / n as f64;
        let deviation = (log.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-12);
        Density {
            weight,
            mu,
            mu_total: sum.iter().sum::<f64>() as f32,
            target: log.iter().map(|x| ((x - mean) / deviation) as f32).collect(),
            now: vec![0.0; n],
            phi: vec![0.0; n],
            mean: 0.0,
            deviation: 1.0,
            covariance: 0.0,
        }
    }

    fn measure(&mut self, heads: &[u32], tails: &[u32], xy: &[f32], a: f32, b: f32) {
        self.now.fill(1e-8);
        self.phi.fill(1e-8);
        for (&i, &j) in heads.iter().zip(tails) {
            let (i, j) = (i as usize, j as usize);
            let (dx, dy) = (xy[2 * i] - xy[2 * j], xy[2 * i + 1] - xy[2 * j + 1]);
            let d2 = dx * dx + dy * dy;
            let phi = if d2 > 0.0 { 1.0 / (1.0 + a * fast_pow(d2, b)) } else { 1.0 };
            for k in [i, j] {
                self.now[k] += phi * d2;
                self.phi[k] += phi;
            }
        }
        let n = self.now.len() as f32;
        for (r, p) in self.now.iter_mut().zip(&self.phi) {
            *r = (1e-8 + *r / p).ln();
        }
        self.mean = self.now.iter().sum::<f32>() / n;
        let variance = self.now.iter().map(|r| (r - self.mean).powi(2)).sum::<f32>() / n;
        self.deviation = (variance + DENSITY_SHIFT).sqrt();
        self.covariance = self.now.iter().zip(&self.target).map(|(r, t)| r * t).sum::<f32>() / (n - 1.0).max(1.0);
    }

    /// How much to add to the move along connection `e`, per unit of distance.
    #[inline]
    fn pull(&self, e: usize, i: usize, j: usize, d2: f32, a: f32, b: f32) -> f32 {
        let power = fast_pow(d2, b);
        let phi = 1.0 / (1.0 + a * power);
        let slope = a * b * power / d2 * phi;
        let side = |k: usize| {
            let change = phi / self.phi[k] * ((1.0 - b * (1.0 - phi)) / self.now[k].exp() + slope);
            let wish = self.target[k]
                - self.covariance * (self.now[k] - self.mean) / (self.deviation * self.deviation);
            wish * change
        };
        2.0 * self.weight * self.mu_total * (side(i) + side(j))
            / (self.mu[e] * self.deviation * self.now.len() as f32)
    }
}

/// Random numbers that are the same every time (Xorshift).
pub(crate) struct Rng(u32);

impl Rng {
    pub(crate) fn new(seed: u32) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9) | 1)
    }
    #[inline]
    pub(crate) fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// `x^p` for positive `x`, to better than 1 part in 1,000. The layout needs no more, and
/// this is the innermost operation. Coefficients are least-squares fits to log2 and exp2.
#[inline]
fn fast_pow(x: f32, p: f32) -> f32 {
    let bits = x.to_bits();
    let e = (bits >> 23) as f32 - 127.0;
    let t = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000) - 1.0;
    let log = e + t
        * (1.442683
            + t * (-0.7204424
                + t * (0.4693017 + t * (-0.3033897 + t * (0.1464336 + t * (-0.03459521))))));
    let y = (p * log).clamp(-126.0, 126.0);
    let whole = y.floor();
    let f = y - whole;
    let frac = 1.0 + f * (0.6931336 + f * (0.2406543 + f * (0.05342158 + f * (0.01277613))));
    f32::from_bits(((whole as i32 + 127) << 23) as u32) * frac
}

/// The number of epochs that umap-learn uses for `n` points.
pub fn default_epochs(n: usize, density: f32) -> u32 {
    (if n <= 10_000 { 500 } else { 200 }) + if density > 0.0 { 200 } else { 0 }
}

/// Fits `1 / (1 + a x^(2b))` to the target curve, as umap-learn does.
pub fn fit_curve(min_dist: f32, spread: f32) -> (f32, f32) {
    let (min_dist, spread) = (min_dist as f64, spread as f64);
    let points: Vec<(f64, f64)> = (1..300)
        .map(|i| {
            let x = i as f64 * spread * 3.0 / 299.0;
            let y = if x < min_dist {
                1.0
            } else {
                (-(x - min_dist) / spread).exp()
            };
            (x, y)
        })
        .collect();
    let error = |a: f64, b: f64| -> f64 {
        points
            .iter()
            .map(|&(x, y)| (1.0 / (1.0 + a * x.powf(2.0 * b)) - y).powi(2))
            .sum()
    };
    let (mut a, mut b, mut damp) = (1.0f64, 1.0f64, 1e-3f64);
    let mut current = error(a, b);
    for _ in 0..200 {
        let (mut aa, mut ab, mut bb, mut ga, mut gb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(x, y) in &points {
            let p = x.powf(2.0 * b);
            let f = 1.0 / (1.0 + a * p);
            let da = -p * f * f;
            let db = -a * p * 2.0 * x.ln() * f * f;
            let r = f - y;
            aa += da * da;
            ab += da * db;
            bb += db * db;
            ga += da * r;
            gb += db * r;
        }
        let (m1, m2) = (aa * (1.0 + damp), bb * (1.0 + damp));
        let det = m1 * m2 - ab * ab;
        let (na, nb) = (a - (m2 * ga - ab * gb) / det, b - (m1 * gb - ab * ga) / det);
        let e = if na > 0.0 && nb > 0.0 {
            error(na, nb)
        } else {
            f64::INFINITY
        };
        if e < current {
            (a, b, current) = (na, nb, e);
            damp *= 0.3;
        } else {
            damp *= 5.0;
        }
    }
    (a as f32, b as f32)
}

/// Turns distances into connection strengths, one row at a time.
///
/// `k` does not count the point itself; umap-learn's `n_neighbors` does.
fn memberships(idx: &[u32], dist: &[f32], k: usize) -> Vec<f32> {
    let target = ((k + 1) as f32).log2();
    let valid = |j: usize| idx[j] != u32::MAX;
    let (sum, count) = (0..idx.len())
        .filter(|&j| valid(j))
        .fold((0f64, 0usize), |(s, c), j| (s + dist[j] as f64, c + 1));
    let overall = (sum / count.max(1) as f64) as f32;
    let mut out = vec![0f32; idx.len()];
    for start in (0..idx.len()).step_by(k) {
        let mut row: Vec<usize> = (start..start + k).filter(|&j| valid(j)).collect();
        row.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]));
        if row.is_empty() {
            continue;
        }
        let rho = row
            .iter()
            .map(|&j| dist[j])
            .find(|&d| d > 0.0)
            .unwrap_or(0.0);
        let (mut lo, mut hi, mut mid) = (0f32, f32::INFINITY, 1f32);
        for _ in 0..64 {
            let s: f32 = row
                .iter()
                .map(|&j| dist[j] - rho)
                .map(|d| if d > 0.0 { (-d / mid).exp() } else { 1.0 })
                .sum();
            if (s - target).abs() < 1e-5 {
                break;
            }
            if s > target {
                hi = mid;
                mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                mid = if hi.is_infinite() {
                    mid * 2.0
                } else {
                    (lo + hi) / 2.0
                };
            }
        }
        let mean = row.iter().map(|&j| dist[j]).sum::<f32>() / row.len() as f32;
        let sigma = mid.max(1e-3 * if rho > 0.0 { mean } else { overall });
        for &j in &row {
            let d = dist[j] - rho;
            out[j] = if d <= 0.0 || sigma == 0.0 {
                1.0
            } else {
                (-d / sigma).exp()
            };
        }
    }
    out
}

struct Graph {
    ptr: Vec<usize>,
    to: Vec<u32>,
    weight: Vec<f32>,
    distance: Vec<f32>,
}

/// Combines "i considers j a neighbour" with the reverse.
fn symmetric_graph(idx: &[u32], dist: &[f32], strength: &[f32], n: usize, k: usize, mix: f32) -> Graph {
    let mut incoming: Vec<Vec<(u32, f32, f32)>> = vec![vec![]; n];
    for i in 0..n {
        for j in i * k..(i + 1) * k {
            if idx[j] != u32::MAX && strength[j] > 0.0 {
                incoming[idx[j] as usize].push((i as u32, strength[j], dist[j]));
            }
        }
    }
    let mut g = Graph {
        ptr: vec![0],
        to: vec![],
        weight: vec![],
        distance: vec![],
    };
    let mut own: Vec<(u32, f32, f32)> = vec![];
    // `other` is already ordered, as `i` increased while filling.
    for (i, other) in incoming.iter().enumerate() {
        own.clear();
        own.extend(
            (i * k..(i + 1) * k)
                .filter(|&j| idx[j] != u32::MAX && strength[j] > 0.0)
                .map(|j| (idx[j], strength[j], dist[j])),
        );
        own.sort_unstable_by_key(|e| e.0);
        let (mut p, mut q) = (0, 0);
        while p < own.len() || q < other.len() {
            let a = own.get(p).map_or(u32::MAX, |e| e.0);
            let b = other.get(q).map_or(u32::MAX, |e| e.0);
            let j = a.min(b);
            let (mut x, mut y, mut d) = (0.0, 0.0, 0f32);
            if a == j {
                x = own[p].1;
                d = own[p].2;
                p += 1;
            }
            if b == j {
                y = other[q].1;
                d = d.max(other[q].2);
                q += 1;
            }
            let w = mix * (x + y - x * y) + (1.0 - mix) * x * y;
            if w > 0.0 {
                g.to.push(j);
                g.weight.push(w);
                g.distance.push(d);
            }
        }
        g.ptr.push(g.to.len());
    }
    g
}

/// Marks the members of the largest connected group.
fn largest_component(g: &Graph) -> Vec<bool> {
    let n = g.ptr.len() - 1;
    let mut label = vec![u32::MAX; n];
    let (mut best, mut best_size, mut current) = (0, 0, 0);
    let mut stack = vec![];
    for s in 0..n {
        if label[s] != u32::MAX {
            continue;
        }
        label[s] = current;
        stack.push(s);
        let mut size = 0;
        while let Some(i) = stack.pop() {
            size += 1;
            for &j in &g.to[g.ptr[i]..g.ptr[i + 1]] {
                if label[j as usize] == u32::MAX {
                    label[j as usize] = current;
                    stack.push(j as usize);
                }
            }
        }
        if size > best_size {
            (best, best_size) = (current, size);
        }
        current += 1;
    }
    label.iter().map(|&l| l == best).collect()
}

/// Starting positions: the two slowest-varying directions over the graph, found by
/// repeated averaging. It need not converge; it only has to get large-scale order right.
fn spectral_start(g: &Graph, rng: &mut Rng, iterations: usize) -> Vec<f32> {
    let n = g.ptr.len() - 1;
    let mut main = largest_component(g);
    // Without any links, the largest is a single point, which has no direction.
    main.iter_mut().zip(g.ptr.windows(2)).for_each(|(m, p)| *m &= p[0] < p[1]);
    let root: Vec<f32> = (0..n)
        .map(|i| g.weight[g.ptr[i]..g.ptr[i + 1]].iter().sum::<f32>().sqrt())
        .collect();
    let total = (0..n)
        .filter(|&i| main[i])
        .map(|i| (root[i] as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let trivial: Vec<f32> = (0..n)
        .map(|i| {
            if main[i] {
                (root[i] as f64 / total) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mut v = vec![0f32; 2 * n];
    for i in (0..n).filter(|&i| main[i]) {
        v[2 * i] = rng.unit() - 0.5;
        v[2 * i + 1] = rng.unit() - 0.5;
    }
    let mut w = v.clone();
    for step in 0..iterations {
        for i in (0..n).filter(|&i| main[i]) {
            let (mut x, mut y) = (0f32, 0f32);
            for p in g.ptr[i]..g.ptr[i + 1] {
                let j = g.to[p] as usize;
                let c = g.weight[p] / root[j];
                x += c * v[2 * j];
                y += c * v[2 * j + 1];
            }
            // Halfway between staying put and averaging, which avoids oscillation.
            w[2 * i] = 0.5 * (v[2 * i] + x / root[i]);
            w[2 * i + 1] = 0.5 * (v[2 * i + 1] + y / root[i]);
        }
        std::mem::swap(&mut v, &mut w);
        if step % 5 == 4 || step + 1 == iterations {
            orthonormalise(&mut v, &trivial);
        }
    }
    let mut largest = 1e-12f32;
    for i in (0..n).filter(|&i| main[i]) {
        for c in 0..2 {
            v[2 * i + c] /= root[i].max(1e-6);
            largest = largest.max(v[2 * i + c].abs());
        }
    }
    for i in 0..n {
        for c in 0..2 {
            let x = if main[i] {
                v[2 * i + c] / largest
            } else {
                2.0 * rng.unit() - 1.0
            };
            v[2 * i + c] = 5.0 + 5.0 * x + 1e-3 * (rng.unit() - 0.5);
        }
    }
    v
}

/// Moves and scales positions so that the longer side goes from 0 to 10.
fn scaled(xy: &[f32], rng: &mut Rng) -> Vec<f32> {
    let range = |c: usize| {
        xy.iter().skip(c).step_by(2).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
    };
    let (x, y) = (range(0), range(1));
    let low = [x.0, y.0];
    let size = (x.1 - x.0).max(y.1 - y.0).max(1e-30);
    xy.iter().enumerate().map(|(i, v)| 10.0 * (v - low[i % 2]) / size + 1e-3 * (rng.unit() - 0.5)).collect()
}

fn orthonormalise(v: &mut [f32], trivial: &[f32]) {
    for c in 0..2 {
        let dot = |v: &[f32], f: &dyn Fn(usize, &[f32]) -> f32| -> f64 {
            (0..trivial.len())
                .map(|i| v[2 * i + c] as f64 * f(i, v) as f64)
                .sum()
        };
        let d = dot(v, &|i, _| trivial[i]);
        for (i, t) in trivial.iter().enumerate() {
            v[2 * i + c] -= (d * *t as f64) as f32;
        }
        if c == 1 {
            let d = dot(v, &|i, v| v[2 * i]);
            for i in 0..trivial.len() {
                v[2 * i + 1] -= (d * v[2 * i] as f64) as f32;
            }
        }
        let len = dot(v, &|i, v| v[2 * i + c]).sqrt().max(1e-30);
        for i in 0..trivial.len() {
            v[2 * i + c] = (v[2 * i + c] as f64 / len) as f32;
        }
    }
}

impl Umap {
    /// `idx` and `dist` hold `k` neighbours per point, in any order, without the point
    /// itself. `u32::MAX` marks a missing neighbour.
    pub fn new(idx: &[u32], dist: &[f32], k: usize, p: &Params) -> Self {
        Self::start_at(idx, dist, k, p, None)
    }

    /// Like `new`, but starts from given positions (x and y in turn), so that the layout
    /// can be compared with the one they come from. They are scaled to a size that suits
    /// the algorithm, and moved a little, as points in the same place cannot separate.
    pub fn start_at(idx: &[u32], dist: &[f32], k: usize, p: &Params, start: Option<&[f32]>) -> Self {
        let n = idx.len() / k;
        let mut rng = Rng::new(p.seed);
        let strength = memberships(idx, dist, k);
        let g = symmetric_graph(idx, dist, &strength, n, k, p.mix);
        let xy = match start {
            Some(xy) => scaled(xy, &mut rng),
            None => spectral_start(&g, &mut rng, 200),
        };
        let top = g.weight.iter().fold(0f32, |a, &b| a.max(b));
        let (mut heads, mut tails, mut every, mut mu) = (vec![], vec![], vec![], vec![]);
        for i in 0..n {
            for e in g.ptr[i]..g.ptr[i + 1] {
                if g.weight[e] * p.epochs as f32 >= top {
                    heads.push(i as u32);
                    tails.push(g.to[e]);
                    every.push(top / g.weight[e]);
                    mu.push(g.weight[e]);
                }
            }
        }
        let (a, b) = fit_curve(p.min_dist, p.spread);
        let density = (p.density > 0.0 && n > 1).then(|| Density::new(p.density, &g, mu));
        Umap {
            density,
            n,
            heads,
            tails,
            next: every.clone(),
            next_negative: every.iter().map(|e| e / NEGATIVE_SAMPLES).collect(),
            every,
            xy,
            a,
            b,
            epoch: 0,
            epochs: p.epochs,
            rng,
        }
    }

    /// Runs up to `count` more epochs and returns how many are done in total.
    pub fn step(&mut self, count: u32) -> u32 {
        for _ in 0..count.min(self.epochs - self.epoch) {
            self.one_epoch();
            self.epoch += 1;
        }
        self.epoch
    }

    fn one_epoch(&mut self) {
        let now = self.epoch as f32;
        let alpha = 1.0 - now / self.epochs as f32;
        let (a, b) = (self.a, self.b);
        let late = (now + 1.0) / self.epochs as f32 > DENSITY_FROM;
        let mut density = self.density.as_mut().filter(|_| late);
        if let Some(d) = density.as_mut() {
            d.measure(&self.heads, &self.tails, &self.xy, a, b);
        }
        let xy = &mut self.xy[..];
        for e in 0..self.heads.len() {
            if self.next[e] > now {
                continue;
            }
            let i = 2 * self.heads[e] as usize;
            let j = 2 * self.tails[e] as usize;
            let (mut x, mut y) = (xy[i], xy[i + 1]);
            let (dx, dy) = (x - xy[j], y - xy[j + 1]);
            let d2 = dx * dx + dy * dy;
            if d2 > 0.0 {
                let p = fast_pow(d2, b);
                let g = -2.0 * a * b * p / (d2 * (1.0 + a * p));
                let (mut mx, mut my) = ((g * dx).clamp(-4.0, 4.0), (g * dy).clamp(-4.0, 4.0));
                if let Some(d) = &density {
                    let g = d.pull(e, i / 2, j / 2, d2, a, b);
                    mx += (g * dx).clamp(-4.0, 4.0);
                    my += (g * dy).clamp(-4.0, 4.0);
                }
                (mx, my) = (alpha * mx, alpha * my);
                x += mx;
                y += my;
                xy[j] -= mx;
                xy[j + 1] -= my;
            }
            self.next[e] += self.every[e];

            let gap = self.every[e] / NEGATIVE_SAMPLES;
            let negatives = ((now - self.next_negative[e]) / gap) as i32;
            for _ in 0..negatives {
                let o = ((self.rng.next() as u64 * self.n as u64) >> 32) as usize * 2;
                if o == i {
                    continue;
                }
                let (dx, dy) = (x - xy[o], y - xy[o + 1]);
                let d2 = dx * dx + dy * dy;
                if d2 > 0.0 {
                    let g = 2.0 * b / ((0.001 + d2) * (1.0 + a * fast_pow(d2, b)));
                    x += alpha * (g * dx).clamp(-4.0, 4.0);
                    y += alpha * (g * dy).clamp(-4.0, 4.0);
                }
            }
            self.next_negative[e] += negatives.max(0) as f32 * gap;
            xy[i] = x;
            xy[i + 1] = y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_matches_umap_learn() {
        // Values from umap.umap_.find_ab_params
        for (min_dist, spread, a, b) in [(0.1, 1.0, 1.5769, 0.8951), (0.5, 1.0, 0.5830, 1.3342)] {
            let got = fit_curve(min_dist, spread);
            assert!(
                (got.0 - a).abs() < 2e-3 && (got.1 - b).abs() < 2e-3,
                "{got:?}"
            );
        }
    }

    #[test]
    fn fast_pow_is_close() {
        for i in 1..4000 {
            let x = (i as f32 * 0.01 - 20.0).exp();
            for p in [0.6f32, 0.895, 1.33] {
                let r = fast_pow(x, p) / x.powf(p);
                assert!((r - 1.0).abs() < 2e-3, "x={x} p={p} ratio={r}");
            }
        }
    }

    #[test]
    fn separates_disconnected_groups() {
        // Three groups of 60 points, each linked only within itself.
        let (n, k) = (180u32, 6u32);
        let (mut idx, mut dist) = (vec![], vec![]);
        for i in 0..n {
            for j in 1..=k {
                idx.push(i / 60 * 60 + (i % 60 + j) % 60);
                dist.push(j as f32 * 0.1);
            }
        }
        let p = Params {
            mix: 1.0,
            min_dist: 0.1,
            spread: 1.0,
            epochs: 300,
            seed: 1,
            density: 0.0,
        };
        let mut u = Umap::new(&idx, &dist, k as usize, &p);
        assert_eq!(u.step(1000), 300);
        assert!(u.xy.iter().all(|v| v.is_finite()));
        let centre = |g: usize, c: usize| {
            (g * 60..(g + 1) * 60).map(|i| u.xy[2 * i + c]).sum::<f32>() / 60.0
        };
        for (g, h) in [(0, 1), (0, 2), (1, 2)] {
            let d = (centre(g, 0) - centre(h, 0)).hypot(centre(g, 1) - centre(h, 1));
            assert!(d > 1.0, "groups {g} and {h} are {d} apart");
        }
    }
}
