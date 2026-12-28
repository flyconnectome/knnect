//! t-SNE: the forces on some of the points, so that several workers can share the work.
//! Repulsion is approximated with a tree of squares (the method of Barnes and Hut).

/// Squares seen under a smaller angle count as one point. As in scikit-learn.
const ANGLE: f32 = 0.5;

pub struct Forces {
    /// The first of the points to calculate.
    from: usize,
    ptr: Vec<u32>,
    to: Vec<u32>,
    p: Vec<f32>,
    tree: Tree,
}

#[derive(Default)]
struct Tree {
    /// First of four children, or 0.
    child: Vec<u32>,
    count: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    /// One point of a square without children.
    point: Vec<(f32, f32)>,
    corner: (f32, f32),
    side: f32,
}

const DEEPEST: usize = 40;

impl Tree {
    fn add(&mut self) -> usize {
        self.child.push(0);
        self.count.push(0.0);
        self.x.push(0.0);
        self.y.push(0.0);
        self.point.push((0.0, 0.0));
        self.child.len() - 1
    }

    fn build(&mut self, xy: &[f32]) {
        for v in [&mut self.count, &mut self.x, &mut self.y] {
            v.clear();
        }
        self.child.clear();
        self.point.clear();
        let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in xy.as_chunks::<2>().0 {
            for c in 0..2 {
                low[c] = low[c].min(p[c]);
                high[c] = high[c].max(p[c]);
            }
        }
        self.corner = (low[0], low[1]);
        self.side = (high[0] - low[0]).max(high[1] - low[1]).max(1e-12) * 1.0001;
        self.add();
        for p in xy.as_chunks::<2>().0 {
            self.insert(p[0], p[1], 1.0);
        }
        for i in 0..self.count.len() {
            if self.count[i] > 0.0 {
                self.x[i] /= self.count[i];
                self.y[i] /= self.count[i];
            }
        }
    }

    fn insert(&mut self, x: f32, y: f32, weight: f32) {
        let (mut node, mut cx, mut cy, mut side) = (0, self.corner.0, self.corner.1, self.side);
        for depth in 0.. {
            let before = self.count[node];
            self.count[node] += weight;
            self.x[node] += x * weight;
            self.y[node] += y * weight;
            if self.child[node] == 0 {
                if before == 0.0 {
                    self.point[node] = (x, y);
                    return;
                }
                // Points in the same place share a square.
                if self.point[node] == (x, y) || depth >= DEEPEST {
                    return;
                }
                let first = self.add();
                for _ in 0..3 {
                    self.add();
                }
                self.child[node] = first as u32;
                // Move what was here one level down.
                let (px, py) = self.point[node];
                let half = side / 2.0;
                let into = first + (px >= cx + half) as usize + 2 * (py >= cy + half) as usize;
                self.count[into] = before;
                self.x[into] = px * before;
                self.y[into] = py * before;
                self.point[into] = (px, py);
            }
            side /= 2.0;
            let (right, below) = (x >= cx + side, y >= cy + side);
            node = self.child[node] as usize + right as usize + 2 * below as usize;
            cx += if right { side } else { 0.0 };
            cy += if below { side } else { 0.0 };
        }
    }

    /// The push on a point, and its share of the sum over all pairs.
    fn push(&self, x: f32, y: f32, stack: &mut Vec<(u32, f32)>) -> (f64, f64, f64) {
        let (mut fx, mut fy, mut sum) = (0f64, 0f64, 0f64);
        stack.clear();
        stack.push((0, self.side));
        while let Some((node, side)) = stack.pop() {
            let i = node as usize;
            if self.count[i] == 0.0 {
                continue;
            }
            let (dx, dy) = (x - self.x[i], y - self.y[i]);
            let d2 = dx * dx + dy * dy;
            if self.child[i] == 0 || side * side < ANGLE * ANGLE * d2 {
                // The point itself is in one of the squares, where it is at distance zero.
                let q = 1.0 / (1.0 + d2);
                let n = if d2 == 0.0 { self.count[i] - 1.0 } else { self.count[i] };
                sum += (n * q) as f64;
                fx += (n * q * q * dx) as f64;
                fy += (n * q * q * dy) as f64;
            } else {
                for c in 0..4 {
                    stack.push((self.child[i] + c, side / 2.0));
                }
            }
        }
        (fx, fy, sum)
    }
}

impl Forces {
    /// `ptr`, `to` and `p` say how strongly each of the points is drawn to others.
    pub fn new(from: usize, ptr: &[u32], to: &[u32], p: &[f32]) -> Self {
        Forces { from, ptr: ptr.to_vec(), to: to.to_vec(), p: p.to_vec(), tree: Tree::default() }
    }

    /// Writes the pull and push on each of the points: x and y of the pull, then of the
    /// push. Returns their share of the sum that the push must be divided by.
    pub fn at(&mut self, xy: &[f32], out: &mut [f32]) -> f64 {
        self.tree.build(xy);
        let mut stack = vec![];
        let mut total = 0.0;
        for (r, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let i = self.from + r;
            let (x, y) = (xy[2 * i], xy[2 * i + 1]);
            let (mut ax, mut ay) = (0f64, 0f64);
            for e in self.ptr[r] as usize..self.ptr[r + 1] as usize {
                let j = self.to[e] as usize;
                let (dx, dy) = (x - xy[2 * j], y - xy[2 * j + 1]);
                let f = self.p[e] / (1.0 + dx * dx + dy * dy);
                ax += (f * dx) as f64;
                ay += (f * dy) as f64;
            }
            let (px, py, sum) = self.tree.push(x, y, &mut stack);
            total += sum;
            out.copy_from_slice(&[ax as f32, ay as f32, px as f32, py as f32]);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_is_close_to_exact() {
        let mut seed = 3u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut xy: Vec<f32> = (0..2000).map(|_| next() * 30.0).collect();
        for i in 0..10 {
            xy[i + 20] = xy[i]; // some points in the same place
        }
        let n = xy.len() / 2;
        let mut f = Forces::new(0, &vec![0; n + 1], &[], &[]);
        let mut out = vec![0.0; 4 * n];
        let total = f.at(&xy, &mut out);
        let (mut exact, mut error, mut size) = (0f64, 0f64, 0f64);
        for i in 0..n {
            let (mut fx, mut fy) = (0f64, 0f64);
            for j in (0..n).filter(|&j| j != i) {
                let (dx, dy) = ((xy[2 * i] - xy[2 * j]) as f64, (xy[2 * i + 1] - xy[2 * j + 1]) as f64);
                let q = 1.0 / (1.0 + dx * dx + dy * dy);
                exact += q;
                fx += q * q * dx;
                fy += q * q * dy;
            }
            error += (out[4 * i + 2] as f64 - fx).hypot(out[4 * i + 3] as f64 - fy);
            size += fx.hypot(fy);
        }
        assert!((total / exact - 1.0).abs() < 0.02, "{total} {exact}");
        assert!(error / size < 0.05, "{}", error / size);
    }
}
