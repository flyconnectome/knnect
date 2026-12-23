//! The directions in which rows differ most, found by repeated multiplication with a few
//! random directions (randomised subspace iteration).

use crate::knn::Rows;

const EXTRA: usize = 12;
const ROUNDS: usize = 7;

/// Coordinates of each row along the first `k` principal components, row by row. The
/// table must have fewer components than rows and columns.
pub fn pca(rows: Rows, cols: usize, k: usize, seed: u32) -> Vec<f32> {
    let n = rows.len();
    let b = (k + EXTRA).min(n).min(cols);
    let mut mean = vec![0f64; cols];
    for i in 0..n {
        for (c, v) in rows.row(i) {
            mean[c] += v as f64 / n as f64;
        }
    }
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut q: Vec<f32> = (0..cols * b)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    orthonormalise(&mut q, b);
    let mut y = vec![];
    for round in 0..ROUNDS {
        y = forward(rows, &mean, &q, b);
        if round + 1 == ROUNDS {
            break;
        }
        orthonormalise(&mut y, b);
        q = backward(rows, &mean, &y, b);
        orthonormalise(&mut q, b);
    }
    // Turn the directions so that they are the components themselves.
    let mut gram = vec![0f64; b * b];
    for r in y.chunks_exact(b) {
        for i in 0..b {
            for j in 0..b {
                gram[i * b + j] += r[i] as f64 * r[j] as f64;
            }
        }
    }
    let (values, vectors) = eigen(gram, b);
    let mut order: Vec<usize> = (0..b).collect();
    order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
    let mut out = vec![0f32; n * k];
    for (o, r) in out.chunks_exact_mut(k).zip(y.chunks_exact(b)) {
        for (j, o) in o.iter_mut().enumerate().take(b) {
            *o = (0..b).map(|i| r[i] as f64 * vectors[i * b + order[j]]).sum::<f64>() as f32;
        }
    }
    out
}

/// The centred table times `q`.
fn forward(rows: Rows, mean: &[f64], q: &[f32], b: usize) -> Vec<f32> {
    let mut shift = vec![0f64; b];
    for (m, r) in mean.iter().zip(q.chunks_exact(b)) {
        for (s, &x) in shift.iter_mut().zip(r) {
            *s += m * x as f64;
        }
    }
    let mut y = vec![0f32; rows.len() * b];
    for (i, y) in y.chunks_exact_mut(b).enumerate() {
        for (c, v) in rows.row(i) {
            for (y, x) in y.iter_mut().zip(&q[c * b..(c + 1) * b]) {
                *y += v * x;
            }
        }
        for (y, s) in y.iter_mut().zip(&shift) {
            *y -= *s as f32;
        }
    }
    y
}

/// The centred table, turned on its side, times `y`.
fn backward(rows: Rows, mean: &[f64], y: &[f32], b: usize) -> Vec<f32> {
    let mut q = vec![0f32; mean.len() * b];
    let mut sum = vec![0f64; b];
    for (i, y) in y.chunks_exact(b).enumerate() {
        for (s, &x) in sum.iter_mut().zip(y) {
            *s += x as f64;
        }
        for (c, v) in rows.row(i) {
            for (q, x) in q[c * b..(c + 1) * b].iter_mut().zip(y) {
                *q += v * x;
            }
        }
    }
    for (m, q) in mean.iter().zip(q.chunks_exact_mut(b)) {
        for (q, s) in q.iter_mut().zip(&sum) {
            *q -= (m * s) as f32;
        }
    }
    q
}

/// Makes the columns of a tall table perpendicular and of length 1. Twice, as once is not
/// accurate enough. Columns that add nothing new become zero.
fn orthonormalise(m: &mut [f32], b: usize) {
    for _ in 0..2 {
        let mut gram = vec![0f64; b * b];
        for r in m.chunks_exact(b) {
            for i in 0..b {
                let x = r[i] as f64;
                for j in 0..=i {
                    gram[i * b + j] += x * r[j] as f64;
                }
            }
        }
        // Cholesky: gram = l l'.
        let mut l = gram;
        for i in 0..b {
            let before = l[i * b + i];
            for j in 0..=i {
                let mut s = l[i * b + j];
                for p in 0..j {
                    s -= l[i * b + p] * l[j * b + p];
                }
                l[i * b + j] = if i == j {
                    if s > 1e-10 * before.max(1e-300) { s.sqrt() } else { 0.0 }
                } else if l[j * b + j] > 0.0 {
                    s / l[j * b + j]
                } else {
                    0.0
                };
            }
        }
        for r in m.chunks_exact_mut(b) {
            for i in 0..b {
                let mut s = r[i] as f64;
                for p in 0..i {
                    s -= l[i * b + p] * r[p] as f64;
                }
                r[i] = if l[i * b + i] > 0.0 { (s / l[i * b + i]) as f32 } else { 0.0 };
            }
        }
    }
}

/// Eigenvalues and eigenvectors (in columns) of a symmetric matrix, by Jacobi's method.
fn eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..n).map(|i| (0..i).map(|j| a[i * n + j].powi(2)).sum::<f64>()).sum();
        let size: f64 = (0..n).map(|i| a[i * n + i].powi(2)).sum();
        if off <= 1e-22 * size.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let x = a[p * n + q];
                if x == 0.0 {
                    continue;
                }
                let t = (a[q * n + q] - a[p * n + p]) / (2.0 * x);
                let t = if t >= 0.0 { 1.0 } else { -1.0 } / (t.abs() + (t * t + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for i in 0..n {
                    let (x, y) = (a[i * n + p], a[i * n + q]);
                    a[i * n + p] = c * x - s * y;
                    a[i * n + q] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (a[p * n + i], a[q * n + i]);
                    a[p * n + i] = c * x - s * y;
                    a[q * n + i] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * x - s * y;
                    v[i * n + q] = s * x + c * y;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knn::Rows;

    /// Points on a line in space, with a little spread to one side.
    #[test]
    fn finds_the_main_directions() {
        let n = 200;
        let (mut indptr, mut indices, mut values) = (vec![0u32], vec![], vec![]);
        let place = |i: usize| (i as f32 - 99.5, ((i * 37) % 11) as f32 - 5.0);
        for i in 0..n {
            let (a, b) = place(i);
            for (c, v) in [0.6 * a + 7.0, 0.8 * a - 3.0, 0.2 * b].into_iter().enumerate() {
                indices.push(c as u32);
                values.push(v);
            }
            indptr.push(indices.len() as u32);
        }
        let rows = Rows { indptr: &indptr, indices: &indices, values: &values };
        let scores = pca(rows, 3, 2, 1);
        let sign = (scores[0] * place(0).0).signum();
        for i in 0..n {
            assert!((scores[2 * i] * sign - place(i).0).abs() < 0.05, "{i}: {}", scores[2 * i]);
        }
        let second: f32 = (0..n).map(|i| scores[2 * i + 1].powi(2)).sum();
        let expected: f32 = (0..n).map(|i| (0.2 * place(i).1).powi(2)).sum();
        assert!((second / expected - 1.0).abs() < 0.05, "{second} {expected}");
    }
}
