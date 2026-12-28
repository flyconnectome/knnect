//! Connections over one stop in between, keeping only the strongest.

use crate::knn::Rows;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Sparse rows that own their values.
pub struct Table {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

/// The product `a * b`, of which each row keeps its `keep` largest values. Of equal values,
/// those in the first columns are kept.
///
/// The full product of a connectome with itself is often far too large to hold, although
/// nearly all of its values are tiny. Here, only one full row per thread exists at a time.
/// Returns `None` if there are more than 2^32 values left.
pub fn strongest_product(a: Rows, b: Rows, cols: usize, keep: usize) -> Option<Table> {
    let start = || (vec![0f32; cols], vec![false; cols], vec![]);
    let row = |(sums, seen, touched): &mut (Vec<f32>, Vec<bool>, Vec<u32>), i: usize| -> Vec<(u32, f32)> {
        touched.clear();
        for (mid, v) in a.row(i) {
            for (c, w) in b.row(mid) {
                if !seen[c] {
                    seen[c] = true;
                    touched.push(c as u32);
                }
                sums[c] += v * w;
            }
        }
        let mut found: Vec<(u32, f32)> = touched.iter().map(|&c| (c, sums[c as usize])).filter(|x| x.1 > 0.0).collect();
        for &c in touched.iter() {
            sums[c as usize] = 0.0;
            seen[c as usize] = false;
        }
        if found.len() > keep {
            if keep > 0 {
                found.select_nth_unstable_by(keep - 1, |x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            }
            found.truncate(keep);
        }
        found.sort_unstable_by_key(|x| x.0);
        found
    };
    #[cfg(feature = "parallel")]
    let rows: Vec<_> = (0..a.len()).into_par_iter().with_min_len(16).map_init(start, row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<_> = {
        let mut state = start();
        (0..a.len()).map(|i| row(&mut state, i)).collect()
    };
    let total: usize = rows.iter().map(Vec::len).sum();
    u32::try_from(total).ok()?;
    let mut out = Table { indptr: vec![0], indices: Vec::with_capacity(total), values: Vec::with_capacity(total) };
    for r in rows {
        out.indices.extend(r.iter().map(|x| x.0));
        out.values.extend(r.iter().map(|x| x.1));
        out.indptr.push(out.indices.len() as u32);
    }
    Some(out)
}
