//! Connections over one stop in between, keeping only the strongest.

use crate::knn::{Rows, Table};
use rayon::prelude::*;

/// The product `a * b`, of which each row keeps its `keep` largest values above zero. Of equal
/// values, those in the first columns are kept. `cols` is the number of columns of `b`.
///
/// The full product of a connectome with itself is often far too large to hold, although nearly
/// all of its values are tiny. Here, only one full row per thread exists at a time. Returns
/// `None` if there are more than 2^32 values left.
pub fn strongest_product(a: Rows, b: Rows, cols: usize, keep: usize) -> Option<Table> {
    let start = || (vec![0f32; cols], vec![false; cols], vec![], vec![]);
    let rows = (0..a.len()).into_par_iter().with_min_len(16).map_init(start, |(sums, seen, touched, found), i| {
        for (mid, v) in a.row(i) {
            for (c, w) in b.row(mid) {
                if !seen[c] {
                    seen[c] = true;
                    touched.push(c);
                }
                sums[c] += v * w;
            }
        }
        found.clear();
        for c in touched.drain(..) {
            seen[c] = false;
            found.push((c as u32, std::mem::take(&mut sums[c])));
        }
        found.retain(|x: &(u32, f32)| x.1 > 0.0);
        if found.len() > keep {
            found.select_nth_unstable_by(keep, |x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            found.truncate(keep);
        }
        found.sort_unstable_by_key(|x| x.0);
        found.clone() // only as large as what is kept
    });
    let rows: Vec<Vec<(u32, f32)>> = rows.collect();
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
