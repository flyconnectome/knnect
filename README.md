# knnect

Nearest neighbours, layouts and dendrograms for large sparse tables, on a laptop.

Made for comparing connectomes, where a table has one row per neuron, thousands of columns, and
is about 1% filled. The distances between all pairs of rows are never held in memory: for
100,000 neurons, that alone would take 40 GB.

```python
import knnect

indices, distances = knnect.neighbors(X, k=15)     # X: sparse, one row per neuron
xy = knnect.umap(indices, distances)               # a layout in two dimensions
Z = knnect.ward(X, indices)                        # a dendrogram, as in SciPy
```

| Function | Does |
|---|---|
| `neighbors` | Exact nearest neighbours. With `groups`, finds neighbours in every group, such as every dataset |
| `umap` | A layout that follows umap-learn. Can start from another layout, so that the two can be compared |
| `ward` | A dendrogram from the table and its neighbours. The best choice in most cases |
| `average` | A dendrogram from neighbours alone, for example from NBLAST. Splits off outliers first, so cut it at a height and not into a number of clusters |
| `two_hop` | Connections over one stop in between, keeping the strongest of each neuron. The stops can be other neurons than those it starts from |

The same input always gives the same result, whatever the number of processor cores.

## Speed

On an Apple M3 Max, for 115,982 neurons from two connectomes and 19,826 columns:

| Step | Time |
|---|---|
| `neighbors`, 15 per neuron | 6 s |
| `ward` | 4 s |
| `average` | 1 s |

`two_hop` for 155,274 neurons and 9.8 million connections takes 1 s.

## Installation

```bash
pip install knnect
```

For the latest state of this repository, which needs [Rust](https://rustup.rs):

```bash
pip install git+https://github.com/flyconnectome/knnect.git
```

## Development

| Folder | Contents |
|---|---|
| `core/` | All calculations, in Rust. Needs no other packages, apart from `rayon` to use several cores |
| `python/` | The Python interface |
| `wasm/` | The interface for the browser, used by [bigclust-web](https://github.com/flyconnectome/bigclust-web) |

```bash
uv venv && uv pip install -e ".[dev]"      # repeat after changing Rust code
uv run --no-sync pytest                    # compares with scikit-learn and SciPy
cargo test --release -p knnect
cargo build -p knnect-wasm --profile wasm --target wasm32-unknown-unknown
```

To publish a version, set it in `Cargo.toml`, run `cargo check` so that `Cargo.lock` follows, merge,
and push a tag such as `v0.1.0`. GitHub then puts it on PyPI once all checks have passed.

`core/` started as part of bigclust-web, and has kept its history from there.

## License

GPL-3.0-or-later
