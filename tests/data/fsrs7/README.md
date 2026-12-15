# FSRS-7 reference vectors

`reference_vectors.json` is output of fsrs-rs itself (tag v7.0.0, commit
47b8a16fd7c670ba25c5a06dfd46609d8d212046, BSD-3-Clause), used by `tests/test_fsrs7.py` to check
the Python port in `src/leveler/scheduling/fsrs7.py`. It is a subset (126 of 540) of the
histories an independent review generated; its header says how they were produced and what
each field means.

`oracle/` is the Rust program that produced them: it reads one history per line on stdin
(`name<TAB>rating:elapsed_days,rating:elapsed_days,...`) and prints one JSON object per line
with the memory state after every review (`FSRS::historical_memory_states`), the intervals at
desired retention 0.70/0.80/0.90/0.95 (`next_interval_for_state`) and retrievability at eight
delays (`current_retrievability`), all with default parameters.

To regenerate (rustc 1.100.1, x86_64-unknown-linux-gnu was used):

```
git clone --depth 1 --branch v7.0.0 https://github.com/open-spaced-repetition/fsrs-rs
# Cargo.toml expects the clone at ../../../ref/fsrs-rs relative to oracle/; adjust the path.
cd oracle && cargo build --release
printf 'example\t3:0,3:0.0069444,1:30\n' | target/release/fsrs7-oracle
```

Do not commit `oracle/target/`.
