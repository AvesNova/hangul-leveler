//! Prints FSRS-7 reference numbers from fsrs-rs itself (public API only).
//! stdin: one history per line, `name<TAB>rating:delta_t_days,rating:delta_t_days,...`
//! stdout: one JSON object per line.
use fsrs::{FSRS, FSRSItem, FSRSReview, ModelVersion};
use std::io::{self, BufRead, Write};

const RETENTIONS: [f32; 4] = [0.7, 0.8, 0.9, 0.95];
const PROBE_DAYS: [f32; 8] = [0.0, 1.0 / 86400.0, 1.0 / 1440.0, 0.01, 1.0, 10.0, 400.0, 5000.0];

fn main() {
    let fsrs = FSRS::new(&[]).unwrap();
    assert_eq!(fsrs.version(), ModelVersion::Fsrs7);
    let out = io::stdout();
    let mut out = out.lock();
    let first = fsrs.next_states(None, 0.9, 0).unwrap();
    eprintln!("doctest check next_states(None, 0.9, 0): {first:?}");
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (name, rest) = line.split_once('\t').unwrap();
        let reviews: Vec<FSRSReview> = rest
            .split(',')
            .map(|pair| {
                let (rating, delta_t) = pair.split_once(':').unwrap();
                FSRSReview { rating: rating.parse().unwrap(), delta_t: delta_t.parse().unwrap() }
            })
            .collect();
        let state = fsrs.memory_state(FSRSItem { reviews: reviews.clone() }, None).unwrap();
        let states = fsrs.historical_memory_states(FSRSItem { reviews }, None).unwrap();
        assert_eq!(*states.last().unwrap(), state);
        let states: Vec<String> = states
            .iter()
            .map(|s| format!("[{:?},{:?},{:?}]", s.stability, s.difficulty, s.stability_fast))
            .collect();
        let intervals: Vec<String> = RETENTIONS
            .iter()
            .map(|&r| format!("{:?}", fsrs.next_interval_for_state(state, r)))
            .collect();
        let recall: Vec<String> = PROBE_DAYS
            .iter()
            .map(|&t| format!("{:?}", fsrs.current_retrievability(state, t)))
            .collect();
        writeln!(
            out,
            "{{\"name\":\"{}\",\"states\":[{}],\"intervals\":[{}],\"retrievability\":[{}]}}",
            name, states.join(","), intervals.join(","), recall.join(",")
        )
        .unwrap();
    }
}
