use super::pick_next_prefill_slot;
use std::time::{Duration, Instant};

#[test]
fn shortest_remaining_prefill_finishes_cold_burst_sequentially() {
    let (t0, mut rem, mut order) = (Instant::now(), [8192usize; 8], Vec::new());
    while rem.iter().any(|&r| r > 0) {
        let Some(c) = pick_next_prefill_slot((0..8).map(|i| (i, rem[i], t0 + Duration::from_millis(i as u64), i))) else { break };
        rem[c] = rem[c].saturating_sub(2048);
        if rem[c] == 0 { order.push(c); }
    }
    assert_eq!(order, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(pick_next_prefill_slot([(0, 0, t0, 0), (1, 0, t0, 1)]), None);
}
