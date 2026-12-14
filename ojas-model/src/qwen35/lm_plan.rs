//! The data schedule of a language-model fine-tune (one owner since the wave-8 trainer moved it
//! here): a held-out evaluation block
//! fixed by the corpus length and the window width alone, a training pool that stays a whole window
//! away from it, and a seeded one-pass training order. Host only. The run's binary writes the result
//! to plan.json and the torch reference reads that file instead of reimplementing any of it.
//!
//! A step of `accum` windows (an accumulation group) takes windows `[s * accum, (s + 1) * accum)` of
//! the order a `schedule(.., steps * accum, ..)` call returns: [`Schedule::group`].

use ojas_kernels::SplitMix64;

/// The held-out windows' count wave 7's bar fixed (wave 8 asks for more, as an argument).
pub const EVAL_WINDOWS: usize = 16;

/// What one run reads: window starts into the id stream (a window of width `t` reads
/// ids[s .. s + t + 1), the last id being only a target).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    /// T (`t`).
    pub t: usize,
    /// Training windows available (one pass; no window is used twice).
    pub pool: usize,
    /// The start of step s's window.
    pub train_starts: Vec<usize>,
    /// The held-out windows, fixed by (n_ids, t, eval windows) alone.
    pub eval_starts: Vec<usize>,
}

impl Schedule {
    /// The window starts of step `s` when each step takes `accum` windows.
    pub fn group(&self, s: usize, accum: usize) -> Result<&[usize], String> {
        let lo = s.checked_mul(accum).ok_or("step * accum overflows")?;
        let hi = lo.checked_add(accum).ok_or("step * accum overflows")?;
        self.train_starts.get(lo..hi).ok_or_else(|| {
            format!(
                "step {s} of {accum} windows needs windows {lo}..{hi}, the schedule has {}",
                self.train_starts.len()
            )
        })
    }
}

/// `e_j = n - 1 - (k - j) * t`: the last held-out window ends at the last id.
pub fn eval_starts(n_ids: usize, t: usize, k: usize) -> Result<Vec<usize>, String> {
    if t == 0 || k == 0 {
        return Err("a window width and an eval window count must be positive".into());
    }
    let need = k
        .checked_mul(t)
        .and_then(|x| x.checked_add(1))
        .ok_or("eval block size overflows")?;
    if n_ids < need {
        return Err(format!(
            "{n_ids} ids cannot hold {k} eval windows of {t} (+1 target id)"
        ));
    }
    Ok((0..k).map(|j| n_ids - 1 - (k - j) * t).collect())
}

/// Training windows: starts `i * t`, as many as keep the last training id (exclusive end
/// `(m-1)*t + t + 1`) at least one whole window (t ids) before the first held-out id.
pub fn pool_size(n_ids: usize, t: usize, k: usize) -> Result<usize, String> {
    let first_eval = eval_starts(n_ids, t, k)?[0];
    let room = first_eval.checked_sub(t).ok_or_else(|| {
        format!("the eval block starts at id {first_eval}, no room for a gap of {t}")
    })?;
    // m * t + 1 <= room
    let m = room.saturating_sub(1) / t;
    if m == 0 {
        return Err(format!(
            "no training window fits before the {t}-id gap ahead of id {first_eval}"
        ));
    }
    Ok(m)
}

/// The Schedule for `steps` one-pass steps. Refuses more steps than the pool holds.
pub fn schedule(
    n_ids: usize,
    t: usize,
    k: usize,
    steps: usize,
    seed: u64,
) -> Result<Schedule, String> {
    let pool = pool_size(n_ids, t, k)?;
    if steps == 0 || steps > pool {
        return Err(format!(
            "{steps} steps against a pool of {pool} windows (one pass only)"
        ));
    }
    let mut perm: Vec<usize> = (0..pool).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..pool).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    Ok(Schedule {
        t,
        pool,
        train_starts: perm[..steps].iter().map(|&w| w * t).collect(),
        eval_starts: eval_starts(n_ids, t, k)?,
    })
}

/// The optimizer-step counts after which the held-out set is scored: 0 (before any update), every
/// `every`-th, and the last.
pub fn eval_steps(steps: usize, every: usize) -> Result<Vec<usize>, String> {
    if every == 0 {
        return Err("--eval-every must be positive".into());
    }
    let mut v: Vec<usize> = (0..=steps).step_by(every).collect();
    if v.last() != Some(&steps) {
        v.push(steps);
    }
    Ok(v)
}

/// The provider's adapter seed of a run: seed 0 is the 2B smoke's.
pub fn lora_seed(base: u64, seed: u64) -> u64 {
    base ^ seed
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: usize = 512;

    #[test]
    fn eval_block_is_fixed_by_length_and_width_and_ends_at_the_last_id() {
        let n = 300_000;
        let e = eval_starts(n, T, 16).unwrap();
        assert_eq!(e.len(), 16);
        assert_eq!(*e.last().unwrap() + T + 1, n);
        assert!(e.windows(2).all(|w| w[1] - w[0] == T));
        assert!(eval_starts(16 * T, T, 16).is_err());
        assert!(eval_starts(16 * T + 1, T, 16).is_ok());
    }

    #[test]
    fn training_windows_never_touch_the_gap_before_the_held_out_block() {
        for n in [20_000usize, 123_457, 280_001, 1_000_003] {
            let s = schedule(n, T, 16, pool_size(n, T, 16).unwrap(), 7).unwrap();
            let first_eval = s.eval_starts[0];
            for &st in &s.train_starts {
                assert!(
                    st + T + 1 + T <= first_eval,
                    "n {n}: window {st} too close to {first_eval}"
                );
            }
            assert_eq!(s.train_starts.len(), s.pool);
            // One pass: every pool window exactly once.
            let mut u = s.train_starts.clone();
            u.sort_unstable();
            u.dedup();
            assert_eq!(u.len(), s.pool);
        }
    }

    #[test]
    fn pool_is_the_largest_that_keeps_the_gap() {
        let n = 280_001;
        let m = pool_size(n, T, 16).unwrap();
        let first_eval = eval_starts(n, T, 16).unwrap()[0];
        assert!(m * T < first_eval - T);
        assert!((m + 1) * T + 1 > first_eval - T);
    }

    #[test]
    fn a_seed_fixes_the_order_and_another_changes_it_but_never_the_eval_set() {
        let n = 280_001;
        let a = schedule(n, T, 16, 300, 0).unwrap();
        assert_eq!(a, schedule(n, T, 16, 300, 0).unwrap());
        let b = schedule(n, T, 16, 300, 1).unwrap();
        assert_ne!(a.train_starts, b.train_starts);
        assert_eq!(a.eval_starts, b.eval_starts);
        assert!(a.train_starts.iter().all(|s| s % T == 0));
    }

    #[test]
    fn refuses_more_steps_than_the_pool_and_a_corpus_too_small() {
        let n = 40_000;
        let pool = pool_size(n, T, 16).unwrap();
        assert!(schedule(n, T, 16, pool + 1, 0).is_err());
        assert!(schedule(n, T, 16, 0, 0).is_err());
        assert!(pool_size(16 * T + 1, T, 16).is_err());
        assert!(pool_size(10, T, 16).is_err());
    }

    #[test]
    fn eval_steps_start_at_zero_and_end_at_the_last_step() {
        assert_eq!(eval_steps(300, 20).unwrap().len(), 16);
        assert_eq!(eval_steps(300, 20).unwrap()[..3], [0, 20, 40]);
        assert_eq!(*eval_steps(300, 20).unwrap().last().unwrap(), 300);
        assert_eq!(eval_steps(45, 20).unwrap(), vec![0, 20, 40, 45]);
        assert_eq!(eval_steps(40, 10).unwrap(), vec![0, 10, 20, 30, 40]);
        assert!(eval_steps(10, 0).is_err());
    }

    #[test]
    fn a_step_takes_its_accum_windows_in_order_and_refuses_past_the_end() {
        let s = schedule(280_001, T, 16, 8, 0).unwrap();
        assert_eq!(s.group(1, 4).unwrap(), &s.train_starts[4..8]);
        assert!(s.group(2, 4).is_err());
        assert!(s.group(usize::MAX, 2).is_err());
    }

    /// The committed plan.json fixture is what this function produced on one recorded run (the
    /// arguments are the call below); the moved code must reproduce it exactly. The file is a
    /// byte-for-byte copy of that run's `main/plan.json`; the run's other results are not in
    /// this repository.
    #[test]
    fn reproduces_the_committed_wave_7_plan() {
        let text = include_str!("../../tests/fixtures/lm_plan_wave7_main.json");
        let list = |key: &str| -> Vec<usize> {
            let at = text.find(&format!("\"{key}\":[")).expect(key) + key.len() + 4;
            let end = at + text[at..].find(']').unwrap();
            text[at..end]
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect()
        };
        let n: usize = 326_355;
        assert!(text.contains(&format!("\"n_ids\":{n}")));
        let s = schedule(n, 512, 16, 300, 0).unwrap();
        assert_eq!(s.pool, 620);
        assert_eq!(s.train_starts, list("train_starts"));
        assert_eq!(s.eval_starts, list("eval_starts"));
        assert_eq!(lora_seed(0x104a, 0), 4170);
    }

    #[test]
    fn lora_seed_zero_is_the_smoke_seed() {
        assert_eq!(lora_seed(0x104a, 0), 0x104a);
        assert_ne!(lora_seed(0x104a, 1), 0x104a);
    }
}
