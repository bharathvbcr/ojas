//! ft-7304e7f9 K2: `CpuSession::apply_batch_update` must leave the session exactly as it was when
//! it refuses, so a retried `update()` applies the same batch.

use super::*;

const K: usize = 2;
const D: usize = 2;

fn fresh(budget: &Budget) -> (CpuSession, CpuPool) {
    let init = [1.0_f32, 1.0, -1.0, -1.0];
    let pool = CpuPool::new(Some(1)).expect("pool");
    let mut sess =
        CpuSession::new(K, D, false, 0.1, 1e-4, 1.0, 42, &init, budget).expect("session");
    sess.reset_pass_accumulators(false);
    let rows = [0.5_f32, 1.5, 2.0, 0.0, -2.0, -1.0, -0.5, -3.0];
    sess.accumulate_f32_chunk(&pool, &rows, 4, CpuMath::Exact, None, budget)
        .expect("accumulate");
    (sess, pool)
}

struct State {
    centroids: Vec<u32>,
    usage: Vec<u32>,
    c_eff: Vec<u32>,
    sums: Vec<u32>,
    counts: Vec<u64>,
}

fn state(s: &CpuSession) -> State {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    State {
        centroids: bits(s.centroids.as_slice()),
        usage: bits(s.usage.as_slice()),
        c_eff: bits(s.c_eff.as_slice()),
        sums: bits(s.batch_sums.as_slice()),
        counts: s.batch_counts.as_slice().to_vec(),
    }
}

fn assert_same(a: &State, b: &State, what: &str) {
    assert_eq!(a.centroids, b.centroids, "{what}: centroids");
    assert_eq!(a.usage, b.usage, "{what}: usage");
    assert_eq!(a.c_eff, b.c_eff, "{what}: c_eff");
    assert_eq!(a.sums, b.sums, "{what}: batch_sums");
    assert_eq!(a.counts, b.counts, "{what}: batch_counts");
}

fn clean_after_update(budget: &Budget) -> State {
    let (mut s, _pool) = fresh(budget);
    s.apply_batch_update(0.5, 0, false).expect("clean update");
    state(&s)
}

#[test]
fn refused_refresh_on_shared_c_eff_leaves_session_unconsumed() {
    let budget = Budget::new(1 << 20);
    let want = clean_after_update(&budget);
    let (mut s, _pool) = fresh(&budget);
    let before = state(&s);

    let held = Arc::clone(&s.c_eff);
    let err = s
        .apply_batch_update(0.5, 0, false)
        .expect_err("a shared c_eff must refuse the refresh");
    assert!(matches!(err, OjasError::Backend { .. }), "got {err:?}");
    assert_same(&state(&s), &before, "after refusal");

    drop(held);
    s.apply_batch_update(0.5, 0, false).expect("retry");
    assert_same(&state(&s), &want, "retried update vs uninterrupted");
}

#[test]
fn refused_refresh_on_nonfinite_centroid_leaves_session_unconsumed() {
    let budget = Budget::new(1 << 20);
    let want = clean_after_update(&budget);
    let (mut s, _pool) = fresh(&budget);
    let before = state(&s);

    // An overflowed f32 batch sum makes the new mean infinite, so the refresh refuses.
    s.batch_sums.as_mut_slice()[0] = f32::INFINITY;
    let poisoned = state(&s);
    let err = s
        .apply_batch_update(0.5, 0, false)
        .expect_err("an infinite mean must refuse the refresh");
    assert!(matches!(err, OjasError::NonFinite { .. }), "got {err:?}");
    assert_same(&state(&s), &poisoned, "after refusal");

    s.batch_sums.as_mut_slice()[0] = f32::from_bits(before.sums[0]);
    s.apply_batch_update(0.5, 0, false).expect("retry");
    assert_same(&state(&s), &want, "retried update vs uninterrupted");
}
