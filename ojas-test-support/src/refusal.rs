//! Helpers for tests that a refusal is the right refusal and left nothing behind.
//!
//! A bare `is_err()` passes for any error: the wrong variant, a different op,
//! a failure that happened after the call had already charged a budget. A
//! test that reads the follow-up budget on a fresh `Budget` proves nothing
//! about the one that refused. These helpers make the caller state which
//! variant it expects (a matcher closure, so the crate names no ojas error
//! type) and read the live bytes through the caller's closure on the very
//! budget that refused.

use std::fmt::Debug;

/// Require `result` to be an `Err` that `matches` accepts, and return it.
///
/// `matches` is the caller's statement of the exact variant (and of the op
/// name, where the error carries one). `what` names the case in the failure.
///
/// # Panics
/// If `result` is `Ok`, or `matches` rejects the error.
pub fn expect_refusal<T: Debug, E: Debug>(
    what: &str,
    result: Result<T, E>,
    matches: impl FnOnce(&E) -> bool,
) -> E {
    match result {
        Ok(value) => panic!("{what}: expected a refusal, got Ok({value:?})"),
        Err(err) if matches(&err) => err,
        Err(err) => panic!("{what}: refused with the wrong error: {err:?}"),
    }
}

/// Run `call`, require the refusal `matches` accepts, and require that the
/// live bytes `live` reads afterwards equal what it read before the call.
///
/// `live` must read the budget that `call` charges (the one that refused), not
/// a fresh one. Returns the error so the caller can inspect its fields.
///
/// # Panics
/// If `call` succeeds, `matches` rejects the error, or the live bytes moved.
pub fn refuses_and_leaves_live_unchanged<T, E, L>(
    what: &str,
    live: impl Fn() -> L,
    call: impl FnOnce() -> Result<T, E>,
    matches: impl FnOnce(&E) -> bool,
) -> E
where
    T: Debug,
    E: Debug,
    L: PartialEq + Debug,
{
    let before = live();
    let err = expect_refusal(what, call(), matches);
    let after = live();
    assert_eq!(
        after, before,
        "{what}: the refusal left the budget's live bytes changed (error: {err:?})"
    );
    err
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[derive(Debug, PartialEq)]
    enum Error {
        Shape(&'static str),
        Capacity,
    }

    fn is_shape(op: &'static str) -> impl Fn(&Error) -> bool {
        move |e| matches!(e, Error::Shape(got) if *got == op)
    }

    #[test]
    fn the_matching_variant_and_op_pass_and_the_error_comes_back() {
        let live = Cell::new(64u64);
        let err = refuses_and_leaves_live_unchanged(
            "ok",
            || live.get(),
            || Err::<(), _>(Error::Shape("linear")),
            is_shape("linear"),
        );
        assert_eq!(err, Error::Shape("linear"));
    }

    #[test]
    #[should_panic(expected = "wrong: expected a refusal, got Ok(5)")]
    fn a_success_is_not_a_refusal() {
        let _ = refuses_and_leaves_live_unchanged(
            "wrong",
            || 0u64,
            || Ok::<_, Error>(5),
            is_shape("linear"),
        );
    }

    #[test]
    #[should_panic(expected = "variant: refused with the wrong error: Capacity")]
    fn another_variant_is_not_accepted() {
        let _ = refuses_and_leaves_live_unchanged(
            "variant",
            || 0u64,
            || Err::<(), _>(Error::Capacity),
            is_shape("linear"),
        );
    }

    #[test]
    #[should_panic(expected = "op: refused with the wrong error: Shape(\"conv\")")]
    fn the_right_variant_with_another_op_name_is_not_accepted() {
        let _ = expect_refusal("op", Err::<(), _>(Error::Shape("conv")), is_shape("linear"));
    }

    #[test]
    #[should_panic(expected = "leak: the refusal left the budget's live bytes changed")]
    fn a_refusal_that_charged_the_budget_fails() {
        let live = Cell::new(64u64);
        let _ = refuses_and_leaves_live_unchanged(
            "leak",
            || live.get(),
            || {
                live.set(live.get() + 16);
                Err::<(), _>(Error::Capacity)
            },
            |e| *e == Error::Capacity,
        );
    }
}
