//! The no-GPU skip rule shared by every test that opens a device
//! (`ojas_test_support::skip::open_or_skip_with`). Platform-neutral, so the skip branch is
//! exercised on a machine that does have Metal and on Linux. Every case goes through
//! the `sink`, so no test writes an `OJAS-SKIP:` line that CI would count, and the
//! `forced` argument is passed explicitly, so `OJAS_FORCE_NO_GPU` cannot change them.

use ojas_test_support::skip::{open_or_skip_with, Gpu};

#[derive(Debug)]
struct NoDevice;

#[test]
fn an_opened_device_is_used_whether_or_not_the_skip_is_allowed() {
    let mut lines = Vec::new();
    for allow in [false, true] {
        let got =
            open_or_skip_with::<_, NoDevice>(Gpu::Metal, "dev", Ok(7), allow, false, &mut |l| {
                lines.push(l)
            });
        assert_eq!(got, Some(7));
    }
    assert!(lines.is_empty(), "{lines:?}");
}

#[test]
fn a_device_that_did_not_open_skips_when_allowed() {
    let mut lines = Vec::new();
    let got = open_or_skip_with::<u8, _>(Gpu::Metal, "dev", Err(NoDevice), true, false, &mut |l| {
        lines.push(l)
    });
    assert_eq!(got, None);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with(ojas_test_support::skip::TOKEN),
        "{lines:?}"
    );
}

#[test]
#[should_panic(expected = "OJAS_ALLOW_NO_GPU=1")]
fn a_device_that_did_not_open_fails_loudly_when_not_allowed() {
    let _ = open_or_skip_with::<u8, _>(Gpu::Metal, "dev", Err(NoDevice), false, false, &mut |_| {});
}
