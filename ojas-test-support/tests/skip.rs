//! The counted device-skip mechanism. Every case goes through the `sink`, so no test here
//! writes `OJAS-SKIP:` to stderr (CI counts those lines), and `forced` is passed
//! explicitly, so `OJAS_FORCE_NO_GPU` cannot change a result.

use ojas_test_support::skip::{allow_from, forced_from, line, open_or_skip_with, Gpu, TOKEN};

#[derive(Debug)]
struct NoDevice;

/// The rule is `OJAS_ALLOW_NO_GPU=1` and nothing else. Before this module, the
/// `ojas-model` helper (`var_os(..).is_some()`) also skipped on `0` and on an empty value;
/// `allow_from(Some("0")) == false` contradicts that rule.
#[test]
fn only_exactly_one_allows_a_skip() {
    assert!(!allow_from(None));
    assert!(allow_from(Some("1")));
    assert!(!allow_from(Some("0")));
    assert!(!allow_from(Some("")));
    assert!(!allow_from(Some("true")));
}

#[test]
fn an_opened_device_is_used_and_nothing_is_sunk() {
    let mut lines = Vec::new();
    for allow in [false, true] {
        let got =
            open_or_skip_with::<_, NoDevice>(Gpu::Wgpu, "dev", Ok(7), allow, false, &mut |l| {
                lines.push(l)
            });
        assert_eq!(got, Some(7));
    }
    assert!(lines.is_empty(), "{lines:?}");
}

#[test]
fn a_failed_open_with_allow_sinks_exactly_one_counted_line() {
    let mut lines = Vec::new();
    let got = open_or_skip_with::<u8, _>(
        Gpu::Wgpu,
        "WgpuBackend::open",
        Err(NoDevice),
        true,
        false,
        &mut |l| lines.push(l),
    );
    assert_eq!(got, None);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with(TOKEN), "{lines:?}");
    assert!(lines[0].contains("[wgpu]"), "{lines:?}");
    assert!(lines[0].contains("WgpuBackend::open"), "{lines:?}");
}

#[test]
#[should_panic(expected = "OJAS_ALLOW_NO_GPU=1")]
fn a_failed_open_without_allow_panics() {
    let _ = open_or_skip_with::<u8, _>(Gpu::Wgpu, "dev", Err(NoDevice), false, false, &mut |_| {});
}

#[test]
fn a_forced_open_skips_when_allowed_even_though_the_device_opened() {
    let mut lines = Vec::new();
    let got = open_or_skip_with::<_, NoDevice>(Gpu::Metal, "dev", Ok(7), true, true, &mut |l| {
        lines.push(l)
    });
    assert_eq!(got, None);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("[metal]"), "{lines:?}");
}

#[test]
#[should_panic(expected = "OJAS_ALLOW_NO_GPU=1")]
fn a_forced_open_without_allow_panics() {
    let _ = open_or_skip_with::<_, NoDevice>(Gpu::Metal, "dev", Ok(7), false, true, &mut |_| {});
}

#[test]
fn the_line_names_the_backend_only_when_there_is_one() {
    assert_eq!(line(Some(Gpu::Metal), "w", "r"), "OJAS-SKIP: [metal] w: r");
    assert_eq!(line(Some(Gpu::Wgpu), "w", "r"), "OJAS-SKIP: [wgpu] w: r");
    assert_eq!(line(None, "w", "r"), "OJAS-SKIP: w: r");
}

#[test]
fn forced_from_reads_metal_wgpu_and_all() {
    for gpu in [Gpu::Metal, Gpu::Wgpu] {
        assert!(!forced_from(None, gpu));
        assert!(forced_from(Some("all"), gpu));
    }
    assert!(forced_from(Some("metal"), Gpu::Metal));
    assert!(!forced_from(Some("metal"), Gpu::Wgpu));
    assert!(forced_from(Some("wgpu"), Gpu::Wgpu));
    assert!(!forced_from(Some("wgpu"), Gpu::Metal));
}

#[test]
fn forced_from_refuses_any_other_value() {
    for bad in ["", "Metal", "1", "none", "metal,wgpu"] {
        let r = std::panic::catch_unwind(|| forced_from(Some(bad), Gpu::Metal));
        assert!(r.is_err(), "{bad:?} was accepted");
    }
}
