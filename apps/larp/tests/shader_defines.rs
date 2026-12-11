#[path = "../build_support/shader_defines.rs"]
mod shader_defines;

use shader_defines::{defines, same, stamp};

#[test]
fn only_diagnostics_builds_compile_the_ray_tracing_counters() {
    assert_eq!(defines(true), ["-DLARP_RT_COUNTS"]);
    assert!(defines(false).is_empty());
}

#[test]
fn outputs_are_kept_only_when_their_stamp_names_the_same_defines() {
    for diagnostics in [false, true] {
        let now = defines(diagnostics);
        let other = defines(!diagnostics);
        // The same set, also the empty one (a release build after a release build).
        assert!(same(&now, Some(&stamp(&now))), "{now:?}");
        // The other set: a release build after a diagnostics build, and the other way.
        assert!(!same(&now, Some(&stamp(&other))), "{now:?} after {other:?}");
        // The old layout can have counted shaders in the ordinary directory.
        assert!(!same(&now, Some(&now.join("\n"))));
        // No stamp: outputs of unknown defines.
        assert!(!same(&now, None), "{now:?} with no stamp");
    }
}
