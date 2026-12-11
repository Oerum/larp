//! The dxc defines a build of the replacement shaders takes, and whether outputs a build
//! made with another set can be kept.

/// The defines for a build with the `larp` package's own `diagnostics` feature on or off
/// (`larp-gpu/diagnostics` alone does not count): the ray tracing counters (`rt_count` in the
/// replacements) are compiled only into diagnostics builds.
pub fn defines(diagnostics: bool) -> Vec<&'static str> {
    if diagnostics {
        vec!["-DLARP_RT_COUNTS"]
    } else {
        Vec::new()
    }
}

/// What the stamp file beside the outputs holds for `defines`.
pub fn stamp(defines: &[&str]) -> String {
    format!("rt-counts-variants\n{}", defines.join("\n"))
}

/// Whether outputs whose stamp file says `previous` (none when there is no stamp or it cannot
/// be read) were compiled with `defines`; when not, every replacement is compiled again.
pub fn same(defines: &[&str], previous: Option<&str>) -> bool {
    previous == Some(stamp(defines).as_str())
}
