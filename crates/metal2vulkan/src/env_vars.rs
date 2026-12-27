//! The operational `METAL2VULKAN_*` variables: a typed accessor of each, and the text the
//! `metal2vulkan` binary's `--help` lists them by ([`HELP`]). Paths retain their raw `OsString`.
//! Accessors read the environment when called. No variable here changes what the library compiles.
//!
//! The test suites read variables of their own, `METAL2VULKAN_TEST_*`, which change nothing the
//! library or the binary does and are not in [`HELP`]. One sets a mode a reader of a run's
//! output must see: `METAL2VULKAN_TEST_UNVALIDATED=1` runs `metal2vulkan-runtime`'s device tests
//! without the Khronos validation layer, on a machine that has none, and each test process says so
//! on its standard error (docs/VALIDATION.md).

use std::ffi::{OsStr, OsString};
use std::sync::OnceLock;

/// The variables, as `--help` lists them.
pub const HELP: &str = "\
environment variables:\n\
\x20 METAL2VULKAN_REPRO_DIR               base directory for FALLBACK repro bundles: the input, the \
device file, the request's options and descriptor files, repro.sh and failure.txt, in a \
directory named by its content, which replays the failure with this binary; the binary writes \
one for each failure after it read its inputs [default: $TMPDIR/metal2vulkan-repros]\n\
\x20 METAL2VULKAN_<TOOL>                  absolute per-tool override (for example \
METAL2VULKAN_LLVM_AS or METAL2VULKAN_SPIRV_VAL) [default: PATH search]\n\
\x20 METAL2VULKAN_DISABLE_EDS3            set to 1/true/on/yes to disable \
VK_EXT_extended_dynamic_state3 dynamic color blend (falls back to static 2-part GPL) [default: 0]\n\
\x20 METAL2VULKAN_DISABLE_GPL_POOL        set to 1/true/on/yes to disable device-wide 2-part GPL \
library pooling (falls back to per-content libraries) [default: 0]\n\
\x20 METAL2VULKAN_DISABLE_SPIRV_SIMPLIFY  set to 1/true/on/yes to skip SPIR-V IR simplification \
passes (uses isolated cache keys so disk caches are never poisoned) [default: 0]\n";

/// The base directory for the binary's FALLBACK repro bundles, as set; the binary writes
/// under `$TMPDIR/metal2vulkan-repros` where unset. It writes files, and changes no translation
/// and no answer.
pub fn repro_dir() -> Option<OsString> {
    std::env::var_os("METAL2VULKAN_REPRO_DIR")
}

/// Optional path override for an external tool `cmd` (`llvm-as`, `spirv-val`, …), read from
/// `METAL2VULKAN_<CMD>` (uppercased, `-`→`_`). A dynamic family — one var per tool the binary or
/// the crate's test support runs — documented in [`HELP`] as a single `METAL2VULKAN_<TOOL>`
/// row rather than one for each tool. Absent → the binary searches `PATH`, and the test
/// support searches the known LLVM install directories, then `PATH`.
pub fn tool_path_override(cmd: &str) -> Option<OsString> {
    std::env::var_os(format!(
        "METAL2VULKAN_{}",
        cmd.replace('-', "_").to_ascii_uppercase()
    ))
}

/// Parses an environment-variable boolean switch: accepts ASCII case-insensitive `"1"`, `"true"`,
/// `"on"`, and `"yes"` (ignoring surrounding ASCII whitespace). Any other value (including unset,
/// `"0"`, `"false"`, `"off"`, `"no"`, or non-UTF-8) returns `false`.
pub(crate) fn parse_bool_flag(raw: Option<&OsStr>) -> bool {
    let Some(text) = raw.and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Reads a `METAL2VULKAN_<SUFFIX>` boolean kill-switch once.
fn read_bool_flag(suffix: &str) -> bool {
    let raw =
        std::env::var_os(format!(
            "METAL2VULKAN_{suffix}"
        ));
    parse_bool_flag(raw.as_deref())
}

/// Runtime kill-switch `METAL2VULKAN_DISABLE_EDS3`: when set to `1`/`true`/`on`/`yes`, disables
/// `VK_EXT_extended_dynamic_state3` dynamic color blend and falls back cleanly to static 2-part
/// graphics pipeline libraries. Cached once per process via [`OnceLock`].
#[inline]
pub fn disable_eds3() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| read_bool_flag("DISABLE_EDS3"))
}

/// Runtime kill-switch `METAL2VULKAN_DISABLE_GPL_POOL`: when set to `1`/`true`/`on`/`yes`,
/// disables device-wide 2-part graphics pipeline library pooling and falls back cleanly to
/// per-content libraries. Cached once per process via [`OnceLock`].
#[inline]
pub fn disable_gpl_pool() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| read_bool_flag("DISABLE_GPL_POOL"))
}

/// Runtime kill-switch `METAL2VULKAN_DISABLE_SPIRV_SIMPLIFY`: when set to `1`/`true`/`on`/`yes`,
/// skips `spirv::simplify` passes and mixes a distinct tag into every compile key so toggled runs
/// never collide with or poison simplified SPIR-V artifacts on disk. Cached once per process via
/// [`OnceLock`].
#[inline]
pub fn disable_spirv_simplify() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| read_bool_flag("DISABLE_SPIRV_SIMPLIFY"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_flag_accepts_truthy_tokens_and_rejects_falsy_or_unset() {
        for truthy in ["1", "true", "TRUE", "True", "on", "ON", "yes", "YES", " 1 ", "\ttrue\n"] {
            assert!(
                parse_bool_flag(Some(OsStr::new(truthy))),
                "expected truthy for {truthy:?}"
            );
        }
        assert!(!parse_bool_flag(None));
        for falsy in ["", " ", "0", "false", "FALSE", "off", "OFF", "no", "NO", "2", "enable"] {
            assert!(
                !parse_bool_flag(Some(OsStr::new(falsy))),
                "expected falsy for {falsy:?}"
            );
        }
    }

    #[test]
    fn runtime_kill_switches_default_enabled_and_documented_in_help() {
        assert!(!disable_eds3());
        assert!(!disable_gpl_pool());
        assert!(!disable_spirv_simplify());
        assert!(HELP.contains("METAL2VULKAN_DISABLE_EDS3"));
        assert!(HELP.contains("METAL2VULKAN_DISABLE_GPL_POOL"));
        assert!(HELP.contains("METAL2VULKAN_DISABLE_SPIRV_SIMPLIFY"));
    }
}
