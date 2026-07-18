//! Probes real GPU post-transform vertex cache behavior by counting vertex
//! shader invocations with pipeline-statistics queries, using wgpu so it runs
//! portably across Vulkan, DX12, and Metal.
//!
//! Three modes, selected by the arguments:
//! - no arguments: sweeps assumed cache sizes 3..=200 and prints, per size,
//!   the transform rate of prefetch-strip, plain-strip, FIFO-optimized, and
//!   LRU-optimized grids, exposing the hardware's effective cache size.
//! - `-- <ranges...>`: draws an explicit index sequence (`5`, `0-15`, `7*3`
//!   repeats, `8x4` strip grids) and reports which of its indices were
//!   actually transformed and which came from the cache.
//! - `<meshes.obj...> [--stat]`: measures the average transformed vertex
//!   ratio of OBJ meshes, raw and after the library's optimizers.
//!
//! Hardware observations have no oracle; results are only as trustworthy as
//! the driver's invocation counters.

use meshopt_tools::vcachetester::run;

fn main() {
    run();
}
