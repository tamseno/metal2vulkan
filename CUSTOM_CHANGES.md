# Custom Changes (`tamseno/metal2vulkan` — `v0.2-beta`)

This repository is a community performance, compatibility, and stability fork of [`steelbrain/metal2vulkan`](https://github.com/steelbrain/metal2vulkan) (rebased cleanly onto upstream commit `f14f23b8d`, `SEMANTICS_VERSION = 2652 -> 2653`), licensed under the same dual license as upstream: **`GPL-2.0-or-later OR LGPL-3.0-or-later`**. All upstream design credit and copyright belong to the `metal2vulkan` authors (`steelbrain` and contributors).

This fork is paired with [`tamseno/reims-vgpu`](https://github.com/tamseno/reims-vgpu) (`v0.2-beta`).

---

## Summary of Optimizations & Compatibility Improvements

### 1. Dynamic Color Blend via `VK_EXT_extended_dynamic_state3`
- Enables the three `VK_EXT_extended_dynamic_state3` color-blend dynamic states (`extendedDynamicState3ColorBlendEnable`, `extendedDynamicState3ColorBlendEquation`, `extendedDynamicState3ColorWriteMask`) when supported by the host GPU/driver.
- Strips per-attachment color-blend equations, write masks, and blend-enable bits out of `BackLibraryKey` for dynamic-rendering pipelines, coalescing blend-variant pipeline compiles into shared GPU fragment-output libraries while preserving strict static fallback for `VkRenderPass`, indirect command buffers, zero-color passes, `logicOp`, and dual-source (`SRC1_*`) blending.
- Fixed `FrontLibraryKey::device_lines` / `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT` agreement for `POINT_LIST + Polygon::Edges` (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`).

### 2. Device-Wide 2-Part Graphics Pipeline Library (GPL) & Shader Module Pooling
- Pools pre-rasterization (`FrontLibraryKey`) and fragment-output (`BackLibraryKey`) Vulkan pipeline libraries and `VkShaderModule` handles across `RenderPipeline` instances on the device with bounded caps and clean unpooled fallback.
- Dramatically reduces cold and warm pipeline link/compilation stalls on macOS Metal/CoreAnimation workloads (measured ~85–92% front-library hit rate and ~14–15% back-library hit rate on macOS Tahoe Liquid Glass).

### 3. Bit-Exact SPIR-V Optimization Passes (`spirv/simplify.rs`, `SEMANTICS_VERSION = 2653`)
- Pre-roll SSA variable promotion and post-roll dominator-tree GVN + immutable-load CSE (`Uniform`, `Input`, `UniformConstant`, `PushConstant`) + exact integer/boolean algebraic folding, strictly preserving IEEE-754 floating-point semantics, contraction, loop invariants, derivatives, and helper invocations.
- Zero-allocation hot-path data structures (inline `SmallU32`/`SmallVal`, stack `IdxBuf`, flat CSR `FlatAdj`, single-block fast path, sorted `PlainConstTable`) keeping heap-block overhead within strict `compile_allocations` bounds.
- Lowered `ROLL_ABOVE` (`24_576 -> 8_192`) for improved code compactness.
- Retains full structural CFG/SSA verification (`spirv::verify::verify`) in **release** builds as a runtime safety net.
- Reduces macOS Tahoe's largest Liquid Glass ubershader SPIR-V payload by **~15.2%** (`589.9 KB -> 500.1 KB`), with all `golden_hashes.tsv` tables blessed for `2653`.

### 4. Advisory Compute Variant Pre-Warming (`observed-variants-v1.bin`)
- Records observed compute dispatch specialization shapes into a checksummed, version-tagged advisory cache file (`observed-variants-v1.bin`) and pre-warms matching compute variants asynchronously on subsequent launches, eliminating first-use compute dispatch hitches. Composes cleanly with upstream's `read_ahead.rs` cache-directory prefetching.

### 5. Vulkan Memory Pool, Barrier Elision & Feedback-Loop Tracking
- **Hardware-scaled `Private` slabs + best-fit idle reuse + `VK_EXT_memory_priority`**: Scales pooled `Private` block units conservatively by VRAM/unified-memory class (`16 MiB` for iGPUs and `< 6 GiB` dGPUs, `32 MiB` for `6–9 GiB` dGPUs, `64 MiB` for `>= 10 GiB` dGPUs, clamped to `max_block_len`), reuses idle long allocations within `<= 25%` slack while preserving upstream's `Sides` color-vs-depth/stencil memory segregation, and chains `VkMemoryPriorityAllocateInfoEXT` when supported.
- **Active-submit yield (`SubmitCalls::free`)**: Yields deferred memory frees while a live queue submission is entering `vkQueueSubmit2`.
- **`INLINE_HOMES` homing fast path + single-band `ZeroSkip`**: Uses a zero-allocation stack path for pure layout transitions and skips redundant initial GPU zero-clears on full single-subresource single-band overwrites (composing cleanly with upstream's `replaces.rs` batched `replaceRegion` barriers).
- **2-tier hybrid `FeedbackDirty` tracking**: Tracks dirty feedback-loop regions using scissor-exact bounds clamped to the render pass area (stack array up to 16 rects, transitioning cleanly to a `16x8` `u128` tile bitmask) for wide-line/large-point correctness and ~76.5% fewer in-pass feedback barriers.
- **Stack fast paths** in `capture.rs` and `tiled.rs`.

### 6. Low-RAM Host Adaptation (`StageEntries::for_memory`)
- Scales decoded AIR/stage-entry cache budgets automatically from Vulkan heap memory estimates (zero OS-specific FFI):
  - `<= 8 GiB` host RAM: `128 / 64` entries (`64 / 32 MiB`, `96 MiB` total ceiling)
  - `<= 16 GiB` or unknown: `256 / 128` entries (`128 / 64 MiB`, `192 MiB` total ceiling)
  - `> 16 GiB`: `512 / 256` entries (`256 / 128 MiB`, `384 MiB` total ceiling)

---

## Runtime Environment Kill-Switches

All optimizations degrade cleanly on hardware without the corresponding Vulkan extension and can also be disabled individually at runtime (accepts `1`, `true`, `on`, or `yes`, case-insensitive; cached once via `OnceLock`):

| Environment Variable | Default | Effect When Enabled (`=1`) |
|---|---|---|
| `METAL2VULKAN_DISABLE_EDS3` | unset (EDS3 enabled if supported) | Disables `VK_EXT_extended_dynamic_state3` dynamic color blend at device creation and falls back to static 2-part GPL. |
| `METAL2VULKAN_DISABLE_GPL_POOL` | unset (GPL pool enabled if supported) | Disables device-wide 2-part GPL pooling and falls back to per-pipeline libraries. |
| `METAL2VULKAN_DISABLE_SPIRV_SIMPLIFY` | unset (SPIR-V simplify enabled) | Skips `spirv/simplify.rs` optimization passes and mixes a distinct tag into translation cache keys so disk caches never collide. |

---

## Hardware & OS Compatibility Matrix (`v0.2-beta`)

| Target | Status | Notes |
|---|---|---|
| **Windows 11 x64 + NVIDIA RTX 5080 (Blackwell, Vulkan 1.4)** | **Verified on live hardware** | Full `metal2vulkan` unit suite + live `--cfg m2v_gpu` suite + macOS Tahoe 4K visual QA passing. |
| **Linux x86_64 (Mesa RADV / ANV / NVIDIA)** | **CI compile & test verified** | Fast PR CI (`ci.yml`, ~3–5 min) + nightly 4-way sharded full suite (`ci-full.yml`). |
| **Windows 10/11 + AMD Radeon / Intel Arc / iGPUs (2–24 GB VRAM)** | **Unit-tested scaling & fallbacks (`v0.2-beta`)** | All extensions (`EDS3`, `GPL`, `memory_priority`) are optional with clean fallbacks; slab & idle-retention scaling is unit-tested across 2–24 GB dGPUs and 4–32 GB iGPUs. |
| **macOS hosts** | **Source-compatible** | No Windows-only assumptions in `metal2vulkan` or `metal2vulkan-runtime`. |
