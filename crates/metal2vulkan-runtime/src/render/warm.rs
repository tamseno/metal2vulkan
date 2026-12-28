//! Bounded replay of render descriptions on the cache thread. These hints name
//! existing, checked stage records. They never contain code, raw handles or
//! memory addresses. They can only populate the regular two-part library pool.
//! A real foreground make must still match its entire BackLibraryKey.

use super::{
    gpl_pool_allowed, loaded, lock, refuse, Chroma, Core, Error, Gauge, Hash256, MadeFor, Part,
    RenderCompiled, RenderPipelineDescriptor, StageSource,
};
use crate::cache::{checksum, write_whole};
use metal2vulkan::cache::{ARTIFACT_FORMAT_VERSION, SEMANTICS_VERSION};
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, PixelFormat, PrimitiveTopologyClass, VertexFormat,
    VertexStepFunction,
};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const LIMIT: usize = 384;
const MAX_ROW: usize = 1024;
const MAGIC: &[u8; 8] = b"M2VBACK1";
const FILE: &str = "back-recipes-v1.bin";
const BUDGET: Duration = Duration::from_millis(450);

/// Observations of this device only. Limit the number of distinct descriptors
/// kept even when a client generates an unbounded stream of new shaders.
#[derive(Default)]
pub(crate) struct Book {
    seen: Mutex<Seen>,
}

#[derive(Default)]
struct Seen {
    rows: HashMap<(Hash256, bool), (u64, usize, Vec<u8>)>,
    dirty: bool,
}

pub(super) fn supported(core: &Core) -> bool {
    !metal2vulkan::env_vars::disable_warm_backs()
        && core.capabilities.feedback_loop
        && core.capabilities.pipeline_libraries
        && gpl_pool_allowed(metal2vulkan::env_vars::disable_gpl_pool())
}

fn push(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn word(data: &mut &[u8]) -> Option<u32> {
    let (first, rest) = data.split_first_chunk::<4>()?;
    *data = rest;
    Some(u32::from_le_bytes(*first))
}

fn flag(data: &mut &[u8]) -> Option<bool> {
    match word(data)? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

fn format(data: &mut &[u8]) -> Option<Option<PixelFormat>> {
    match word(data)? {
        0 => Some(None),
        raw => Some(Some(PixelFormat::try_from(raw).ok()?)),
    }
}

/// Only retain descriptions we can exactly reconstruct from their lowered stages.
fn encode(key: Hash256, extended: bool, d: &RenderPipelineDescriptor) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(152);
    out.extend_from_slice(&key);
    push(&mut out, extended.into());
    push(&mut out, d.raster_sample_count);
    push(&mut out, d.alpha_to_coverage.into());
    push(&mut out, d.alpha_to_one.into());
    push(&mut out, d.input_primitive_topology.into());
    push(&mut out, d.support_indirect_command_buffers.into());
    push(&mut out, d.depth_format.map_or(0, u32::from));
    push(&mut out, d.stencil_format.map_or(0, u32::from));
    for color in d.color_attachments {
        push(&mut out, color.map_or(0, |c| c.pixel_format.into()));
        if let Some(c) = color {
            for v in [
                u32::from(c.blending_enabled),
                c.source_rgb_blend_factor.into(),
                c.destination_rgb_blend_factor.into(),
                c.rgb_blend_operation.into(),
                c.source_alpha_blend_factor.into(),
                c.destination_alpha_blend_factor.into(),
                c.alpha_blend_operation.into(),
                c.write_mask.as_raw(),
            ] {
                push(&mut out, v);
            }
        }
    }
    push(&mut out, d.vertex_descriptor.is_some().into());
    if let Some(v) = d.vertex_descriptor.as_ref() {
        if v.layouts.len() > 8 || v.attributes.len() > 16 {
            return None;
        }
        push(&mut out, v.layouts.len() as u32);
        for (&i, l) in &v.layouts {
            for n in [
                i,
                l.stride.unwrap_or(u32::MAX),
                l.step_function.into(),
                l.step_rate,
            ] {
                push(&mut out, n);
            }
        }
        push(&mut out, v.attributes.len() as u32);
        for (&i, a) in &v.attributes {
            for n in [i, a.format.into(), a.offset, a.buffer_index] {
                push(&mut out, n);
            }
        }
    }
    let fragment = d.fragment.clone()?;
    let rebuilt = description(out.get(36..)?, d.vertex.clone(), fragment)?;
    (rebuilt == *d && out.len() <= MAX_ROW).then_some(out)
}

fn description(
    mut data: &[u8],
    vertex: StageSource,
    fragment: StageSource,
) -> Option<RenderPipelineDescriptor> {
    let mut d = RenderPipelineDescriptor::new(vertex);
    d.fragment = Some(fragment);
    d.raster_sample_count = word(&mut data)?;
    if !matches!(d.raster_sample_count, 1 | 2 | 4 | 8) {
        return None;
    }
    d.alpha_to_coverage = flag(&mut data)?;
    d.alpha_to_one = flag(&mut data)?;
    d.input_primitive_topology = PrimitiveTopologyClass::try_from(word(&mut data)?).ok()?;
    d.support_indirect_command_buffers = flag(&mut data)?;
    d.depth_format = format(&mut data)?;
    d.stencil_format = format(&mut data)?;
    for color in &mut d.color_attachments {
        let Some(pixel) = format(&mut data)? else {
            continue;
        };
        let mut c = ColorAttachmentDescriptor::new(pixel);
        c.blending_enabled = flag(&mut data)?;
        c.source_rgb_blend_factor = BlendFactor::try_from(word(&mut data)?).ok()?;
        c.destination_rgb_blend_factor = BlendFactor::try_from(word(&mut data)?).ok()?;
        c.rgb_blend_operation = BlendOperation::try_from(word(&mut data)?).ok()?;
        c.source_alpha_blend_factor = BlendFactor::try_from(word(&mut data)?).ok()?;
        c.destination_alpha_blend_factor = BlendFactor::try_from(word(&mut data)?).ok()?;
        c.alpha_blend_operation = BlendOperation::try_from(word(&mut data)?).ok()?;
        c.write_mask = ColorWriteMask::try_from(word(&mut data)?).ok()?;
        *color = Some(c);
    }
    if flag(&mut data)? {
        let mut v = VertexDescriptor::new();
        let len = word(&mut data)?;
        if len > 8 {
            return None;
        }
        for _ in 0..len {
            let i = word(&mut data)?;
            let stride = word(&mut data)?;
            let mut l = VertexBufferLayoutDescriptor::new((stride != u32::MAX).then_some(stride));
            l.step_function = VertexStepFunction::try_from(word(&mut data)?).ok()?;
            l.step_rate = word(&mut data)?;
            if i >= 31 || v.layouts.insert(i, l).is_some() {
                return None;
            }
        }
        let len = word(&mut data)?;
        if len > 16 {
            return None;
        }
        for _ in 0..len {
            let i = word(&mut data)?;
            let fmt = VertexFormat::try_from(word(&mut data)?).ok()?;
            let a = VertexAttributeDescriptor::new(fmt, word(&mut data)?, word(&mut data)?);
            if i >= 31 || a.buffer_index >= 31 || v.attributes.insert(i, a).is_some() {
                return None;
            }
        }
        d.vertex_descriptor = Some(v);
    }
    data.is_empty().then_some(d)
}

impl Book {
    /// Keep expensive contents first, preserving first-use order on a tie.
    pub(super) fn remember(
        &self,
        key: Hash256,
        extended: bool,
        d: &RenderPipelineDescriptor,
        cost: u64,
    ) {
        let Some(row) = encode(key, extended, d) else {
            return;
        };
        let mut seen = lock(&self.seen);
        let n = seen.rows.len();
        if n >= LIMIT * 2 || seen.rows.contains_key(&(key, extended)) {
            return;
        }
        seen.rows.insert((key, extended), (cost, n, row));
        seen.dirty = true;
    }

    pub(crate) fn write(&self, dir: &Path) {
        let bytes = {
            let mut seen = lock(&self.seen);
            if !seen.dirty {
                return;
            }
            seen.dirty = false;
            let mut rows: Vec<_> = seen.rows.values().collect();
            rows.sort_unstable_by_key(|(cost, index, _)| (std::cmp::Reverse(*cost), *index));
            pack(rows.iter().take(LIMIT).map(|(_, _, row)| row.as_slice()))
        };
        if write_whole(&dir.join(FILE), &[&bytes]).is_err() {
            lock(&self.seen).dirty = true;
        }
    }
}

fn pack<'a>(rows: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    push(&mut bytes, SEMANTICS_VERSION);
    push(&mut bytes, ARTIFACT_FORMAT_VERSION);
    for row in rows {
        push(&mut bytes, row.len() as u32);
        bytes.extend_from_slice(row);
    }
    bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
    bytes
}

fn unpack(bytes: &[u8]) -> Option<VecDeque<Vec<u8>>> {
    let (mut data, hash) = bytes.split_last_chunk::<8>()?;
    if u64::from_le_bytes(*hash) != checksum(data) {
        return None;
    }
    data = data.strip_prefix(MAGIC)?;
    if word(&mut data)? != SEMANTICS_VERSION || word(&mut data)? != ARTIFACT_FORMAT_VERSION {
        return None;
    }
    let mut rows = VecDeque::new();
    while !data.is_empty() {
        let n = usize::try_from(word(&mut data)?).ok()?;
        if rows.len() == LIMIT || !(36..=MAX_ROW).contains(&n) {
            return None;
        }
        let (row, rest) = data.split_at_checked(n)?;
        rows.push_back(row.to_vec());
        data = rest;
    }
    Some(rows)
}

#[derive(Default)]
pub(crate) struct Warm {
    rows: VecDeque<Vec<u8>>,
    spent: Duration,
}

impl Warm {
    pub(crate) fn load(core: &Core, dir: Option<&Path>) -> Self {
        let Some(dir) = dir.filter(|_| supported(core)) else {
            return Self::default();
        };
        let path = dir.join(FILE);
        let data = crate::cache::read_fitting(&path, |n| n <= (24 + LIMIT * (MAX_ROW + 4)) as u64);
        let rows = data
            .ok()
            .flatten()
            .and_then(|bytes| unpack(&bytes))
            .unwrap_or_default();
        Self {
            rows,
            spent: Duration::ZERO,
        }
    }

    pub(crate) fn pending(&self) -> bool {
        !self.rows.is_empty() && self.spent < BUDGET
    }

    pub(crate) fn one(&mut self, core: &Arc<Core>) {
        if core.work.lock().closed() {
            self.rows.clear();
            return;
        }
        if let Some(row) = self.rows.pop_front() {
            let then = Instant::now();
            let _ = prepare(core, &row);
            self.spent += then.elapsed();
        }
    }
}

/// Only the device-wide pool can keep this result. The foreground path still
/// performs its descriptor validation, state construction and exact-key lookup.
fn prepare(core: &Arc<Core>, row: &[u8]) -> Option<bool> {
    let (key, mut rest) = row.split_first_chunk::<32>()?;
    let extended = flag(&mut rest)?;
    let stages = core.caches.record(key, extended)?;
    if stages.bare.is_some() {
        return None;
    }
    let vertex = StageSource::Compiled(loaded(core, &stages.vertex?)?);
    let fragment = StageSource::Compiled(loaded(core, &stages.fragment?)?);
    let d = description(rest, vertex, fragment)?;
    refuse(&d).ok()?;
    let content = MadeFor::of(Chroma::own(extended));
    // A feedback-loop device never needs the separate no-input form.
    let compiled = RenderCompiled::of(core, &d, content, || Err(Error::Quiesced)).ok()?;
    let key = compiled.back_key(false, true, false)?;
    let cell = core.graphics_libraries.back(key)?;
    let part = Part::Back {
        words: false,
        inputs: true,
        positions: false,
    };
    let made = cell.make_ahead(|| compiled.library(part)).ok()?.is_some();
    if made {
        core.counters.rise(Gauge::Libraries);
        core.graphics_libraries.note_counted();
    }
    Some(made)
}

#[test]
fn hints_are_bounded_versioned_and_checked_before_use() {
    let row = [77; 152];
    let bytes = pack(std::iter::once(row.as_slice()));
    assert_eq!(unpack(&bytes).unwrap().pop_front().unwrap(), row);
    let mut bad = bytes.clone();
    bad[30] ^= 1;
    assert!(unpack(&bad).is_none());
    assert!(unpack(&bytes[1..]).is_none());
    let huge = [0; MAX_ROW + 1];
    assert!(unpack(&pack(std::iter::once(huge.as_slice()))).is_none());
    assert!(unpack(&pack(std::iter::repeat_n(row.as_slice(), LIMIT + 1))).is_none());
}
