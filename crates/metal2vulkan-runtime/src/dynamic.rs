//! The dynamic state a command buffer holds: what its render encoders' draws last recorded
//! (`crate::render_encoder`). A `VkCommandBuffer` keeps its dynamic state from one rendering to the
//! next, and Metal gives each render encoder its defaults, so an encoder's first draw compares its
//! own state, and records what differs. What leaves the state undefined forgets it
//! ([`Dynamic::forget`]): a command buffer's begin, a secondary's begin and its execution
//! (`crate::command::Building::forget_bindings`), and the bind of a graphics pipeline of the
//! runtime's own, whose static state replaces it. Every render pipeline state's pipelines take
//! each of these states as dynamic (`crate::render`), or, a mesh state's, have no input assembly,
//! which leaves the topology as it was. The line width is the exception: only a pipeline that draws
//! lines on a device with `wideLines` takes it, and the bind of any other leaves it undefined
//! (`crate::command::LastDraw::line_width`).

use crate::depth_stencil::Tests;
use ash::vk;

/// Metal's most viewports and scissor rectangles (`setViewports:count:`), which Vulkan's
/// `maxViewports` holds on every device with `multiViewport` (Floor).
pub(crate) const MAX_VIEWPORTS: usize = 16;

/// The viewports or the scissor rectangles an encoder set, at least one and at most
/// [`MAX_VIEWPORTS`]: one in place, as most encoders set no more.
#[derive(Clone)]
pub(crate) enum Several<T> {
    One(T),
    Many(Box<[T]>),
}

impl<T: Copy> Several<T> {
    /// Those of `set`, at least one.
    pub(crate) fn of(set: Vec<T>) -> Several<T> {
        match set[..] {
            [one] => Several::One(one),
            _ => Several::Many(set.into()),
        }
    }

    /// `of` each with its place.
    pub(crate) fn map<U>(&self, of: impl Fn(usize, &T) -> U) -> Several<U> {
        match self {
            Several::One(one) => Several::One(of(0, one)),
            Several::Many(all) => {
                Several::Many((all.iter().enumerate()).map(|(at, t)| of(at, t)).collect())
            }
        }
    }
}

impl<T> std::ops::Deref for Several<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Several::One(one) => std::slice::from_ref(one),
            Several::Many(all) => all,
        }
    }
}

/// Most colour attachments tracked for `VK_EXT_extended_dynamic_state3` dynamic color-blend state:
/// Metal's 8 colour attachments plus up to 8 second-plane attachments.
pub(crate) const MAX_DYNAMIC_BLENDS: usize = crate::pass::MAX_COLOR_ATTACHMENTS * 2;

/// Each state last recorded, none where the command buffer holds none that is known.
#[derive(Default)]
pub(crate) struct Dynamic {
    viewports: [vk::Viewport; MAX_VIEWPORTS],
    viewport_count: usize,
    scissors: [vk::Rect2D; MAX_VIEWPORTS],
    scissor_count: usize,
    pub(crate) cull: Option<vk::CullModeFlags>,
    pub(crate) front: Option<vk::FrontFace>,
    pub(crate) tests: Option<Tests>,
    pub(crate) reference: Option<[u32; 2]>,
    /// The blend constants' bits, and the depth bias's.
    pub(crate) blend: Option<[u32; 4]>,
    pub(crate) bias: Option<[u32; 3]>,
    pub(crate) biased: Option<bool>,
    pub(crate) topology: Option<(vk::PrimitiveTopology, bool)>,
    /// The line width's bits, as a draw through a pipeline that takes it recorded it.
    pub(crate) line_width: Option<u32>,
    /// `VK_EXT_extended_dynamic_state3` dynamic color-blend enable mask & attachment count (`0`
    /// when unknown/forgotten).
    blend_enables_count: u8,
    blend_enables_mask: u16,
    /// `VK_EXT_extended_dynamic_state3` dynamic color-blend equations (`[src_c, dst_c, c_op,
    /// src_a, dst_a, a_op]` as `u8` raw enum values) & attachment count (`0` when forgotten).
    blend_equations_count: u8,
    blend_equations: [[u8; 6]; MAX_DYNAMIC_BLENDS],
    /// `VK_EXT_extended_dynamic_state3` dynamic color write masks & attachment count (`0` when
    /// forgotten).
    write_masks_count: u8,
    write_masks: [u8; MAX_DYNAMIC_BLENDS],
    /// For the device tests: each line width recorded, in order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) line_widths: Vec<f32>,
}

/// The width a device whose widest line is `widest` draws one of Metal's `width` at
/// (`RenderCommandEncoder::set_line_width`): the width Metal draws, a whole number of sixteenths
/// rounded down, at most 16 (`crates/metal2vulkan-conformance/probes/line_widths.m`), at most
/// `widest`, and at least 1. Metal draws one below 1, 0, a negative one and NaN among them, down to
/// 1/16 wide. Vulkan's Bresenham mode draws every width below 1 as 1, so 1 is what is asked for: on
/// an RX 7900 XTX (RADV, whose register holds eighths of a pixel) a line of 1/16 draws nothing.
pub(crate) fn line_width(width: f32, widest: f32) -> f32 {
    let asked = if width.is_nan() { 1.0 } else { width };
    ((asked * 16.0).floor() / 16.0).clamp(1.0, 16.0).min(widest)
}

/// Whether `value` needs recording where `held` is what the command buffer holds; it holds
/// `value` from now.
pub(crate) fn needed<T: Copy + PartialEq>(held: &mut Option<T>, value: T) -> bool {
    if *held == Some(value) {
        return false;
    }
    *held = Some(value);
    true
}

/// What it holds, to compare: Vulkan's structures as their words.
#[cfg(m2v_draws_checked)]
#[derive(PartialEq)]
pub(crate) struct Held {
    viewports: Vec<[u32; 6]>,
    scissors: Vec<[i64; 4]>,
    faces: (Option<vk::CullModeFlags>, Option<vk::FrontFace>),
    tests: (Option<Tests>, Option<[u32; 2]>),
    colors: (Option<[u32; 4]>, Option<[u32; 3]>, Option<bool>),
    drawn: (Option<(vk::PrimitiveTopology, bool)>, Option<u32>),
    blend_enables: (u8, u16),
    blend_equations: Vec<[u8; 6]>,
    write_masks: Vec<u8>,
}

impl Dynamic {
    #[cfg(m2v_draws_checked)]
    pub(crate) fn standing(&self) -> Held {
        let viewports = self.viewports[..self.viewport_count].iter();
        let scissors = self.scissors[..self.scissor_count].iter();
        Held {
            viewports: viewports
                .map(|v| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits))
                .collect(),
            scissors: scissors
                .map(|s| {
                    [
                        s.offset.x.into(),
                        s.offset.y.into(),
                        s.extent.width.into(),
                        s.extent.height.into(),
                    ]
                })
                .collect(),
            faces: (self.cull, self.front),
            tests: (self.tests, self.reference),
            colors: (self.blend, self.bias, self.biased),
            drawn: (self.topology, self.line_width),
            blend_enables: (self.blend_enables_count, self.blend_enables_mask),
            blend_equations: self.blend_equations[..usize::from(self.blend_equations_count)]
                .to_vec(),
            write_masks: self.write_masks[..usize::from(self.write_masks_count)].to_vec(),
        }
    }

    /// Forgets the `VK_EXT_extended_dynamic_state3` color-blend states: binding a pipeline that
    /// bakes static blend state leaves those dynamic states undefined per Vulkan.
    #[inline]
    pub(crate) fn forget_color_blend(&mut self) {
        self.blend_enables_count = 0;
        self.blend_equations_count = 0;
        self.write_masks_count = 0;
    }

    /// The command buffer holds no state that is known.
    pub(crate) fn forget(&mut self) {
        let Dynamic {
            viewports: _,
            viewport_count,
            scissors: _,
            scissor_count,
            cull,
            front,
            tests,
            reference,
            blend,
            bias,
            biased,
            topology,
            line_width,
            blend_enables_count,
            blend_enables_mask: _,
            blend_equations_count,
            blend_equations: _,
            write_masks_count,
            write_masks: _,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                line_widths: _,
        } = self;
        (*viewport_count, *scissor_count) = (0, 0);
        *cull = None;
        *front = None;
        *tests = None;
        *reference = None;
        *blend = None;
        *bias = None;
        *biased = None;
        *topology = None;
        *line_width = None;
        *blend_enables_count = 0;
        *blend_equations_count = 0;
        *write_masks_count = 0;
    }

    /// For the device tests: how many of the ten states every pipeline takes the command buffer
    /// holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held(&self) -> usize {
        let states = [
            self.viewport_count != 0,
            self.scissor_count != 0,
            self.cull.is_some(),
            self.front.is_some(),
            self.tests.is_some(),
            self.reference.is_some(),
            self.blend.is_some(),
            self.bias.is_some(),
            self.biased.is_some(),
            self.topology.is_some(),
        ];
        states.into_iter().filter(|&held| held).count()
    }

    /// Whether `viewports`, at least one, need recording, as [`needed`].
    pub(crate) fn viewports_needed(&mut self, viewports: &[vk::Viewport]) -> bool {
        let bits = |v: &vk::Viewport| {
            [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)
        };
        let held = &self.viewports[..self.viewport_count];
        if held.len() == viewports.len()
            && held.iter().zip(viewports).all(|(a, b)| bits(a) == bits(b))
        {
            return false;
        }
        self.viewport_count = viewports.len();
        self.viewports[..viewports.len()].copy_from_slice(viewports);
        true
    }

    /// Whether the line width needs recording as `width`, as [`needed`].
    pub(crate) fn line_width_needed(&mut self, width: f32) -> bool {
        let needed = needed(&mut self.line_width, width.to_bits());
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if needed {
            self.line_widths.push(width);
        }
        needed
    }

    /// Whether `scissors`, at least one, need recording, as [`needed`].
    pub(crate) fn scissors_needed(&mut self, scissors: &[vk::Rect2D]) -> bool {
        if self.scissors[..self.scissor_count] == *scissors {
            return false;
        }
        self.scissor_count = scissors.len();
        self.scissors[..scissors.len()].copy_from_slice(scissors);
        true
    }

    /// Whether dynamic color-blend enables (`count` attachments, bit `i` = attachment `i` enabled)
    /// need recording, as [`needed`].
    #[inline]
    pub(crate) fn color_blend_enables_needed(&mut self, count: usize, mask: u16) -> bool {
        let n = count as u8;
        if self.blend_enables_count == n && self.blend_enables_mask == mask {
            return false;
        }
        self.blend_enables_count = n;
        self.blend_enables_mask = mask;
        true
    }

    /// Whether dynamic color-blend equations need recording, as [`needed`].
    #[inline]
    pub(crate) fn color_blend_equations_needed(&mut self, equations: &[[u8; 6]]) -> bool {
        let count = equations.len();
        if usize::from(self.blend_equations_count) == count
            && self.blend_equations[..count] == *equations
        {
            return false;
        }
        self.blend_equations_count = count as u8;
        self.blend_equations[..count].copy_from_slice(equations);
        true
    }

    /// Whether dynamic color write masks need recording, as [`needed`].
    #[inline]
    pub(crate) fn color_write_masks_needed(&mut self, masks: &[u8]) -> bool {
        let count = masks.len();
        if usize::from(self.write_masks_count) == count && self.write_masks[..count] == *masks {
            return false;
        }
        self.write_masks_count = count as u8;
        self.write_masks[..count].copy_from_slice(masks);
        true
    }
}
