//! A blend that stores the alpha it read (alpha factors `Zero` and `One` under `Add`), with the
//! alpha bit written, is made as the same blend without the bit
//! (`crate::render::kept_alpha_unwritten`): the two store the same bits, and a driver that compiles
//! a fragment shader again for each write mask compiles it once for both.
//!
//! On a device, check both the native path and a view without EDS3. A pooled library hit must
//! link the very same fragment/output library. Dynamic pipelines must issue the requested
//! write masks on fresh command buffers. Each draw must preserve the destination alpha at
//! every pixel, and a control that replaces it must write all four channels.

use crate::render::kept_alpha_unwritten;
use ash::vk;

/// `source * SRC_ALPHA + destination` in colour, and `alpha` in alpha, every channel written.
fn state(
    (source, destination, op): (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(source)
        .dst_alpha_blend_factor(destination)
        .alpha_blend_op(op)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
}

const KEPT: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp) = (
    vk::BlendFactor::ZERO,
    vk::BlendFactor::ONE,
    vk::BlendOp::ADD,
);

#[test]
fn the_alpha_bit_goes_where_the_blend_stores_the_alpha_it_read_and_nowhere_else() {
    use vk::{BlendFactor as B, BlendOp as O, ColorComponentFlags as C, Format as F};
    // The mask's bits: red 1, green 2, blue 4 and alpha 8.
    let mask = |state, format| (kept_alpha_unwritten(state, format).color_write_mask).as_raw();
    let (colour, every) = (0b0111, 0b1111);
    for format in [
        F::R8G8B8A8_UNORM,
        F::R8G8B8A8_SRGB,
        F::B8G8R8A8_UNORM,
        F::B8G8R8A8_SRGB,
        F::A2R10G10B10_UNORM_PACK32,
        F::A2B10G10R10_UNORM_PACK32,
        F::R16G16B16A16_UNORM,
    ] {
        assert_eq!(
            mask(state(KEPT), format),
            colour,
            "format {}",
            format.as_raw()
        );
        let masked = state(KEPT).color_write_mask(C::R | C::A);
        assert_eq!(
            mask(masked, format),
            1,
            "{}, red and alpha",
            format.as_raw()
        );
    }
    // A float alpha is not clamped, and a signed one has two codes of -1.
    for format in [
        F::R16G16B16A16_SFLOAT,
        F::R32G32B32A32_SFLOAT,
        F::R8G8B8A8_SNORM,
        F::R16G16B16A16_SNORM,
    ] {
        assert_eq!(
            mask(state(KEPT), format),
            every,
            "format {}",
            format.as_raw()
        );
    }
    for (at, alpha) in [
        (B::ONE, B::ONE, O::ADD),
        (B::ZERO, B::ZERO, O::ADD),
        (B::ONE, B::ZERO, O::ADD),
        (B::ZERO, B::DST_ALPHA, O::ADD),
        (B::ZERO, B::ONE, O::SUBTRACT),
        (B::ZERO, B::ONE, O::REVERSE_SUBTRACT),
        (B::ZERO, B::ONE, O::MIN),
        (B::ZERO, B::ONE, O::MAX),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(mask(state(alpha), F::B8G8R8A8_UNORM), every, "blend {at}");
    }
    let off = state(KEPT).blend_enable(false);
    assert_eq!(mask(off, F::B8G8R8A8_UNORM), every, "blending off");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::{each_device, each_device_with, ran};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, read, state, target, Buffers, SIDE,
    };
    use crate::{
        ClearColor, Device, DeviceOptions, LoadAction, PixelFormat, PrimitiveType,
        RenderPipelineState, TextureUsage,
    };
    use metal2vulkan::metal::{
        BlendFactor, BlendOperation, ColorWriteMask, PrimitiveTopologyClass,
    };

    #[test]
    fn every_device_compiles_one_fragment_shader_for_a_kept_alpha_written_or_not() {
        let library = examples();
        let run = |name: &str, device: &Device| {
            let mut kept = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
            let color = kept.color_attachments[0].as_mut().expect("the attachment");
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::SourceAlpha;
            color.destination_rgb_blend_factor = BlendFactor::One;
            color.source_alpha_blend_factor = BlendFactor::Zero;
            color.destination_alpha_blend_factor = BlendFactor::One;
            color.alpha_blend_operation = BlendOperation::Add;
            color.write_mask = ColorWriteMask::ALL;
            let mut masked = kept.clone();
            let color = masked.color_attachments[0]
                .as_mut()
                .expect("the attachment");
            color.write_mask = ColorWriteMask::RED
                .union(ColorWriteMask::GREEN)
                .union(ColorWriteMask::BLUE);
            // Another content whose libraries are the first's: whether the driver's cache answers
            // a library made again.
            let mut again = masked.clone();
            again.input_primitive_topology = PrimitiveTopologyClass::Triangle;

            let counters = device.counters();
            let caps = &device.core().capabilities;
            let dynamic = caps.feedback_loop && caps.dynamic_color_blend;
            let pooled = caps.feedback_loop
                && caps.pipeline_libraries
                && !metal2vulkan::env_vars::disable_gpl_pool();
            // Only the initial form is built at finish. The other form waits for its first draw.
            let libraries = caps.pipeline_libraries;
            let mut first_back = None;
            let mut make = |index, desc: &crate::RenderPipelineDescriptor| {
                let before = counters.metrics();
                let pipeline = state(name, device, desc);
                pipeline.finish_pipeline().expect("finish the pipeline");
                let after = counters.metrics();
                let passes = lock(&pipeline.inner.compiled.passes);
                let masks: Vec<_> = passes
                    .iter()
                    .filter(|call| !call.linked)
                    .map(|call| call.masks)
                    .collect();
                let backs: Vec<_> = passes.iter().filter_map(|call| call.linked_back).collect();
                assert_eq!(backs.len(), usize::from(libraries));
                let reuse = pooled && index != 0;
                let creates = if reuse {
                    0
                } else if libraries {
                    2
                } else {
                    1
                };
                assert_eq!(masks, vec![0b0111; creates], "{name}: masks of {index}");
                if pooled {
                    // A link of the pooled Back has no create info of its own. Require the
                    // exact handle and a pool hit, including when blending is static.
                    assert_eq!(backs.len(), 1);
                    assert_ne!(backs[0], ash::vk::Pipeline::null());
                    assert_eq!(*first_back.get_or_insert(backs[0]), backs[0]);
                    assert_eq!(
                        after.back_libraries_made - before.back_libraries_made,
                        u64::from(!reuse)
                    );
                    assert_eq!(
                        after.back_libraries_found - before.back_libraries_found,
                        u64::from(reuse)
                    );
                }
                drop(passes);
                (
                    pipeline,
                    after.pipeline_cache_misses - before.pipeline_cache_misses,
                )
            };
            let (first, _) = make(0, &masked);
            let (second, answered) = make(1, &again);
            let (third, compiled) = make(2, &kept);
            println!(
                "kept_alpha: {name}: cache misses of the same libraries again {answered}, of the \
                 kept alpha written {compiled}"
            );
            assert_eq!(
                compiled, answered,
                "{name}: a compile for the kept alpha written"
            );

            // One new command buffer per state forces a first write-mask command on EDS3.
            // White over black writes all RGB channels. The original non-opaque alpha must
            // survive at every pixel, even when the descriptor requested an alpha write.
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            let whole = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(device, &floats(&whole));
            let white = buffers.of(device, &floats(&[1.0_f32; 12]));
            let render = |pipeline: &RenderPipelineState, alpha: u8, mask: u32, stored: u8| {
                let observed = pipeline
                    .inner
                    .compiled
                    .observed_write_masks
                    .get_or_init(Default::default);
                let texture = target(device, PixelFormat::BGRA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&texture, None);
                rp.color_attachments[0].load_action = LoadAction::Clear;
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: f64::from(alpha) / 255.0,
                };
                let cb = queue.command_buffer().expect("command buffer");
                let mut enc = cb.render_command_encoder(&rp).expect("render encoder");
                enc.set_vertex_buffer(Some(&positions), 0, 0)
                    .expect("positions");
                enc.set_vertex_buffer(Some(&white), 0, 1).expect("white");
                enc.set_render_pipeline_state(pipeline).expect("pipeline");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                let commands = std::mem::take(&mut *lock(observed));
                let expected = if dynamic { vec![vec![mask]] } else { vec![] };
                assert_eq!(
                    commands, expected,
                    "{name}: recorded masks for alpha {alpha}"
                );
                assert_eq!(
                    read(&texture, 4),
                    [255, 255, 255, stored].repeat((SIDE * SIDE) as usize),
                    "{name}: BGRA8 pixels for original alpha {alpha}"
                );
            };
            render(&first, 53, 0b0111, 53);
            render(&second, 119, 0b0111, 119);
            render(&third, 171, 0b0111, 171);
            // Negative control: a real alpha replacement must emit RGBA and store opaque alpha.
            let mut replace = kept;
            let alpha = replace.color_attachments[0]
                .as_mut()
                .expect("the attachment");
            alpha.source_alpha_blend_factor = BlendFactor::One;
            alpha.destination_alpha_blend_factor = BlendFactor::Zero;
            render(&state(name, device, &replace), 53, 0b1111, 255);
        };
        each_device(|name, _, device| run(name, &device));
        each_device_with(
            || DeviceOptions {
                without: crate::floor::DYNAMIC_COLOR_BLEND_EXTENSIONS,
                ..DeviceOptions::default()
            },
            |name, _, device| {
                assert!(!device.core().capabilities.dynamic_color_blend);
                run(name, &device);
            },
        );
    }
}
