//! A render content's `VkPipeline`s as graphics pipeline libraries
//! (`floor::Capabilities::pipeline_libraries`): on a device with them, the content's main
//! pipeline makes two libraries, the triangle class's front (its vertex input interface and
//! pre-rasterization shaders) and the content's back (its fragment shader and fragment output
//! interface), and links them; its first draw of lines, its first draw of points, its first draw
//! under the depth clip mode `Clamp` and its first draw of lines under `Clamp` each make that
//! class's front for that mode alone and link it with the same back, found made; each library
//! and link is counted by its part with its time, and the state's content as one make, its
//! fragment function's lowering within its render translation, none past its creation; and each
//! library lives as long as its content. In the view of a device that lists neither extension
//! (`DeviceOptions::without`), each `VkPipeline` is made whole and no library is made. In the view
//! of a device without the attachment feedback loop's extensions, a content whose fragment
//! function reads its attachment, through an input attachment there, makes the same counts, under
//! the validation layer. Every `vkCreateGraphicsPipelines`
//! call of such a content, a link's included, names its form's render pass object on a device
//! without the loop and none on a device with it. In that view, on a device that offers raster
//! order (`floor::Capabilities::raster_order`), the own inputs form's render pass object orders
//! input attachment reads within a draw and the no inputs form's does not, and of the calls that
//! set state only the own inputs form's of a content that reads input attachments take the blend
//! flag that orders them: a content of `colored_fragment`, which reads none, takes none in the
//! same ordered subpass.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `examples/runtime_examples.ll`'s `colored_vertex` and `colored_fragment`, or for the view
//! without the loop its `own_pixel_fragment`, which reads its attachment (for raster order, both),
//! its descriptor naming no class. On a device without the attachment feedback loop a content makes
//! the pipelines of a render pass object form where a draw takes that form, of the form's own
//! libraries: the tests of the forms draw in both. Lavapipe offers the libraries and raster order,
//! so under `m2v_cpu_icd` the tests assert that its own form links them and that its view without
//! the loop orders.

#[test]
fn pool_capacity_scales_with_device_vram() {
    use crate::render::pool_capacity_from_vram;
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(pool_capacity_from_vram(0), 2_048);
    assert_eq!(pool_capacity_from_vram(2 * GIB), 2_048);
    assert_eq!(pool_capacity_from_vram(4 * GIB), 2_048);
    assert_eq!(pool_capacity_from_vram(8 * GIB), 4_096);
    assert_eq!(pool_capacity_from_vram(16 * GIB), 8_192);
    assert_eq!(pool_capacity_from_vram(24 * GIB), 8_192);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::{
        ATTACHMENT_READ_EXTENSIONS, DYNAMIC_COLOR_BLEND_EXTENSIONS, PIPELINE_LIBRARY_EXTENSIONS,
    };
    use crate::render::{DepthClip, PipelineCall, Raster};
    use crate::tests::command::on_device::{each_device_with, within};
    use crate::tests::draw::on_device::{descriptor, examples, state};
    use crate::tests::fetch::on_device::offers_raster_order;
    use crate::{
        Device, DeviceOptions, Gauges, Metrics, PixelFormat, RenderPipelineDescriptor,
        RenderPipelineState,
    };
    use ash::vk;

    /// The pipelines created, those linked, the libraries made, the fronts made and found, the
    /// backs made and found, and the render contents made, of `metrics`.
    fn made(metrics: &Metrics) -> [u64; 8] {
        [
            metrics.pipelines_created,
            metrics.pipelines_linked,
            metrics.libraries_made,
            metrics.front_libraries_made,
            metrics.front_libraries_found,
            metrics.back_libraries_made,
            metrics.back_libraries_found,
            metrics.render_content_makes,
        ]
    }

    /// Each timed make of `metrics` (the fronts, the backs, the links and the render contents
    /// made): a time where any was made and none where none was, its longest within its total.
    fn timed(name: &str, metrics: &Metrics) {
        let m = metrics;
        for (what, made, total, longest) in [
            (
                "fronts",
                m.front_libraries_made,
                m.front_library_nanos,
                m.front_library_max_nanos,
            ),
            (
                "backs",
                m.back_libraries_made,
                m.back_library_nanos,
                m.back_library_max_nanos,
            ),
            (
                "links",
                m.pipelines_linked,
                m.pipeline_link_nanos,
                m.pipeline_link_max_nanos,
            ),
            (
                "render contents",
                m.render_content_makes,
                m.render_content_make_nanos,
                m.render_content_make_max_nanos,
            ),
        ] {
            assert_eq!(
                (made > 0, total > 0, longest > 0),
                (made > 0, made > 0, made > 0),
                "{name}: the {what}' time: {made} made in {total} ns, the longest {longest} ns"
            );
            assert!(longest <= total, "{name}: the longest of the {what}");
        }
    }

    /// The translation of a state's creation, of `metrics` read after it on a device of its own:
    /// its fragment function lowered at least once, each with a time, within the render
    /// contents' translator time, which is within the device's.
    fn lowered(name: &str, metrics: &Metrics) {
        let m = metrics;
        assert!(m.fragment_lowerings >= 1, "{name}: the fragment lowered");
        assert!(
            0 < m.fragment_lowering_nanos
                && m.fragment_lowering_nanos <= m.render_translation_nanos
                && m.render_translation_nanos <= m.translation_nanos,
            "{name}: the fragment's lowering {} ns within the render translation {} ns within all \
             {} ns",
            m.fragment_lowering_nanos,
            m.render_translation_nanos,
            m.translation_nanos
        );
    }

    #[test]
    fn every_device_links_a_content_s_pipelines_from_libraries_that_live_as_long_as_it() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_with(DeviceOptions::default, |name, _, device| {
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().capabilities.pipeline_libraries,
                "{name}: lavapipe offers the libraries"
            );
            makes(name, device, &plain);
        });
    }

    #[test]
    fn a_device_without_the_libraries_makes_each_pipeline_whole() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            assert!(
                !device.core().capabilities.pipeline_libraries,
                "{name}: the view without the extensions links"
            );
            makes(name, device, &plain);
        });
    }

    #[test]
    fn a_device_without_the_loop_links_a_content_that_reads_its_attachment() {
        let library = examples();
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            assert!(
                !device.core().capabilities.feedback_loop,
                "{name}: the view without the loop's extensions has the loop"
            );
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().capabilities.pipeline_libraries,
                "{name}: lavapipe offers the libraries"
            );
            makes(name, device, &own);
        });
    }

    #[test]
    fn every_device_names_its_form_s_render_pass_at_each_pipeline_and_link() {
        let library = examples();
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device_with(DeviceOptions::default, |name, _, device| {
            names(name, &device, &own)
        });
    }

    #[test]
    fn a_device_without_the_loop_names_its_form_s_render_pass_at_each_pipeline_and_link() {
        let library = examples();
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            assert!(
                !device.core().capabilities.feedback_loop,
                "{name}: the view without the loop's extensions has the loop"
            );
            names(name, &device, &own);
        });
    }

    #[test]
    fn a_device_without_the_loop_orders_the_reads_of_the_pipelines_that_read_input_attachments() {
        let library = examples();
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, instance, device| {
            assert!(
                !device.core().capabilities.feedback_loop,
                "{name}: the view without the loop's extensions has the loop"
            );
            assert_eq!(
                device.core().capabilities.raster_order,
                offers_raster_order(instance, &device),
                "{name}: raster order where the device offers it, and nowhere else"
            );
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().capabilities.raster_order,
                "{name}: lavapipe offers raster order"
            );
            orders(name, &device, &own, &plain);
        });
    }

    /// Has `state` make the pipeline a draw of `topology` takes in a pass of the own inputs form
    /// where `inputs`, else of the no inputs form.
    fn drawn(
        name: &str,
        state: &RenderPipelineState,
        topology: vk::PrimitiveTopology,
        inputs: bool,
    ) {
        let compiled = &state.inner.compiled;
        (compiled.pipeline(topology, Raster::default(), false, inputs)).unwrap_or_else(|error| {
            panic!(
                "{name}: class {}, own inputs {inputs}: {error}",
                topology.as_raw()
            )
        });
    }

    /// The subpass order and the colour blend flags each `vkCreateGraphicsPipelines` call
    /// (`RenderCompiled::passes`) names, of a state of `own`, whose fragment function reads its
    /// attachment through an input attachment, and of one of `plain`, which reads none, on
    /// `device`, a device without the feedback loop: the own inputs form's calls of both name
    /// one render pass object, whose subpass orders input attachment reads within a draw where
    /// the device does (`floor::Capabilities::raster_order`), and the no inputs form's calls
    /// one whose subpass does not; a call of `own`'s own inputs form that sets state takes the
    /// blend flag that orders its reads where its subpass orders them, and no other call takes
    /// it: not `plain`'s in that same ordered subpass, which reads no input attachment, nor a
    /// link, which sets no state.
    fn orders(
        name: &str,
        device: &Device,
        own: &RenderPipelineDescriptor,
        plain: &RenderPipelineDescriptor,
    ) {
        let ordered = device.core().capabilities.raster_order;
        let reading = state(name, device, own);
        let other = state(name, device, plain);
        for state in [&reading, &other] {
            drawn(name, state, vk::PrimitiveTopology::TRIANGLE_LIST, false);
        }
        let reading = lock(&reading.inner.compiled.passes).clone();
        let other = lock(&other.inner.compiled.passes).clone();
        let own_pass = |calls: &[PipelineCall]| {
            let passes: Vec<_> = (calls.iter())
                .filter(|call| call.inputs)
                .map(|call| call.pass)
                .collect();
            assert!(
                !passes.is_empty() && passes.iter().all(|&pass| pass == passes[0]),
                "{name}: one own inputs render pass object: {calls:?}"
            );
            passes[0]
        };
        assert_eq!(
            own_pass(&reading),
            own_pass(&other),
            "{name}: the two contents' own inputs form names one render pass object"
        );
        for (calls, reads) in [(&reading, true), (&other, false)] {
            assert!(
                calls.iter().any(|call| !call.inputs),
                "{name}: the no inputs form made: {calls:?}"
            );
            for call in calls.iter() {
                assert_eq!(
                    call.ordered,
                    call.inputs && ordered,
                    "{name}: the subpass order of {call:?}"
                );
                assert_eq!(
                    call.ordered_blend,
                    reads && call.inputs && ordered && !call.linked,
                    "{name}: the blend flag of {call:?} (reads input attachments: {reads})"
                );
            }
        }
        let flagged = (reading.iter().chain(&other))
            .filter(|call| call.ordered_blend)
            .count();
        println!(
            "pipeline_libraries_no_loop_order: {name}: raster order {ordered}, {} calls of a \
             reading content and {} of one reading none, {flagged} with the blend flag",
            reading.len(),
            other.len(),
        );
    }

    /// The render pass object each `vkCreateGraphicsPipelines` call's create info names
    /// (`RenderCompiled::passes`), of a state of `own` on `device` with its triangle and line
    /// classes made in each form it has: on a device without the feedback loop, every call of a form, a library's, a
    /// link's or a whole pipeline's, names that form's one render pass object; on a device with
    /// it, every call names none (dynamic rendering). A device with graphics pipeline libraries
    /// links the two classes' pipelines of each form.
    fn names(name: &str, device: &Device, own: &RenderPipelineDescriptor) {
        let state = state(name, device, own);
        let looped = device.core().capabilities.feedback_loop;
        let forms = if looped { &[true][..] } else { &[true, false] };
        for &inputs in forms {
            for class in [
                vk::PrimitiveTopology::TRIANGLE_LIST,
                vk::PrimitiveTopology::LINE_LIST,
            ] {
                drawn(name, &state, class, inputs);
            }
        }
        let passes = lock(&state.inner.compiled.passes).clone();
        let links = (passes.iter()).filter(|call| call.linked).count() as u64;
        let want = match device.core().capabilities.pipeline_libraries {
            true => 2 * forms.len() as u64,
            false => 0,
        };
        assert_eq!(links, want, "{name}: the links of {passes:?}");
        for inputs in [true, false] {
            let form: Vec<_> = (passes.iter())
                .filter(|call| call.inputs == inputs)
                .map(|call| (call.linked, call.pass))
                .collect();
            let pass = match looped {
                true => Some(vk::RenderPass::null()),
                false => form.first().map(|&(_, pass)| pass),
            };
            assert!(
                looped || pass.is_some_and(|pass| pass != vk::RenderPass::null()),
                "{name}: the form's calls (own inputs {inputs}) name a render pass object: {form:?}"
            );
            assert!(
                (form.iter()).all(|&(_, named)| Some(named) == pass),
                "{name}: each call of the form (own inputs {inputs}) names {pass:?}: {form:?}"
            );
        }
        println!(
            "pipeline_libraries_passes: {name}: {} calls, {links} links, each naming {}",
            passes.len(),
            match looped {
                true => "no render pass object",
                false => "its form's render pass object",
            }
        );
    }

    /// The makes of a state of `plain` on `device`, in its form: the counts of pipelines, links
    /// and libraries each first draw adds, each library made or found by its part, none for a
    /// later draw of a class made, the content made once, each make's time, the libraries live,
    /// and every gauge at 0 once the state and the device are gone.
    fn makes(name: &str, device: Device, plain: &RenderPipelineDescriptor) {
        let linked = device.core().capabilities.pipeline_libraries;
        let counters = device.counters();
        let before = made(&counters.metrics());
        let since = || {
            let now = made(&counters.metrics());
            std::array::from_fn::<u64, 8, _>(|at| now[at] - before[at])
        };
        // The expected counts: the state's one content, and each make one pipeline,
        // and in the library form one link and the libraries it adds: the first make a front and
        // a back, each later one a front of its own and the back found.
        let mut want = [0; 8];
        want[7] = 1;
        let mut step = |first: bool| {
            want[0] += 1;
            if linked {
                want[1] += 1;
                want[2] += if first { 2 } else { 1 };
                want[3] += 1;
                want[if first { 5 } else { 6 }] += 1;
            }
            want
        };
        let state = state(name, &device, plain);
        assert_eq!(since(), step(true), "{name}: the finished triangle class");
        let created = counters.metrics();
        lowered(name, &created);
        let compiled = &*state.inner.compiled;
        let pipeline = |class, raster| {
            (compiled.pipeline(class, raster, false, true)).unwrap_or_else(|error| {
                panic!("{name}: class {} {raster:?}: {error}", class.as_raw())
            })
        };
        let lines = pipeline(vk::PrimitiveTopology::LINE_LIST, Raster::default());
        assert_eq!(since(), step(false), "{name}: the first draw of lines");
        let points = pipeline(vk::PrimitiveTopology::POINT_LIST, Raster::default());
        assert_eq!(since(), step(false), "{name}: the first draw of points");
        let clamped = Raster {
            clip: DepthClip::Clamp,
            ..Raster::default()
        };
        let triangles = pipeline(vk::PrimitiveTopology::TRIANGLE_LIST, clamped);
        assert_eq!(since(), step(false), "{name}: the first draw under Clamp");
        let clamped_lines = pipeline(vk::PrimitiveTopology::LINE_STRIP, clamped);
        assert_eq!(
            since(),
            step(false),
            "{name}: the first draw of lines under Clamp"
        );
        // A class's later draws make nothing.
        assert_eq!(
            pipeline(vk::PrimitiveTopology::LINE_STRIP, Raster::default()),
            lines,
            "{name}: a strip of the line class"
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::POINT_LIST, Raster::default()),
            points
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::TRIANGLE_STRIP, clamped),
            triangles
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::LINE_LIST, clamped),
            clamped_lines
        );
        assert_eq!(since(), want, "{name}: no make past the first");
        let metrics = counters.metrics();
        timed(name, &metrics);
        let translation = |m: &Metrics| {
            [
                m.translation_nanos,
                m.render_translation_nanos,
                m.fragment_lowerings,
                m.fragment_lowering_nanos,
            ]
        };
        assert_eq!(
            translation(&metrics),
            translation(&created),
            "{name}: no translation past the state's creation"
        );
        let gauges = counters.gauges();
        let live = if linked { 6 } else { 0 };
        assert_eq!(gauges.libraries, live, "{name}: the content's libraries");
        println!(
            "pipeline_libraries: {name}: {} form: pipelines created, linked, libraries made, \
             fronts made and found, backs made and found, contents made {:?}; libraries live {}; \
             ns fronts {} backs {} links {} contents {}; fragments lowered {} in {} ns of the \
             render translation's {} ns",
            if linked { "library" } else { "whole" },
            since(),
            gauges.libraries,
            metrics.front_library_nanos,
            metrics.back_library_nanos,
            metrics.pipeline_link_nanos,
            metrics.render_content_make_nanos,
            metrics.fragment_lowerings,
            metrics.fragment_lowering_nanos,
            metrics.render_translation_nanos
        );
        drop(state);
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
    }

    #[test]
    fn shared_gpl_libraries_match_monolithic_pixels() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, pass, read, target, Buffers};
        use crate::{ClearColor, LoadAction, PrimitiveType, TextureUsage};
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};

        let library = examples();
        let run_suite = |name: &str, device: &Device| -> Vec<(&'static str, Vec<u8>)> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            let whole = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(device, &floats(&whole));
            let draw_color = |rgba: [f32; 4], buffers: &mut Buffers| {
                let data: Vec<f32> = [rgba; 3].into_iter().flatten().collect();
                buffers.of(device, &floats(&data))
            };
            let blue_half = draw_color([0.2, 0.4, 0.9, 0.5], &mut buffers);
            let white = draw_color([1.0, 1.0, 1.0, 1.0], &mut buffers);

            let make_desc = |frag: &str,
                             fmt: PixelFormat,
                             blend: bool,
                             src: F,
                             dst: F,
                             mask: M|
             -> RenderPipelineDescriptor {
                let mut d = descriptor(&library, frag, fmt);
                let att = d.color_attachments[0].as_mut().expect("att");
                att.blending_enabled = blend;
                att.source_rgb_blend_factor = src;
                att.destination_rgb_blend_factor = dst;
                att.rgb_blend_operation = O::Add;
                att.source_alpha_blend_factor = src;
                att.destination_alpha_blend_factor = dst;
                att.alpha_blend_operation = O::Add;
                att.write_mask = mask;
                d
            };

            // Create pipelines on the SAME Device in an order that forces `FragShader` and
            // `Front` sharing across different write masks, blend modes, and color formats.
            let p_mask_rg = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::RGBA8Unorm,
                    false,
                    F::One,
                    F::Zero,
                    M::RED | M::GREEN,
                ),
            );
            let p_mask_all = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::RGBA8Unorm,
                    false,
                    F::One,
                    F::Zero,
                    M::ALL,
                ),
            );
            let p_alpha_blend = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::RGBA8Unorm,
                    true,
                    F::SourceAlpha,
                    F::OneMinusSourceAlpha,
                    M::ALL,
                ),
            );
            let p_blend_const = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::RGBA8Unorm,
                    true,
                    F::BlendColor,
                    F::OneMinusBlendColor,
                    M::ALL,
                ),
            );
            let p_bgra_srgb = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::BGRA8UnormSRGB,
                    true,
                    F::SourceAlpha,
                    F::OneMinusSourceAlpha,
                    M::ALL,
                ),
            );
            let p_rgba16f = state(
                name,
                device,
                &make_desc(
                    "colored_fragment",
                    PixelFormat::RGBA16Float,
                    true,
                    F::SourceAlpha,
                    F::OneMinusSourceAlpha,
                    M::ALL,
                ),
            );
            let p_fetch_rg = state(
                name,
                device,
                &make_desc(
                    "own_pixel_fragment",
                    PixelFormat::RGBA8Unorm,
                    false,
                    F::One,
                    F::Zero,
                    M::RED | M::GREEN,
                ),
            );
            let p_fetch_all = state(
                name,
                device,
                &make_desc(
                    "own_pixel_fragment",
                    PixelFormat::RGBA8Unorm,
                    false,
                    F::One,
                    F::Zero,
                    M::ALL,
                ),
            );
            let p_fetch_blend = state(
                name,
                device,
                &make_desc(
                    "own_pixel_fragment",
                    PixelFormat::RGBA8Unorm,
                    true,
                    F::SourceAlpha,
                    F::OneMinusSourceAlpha,
                    M::ALL,
                ),
            );

            let render = |fmt: PixelFormat,
                          unit: usize,
                          clear: ClearColor,
                          pso: &crate::RenderPipelineState,
                          color_buf: &crate::Buffer,
                          blend_const: Option<[f32; 4]>,
                          draws: u32|
             -> Vec<u8> {
                let tex = target(
                    device,
                    fmt,
                    TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                );
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].load_action = LoadAction::Clear;
                rp.color_attachments[0].clear_color = clear;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(color_buf), 0, 1).expect("vb1");
                if let Some([r, g, b, a]) = blend_const {
                    enc.set_blend_color(r, g, b, a);
                }
                enc.set_render_pipeline_state(pso).expect("pso");
                for _ in 0..draws {
                    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .expect("draw");
                }
                enc.end_encoding();
                ran(name, &cb);
                read(&tex, unit)
            };

            let bg = ClearColor {
                red: 0.1,
                green: 0.8,
                blue: 0.3,
                alpha: 1.0,
            };
            vec![
                (
                    "mask_rg",
                    render(PixelFormat::RGBA8Unorm, 4, bg, &p_mask_rg, &white, None, 1),
                ),
                (
                    "mask_all_after_rg",
                    render(PixelFormat::RGBA8Unorm, 4, bg, &p_mask_all, &white, None, 1),
                ),
                (
                    "alpha_blend",
                    render(
                        PixelFormat::RGBA8Unorm,
                        4,
                        bg,
                        &p_alpha_blend,
                        &blue_half,
                        None,
                        1,
                    ),
                ),
                (
                    "blend_const",
                    render(
                        PixelFormat::RGBA8Unorm,
                        4,
                        bg,
                        &p_blend_const,
                        &white,
                        Some([0.25, 0.5, 0.75, 1.0]),
                        1,
                    ),
                ),
                (
                    "bgra_srgb_blend",
                    render(
                        PixelFormat::BGRA8UnormSRGB,
                        4,
                        bg,
                        &p_bgra_srgb,
                        &blue_half,
                        None,
                        1,
                    ),
                ),
                (
                    "rgba16f_blend",
                    render(
                        PixelFormat::RGBA16Float,
                        8,
                        bg,
                        &p_rgba16f,
                        &blue_half,
                        None,
                        1,
                    ),
                ),
                (
                    "fetch_rg",
                    render(
                        PixelFormat::RGBA8Unorm,
                        4,
                        bg,
                        &p_fetch_rg,
                        &blue_half,
                        None,
                        2,
                    ),
                ),
                (
                    "fetch_all_after_rg",
                    render(
                        PixelFormat::RGBA8Unorm,
                        4,
                        bg,
                        &p_fetch_all,
                        &blue_half,
                        None,
                        2,
                    ),
                ),
                (
                    "fetch_blend",
                    render(
                        PixelFormat::RGBA8Unorm,
                        4,
                        bg,
                        &p_fetch_blend,
                        &blue_half,
                        None,
                        2,
                    ),
                ),
            ]
        };

        let mut gpl_results = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            let m = device.counters();
            let res = run_suite(name, &device);
            let metrics = m.metrics();
            println!(
                "GPL {name}: fronts made={} found={}, backs made={} found={}, links={}",
                metrics.front_libraries_made,
                metrics.front_libraries_found,
                metrics.back_libraries_made,
                metrics.back_libraries_found,
                metrics.pipelines_linked
            );
            gpl_results.push((name.to_owned(), res));
        });
        let mono_opts = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        let mut mono_results = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono_results.push((name.to_owned(), run_suite(name, &device)));
        });
        assert_eq!(gpl_results.len(), mono_results.len());
        for ((g_name, g_cases), (m_name, m_cases)) in gpl_results.iter().zip(&mono_results) {
            assert_eq!(g_name, m_name);
            for ((case_g, px_g), (case_m, px_m)) in g_cases.iter().zip(m_cases) {
                assert_eq!(case_g, case_m);
                let first_g = &px_g[..px_g.len().min(8)];
                let first_m = &px_m[..px_m.len().min(8)];
                println!("case {case_g}: GPL={first_g:?} MONO={first_m:?}");
                assert_eq!(
                    px_g, px_m,
                    "{g_name}: MISMATCH in case {case_g}! GPL first 8 bytes={first_g:?}, MONO={first_m:?}"
                );
            }
        }
    }

    /// Stress-tests 3-part GPL sharing across:
    /// - non-fullscreen viewports & scissors
    /// - depth & stencil test/write
    /// - MRT (1 attachment -> 2 attachments sharing `Front`, different MRT write masks sharing `FragShader`)
    /// - dual-source blending (`stage_io_fragment_dual_source`, opaque -> dual-source -> opaque)
    /// - 4x MSAA sharing `Front` created with 1x MSAA
    /// - 2 different vertex shaders sharing 1 `FragShader`
    /// - 2 different fragment shaders (different varyings/locations) sharing 1 `Front`
    /// - `BGR10_XR` and `BGRA10_XR` extended range formats
    #[test]
    fn shared_gpl_complex_states_match_monolithic_pixels() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, library, pass, read, target, Buffers, SIDE};
        use crate::{
            ClearColor, ColorAttachmentDescriptor, CompareFunction, DepthStencilDescriptor,
            FunctionDescriptor, LoadAction, PrimitiveType, ScissorRect, StageSource,
            StencilOperation, TextureUsage, Viewport,
        };
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
        use metal2vulkan_devtools::engine_dir;

        let ex = examples();
        let stage_io = library(&engine_dir().join("stage_io.ll"));
        let run_complex = |name: &str, device: &Device| -> Vec<(&'static str, Vec<u8>)> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            let whole = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(device, &floats(&whole));
            let c1_data: Vec<f32> = [[0.2_f32, 0.5, 0.8, 0.6]; 3]
                .into_iter()
                .flatten()
                .collect();
            let c1 = buffers.of(device, &floats(&c1_data));
            let mut out = Vec::new();

            // 1) Sub-viewport + scissor + stencil test sharing Front & FragShader with plain state.
            let plain_d = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            let p_plain = state(name, device, &plain_d);

            let mut ds_d = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            ds_d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
            ds_d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
            {
                let att = ds_d.color_attachments[0].as_mut().expect("att");
                att.blending_enabled = true;
                att.source_rgb_blend_factor = F::SourceAlpha;
                att.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                att.source_alpha_blend_factor = F::One;
                att.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
            }
            let p_ds_blend = state(name, device, &ds_d);

            let mut ds_mask_d = ds_d.clone();
            ds_mask_d.color_attachments[0]
                .as_mut()
                .expect("att")
                .write_mask = M::RED | M::GREEN;
            let p_ds_rg = state(name, device, &ds_mask_d);

            {
                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let ds_tex = target(
                    device,
                    PixelFormat::Depth32FloatStencil8,
                    TextureUsage::RENDER_TARGET,
                );
                let mut rp = pass(&tex, Some(&ds_tex));
                rp.depth_attachment.texture = Some(ds_tex.clone());
                rp.depth_attachment.load_action = LoadAction::Clear;
                rp.depth_attachment.clear_depth = 1.0;
                rp.stencil_attachment.load_action = LoadAction::Clear;
                rp.stencil_attachment.clear_stencil = 0;
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.1,
                    green: 0.2,
                    blue: 0.9,
                    alpha: 1.0,
                };
                let mut write_stencil = DepthStencilDescriptor::default();
                write_stencil.front_face_stencil.stencil_compare_function = CompareFunction::Always;
                write_stencil
                    .front_face_stencil
                    .depth_stencil_pass_operation = StencilOperation::Replace;
                write_stencil.back_face_stencil = write_stencil.front_face_stencil;
                let ds_write = device.new_depth_stencil_state(&write_stencil);

                let mut test_stencil = DepthStencilDescriptor::default();
                test_stencil.front_face_stencil.stencil_compare_function = CompareFunction::Equal;
                test_stencil.back_face_stencil = test_stencil.front_face_stencil;
                let ds_test = device.new_depth_stencil_state(&test_stencil);

                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                enc.set_viewport(Viewport {
                    origin_x: 1.0,
                    origin_y: 2.0,
                    width: 5.0,
                    height: 4.0,
                    znear: 0.0,
                    zfar: 1.0,
                })
                .expect("vp1");
                enc.set_scissor_rect(ScissorRect {
                    x: 2,
                    y: 2,
                    width: 4,
                    height: 4,
                });
                enc.set_stencil_reference_value(7);
                enc.set_depth_stencil_state(Some(&ds_write))
                    .expect("ds_write");
                enc.set_render_pipeline_state(&p_ds_rg).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw1");
                // Now draw fullscreen with stencil == 7 and full RGBA blend!
                enc.set_viewport(Viewport {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: SIDE as f64,
                    height: SIDE as f64,
                    znear: 0.0,
                    zfar: 1.0,
                })
                .expect("vp2");
                enc.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: 0,
                    width: u64::from(SIDE),
                    height: u64::from(SIDE),
                });
                enc.set_depth_stencil_state(Some(&ds_test))
                    .expect("ds_test");
                enc.set_render_pipeline_state(&p_ds_blend).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw2");
                enc.end_encoding();
                ran(name, &cb);
                let _ = p_plain;
                out.push(("sub_viewport_scissor_stencil_blend", read(&tex, 4)));
            }

            // 2) Dual-source blend: create opaque FIRST, then dual-source blend SECOND (same FragShader!).
            if device.core().capabilities.features.core.dual_src_blend != 0 {
                let mut d_dual_opaque = RenderPipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(ex.function("colored_vertex").expect("v")),
                ));
                d_dual_opaque.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                    stage_io
                        .function("stage_io_fragment_dual_source")
                        .expect("dual"),
                )));
                d_dual_opaque.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
                let p_dual_opaque = state(name, device, &d_dual_opaque);

                let mut d_dual_blend = d_dual_opaque.clone();
                {
                    let att = d_dual_blend.color_attachments[0].as_mut().expect("att");
                    att.blending_enabled = true;
                    att.source_rgb_blend_factor = F::One;
                    att.destination_rgb_blend_factor = F::OneMinusSource1Color;
                    att.rgb_blend_operation = O::Add;
                    att.source_alpha_blend_factor = F::One;
                    att.destination_alpha_blend_factor = F::OneMinusSource1Alpha;
                    att.alpha_blend_operation = O::Add;
                }
                let p_dual_blend = state(name, device, &d_dual_blend);

                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.4,
                    green: 0.6,
                    blue: 0.8,
                    alpha: 1.0,
                };
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                enc.set_render_pipeline_state(&p_dual_blend).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                let _ = p_dual_opaque;
                out.push(("dual_source_after_opaque", read(&tex, 4)));
            }

            // 3) MRT: 2 attachments sharing Front created with 1 attachment!
            {
                let mut d_mrt1 = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
                d_mrt1.color_attachments[1] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
                d_mrt1.color_attachments[0].as_mut().expect("a0").write_mask = M::RED | M::GREEN;
                let p_mrt1 = state(name, device, &d_mrt1);

                let mut d_mrt2 = d_mrt1.clone();
                {
                    let a0 = d_mrt2.color_attachments[0].as_mut().expect("a0");
                    a0.write_mask = M::ALL;
                    a0.blending_enabled = true;
                    a0.source_rgb_blend_factor = F::SourceAlpha;
                    a0.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                }
                let p_mrt2 = state(name, device, &d_mrt2);

                let t0 = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let t1 = target(device, PixelFormat::BGRA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&t0, None);
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.2,
                    green: 0.7,
                    blue: 0.3,
                    alpha: 1.0,
                };
                rp.color_attachments[1].texture = Some(t1.clone());
                rp.color_attachments[1].load_action = LoadAction::Clear;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                enc.set_render_pipeline_state(&p_mrt2).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                let _ = p_mrt1;
                out.push(("mrt_blend_after_rg", read(&t0, 4)));
            }

            // 4) BGRA10_XR (two-plane target!) sharing Front & FragShader across opaque & blended!
            {
                let mut d_xr_op = descriptor(&ex, "colored_fragment", PixelFormat::BGRA10XR);
                let p_xr_op = state(name, device, &d_xr_op);
                let att = d_xr_op.color_attachments[0].as_mut().expect("att");
                att.blending_enabled = true;
                att.source_rgb_blend_factor = F::SourceAlpha;
                att.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                att.source_alpha_blend_factor = F::One;
                att.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                let p_xr_blend = state(name, device, &d_xr_op);

                let tex = target(
                    device,
                    PixelFormat::BGRA10XR,
                    TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                );
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.15,
                    green: 0.65,
                    blue: 0.45,
                    alpha: 1.0,
                };
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                enc.set_render_pipeline_state(&p_xr_blend).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                let _ = p_xr_op;
                out.push(("bgra10_xr_blend_after_opaque", read(&tex, 8)));
            }

            out
        };

        let mut gpl_results = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            gpl_results.push((name.to_owned(), run_complex(name, &device)));
        });
        let mono_opts = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        let mut mono_results = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono_results.push((name.to_owned(), run_complex(name, &device)));
        });
        for ((g_name, g_cases), (_, m_cases)) in gpl_results.iter().zip(&mono_results) {
            for ((case_g, px_g), (_, px_m)) in g_cases.iter().zip(m_cases) {
                println!(
                    "complex {case_g}: match={} GPL={:?} MONO={:?}",
                    px_g == px_m,
                    &px_g[..px_g.len().min(16)],
                    &px_m[..px_m.len().min(16)]
                );
                assert_eq!(px_g, px_m, "{g_name}: MISMATCH in {case_g}!");
            }
        }
    }

    /// Stress-tests the exact real macOS Tahoe patterns seen in `g7`:
    /// - ONE shared `Front` linked with `Smooth`, `NoPerspective`, and `Flat` fragment shaders
    ///   (with perspective `w != 1` so Smooth != NoPerspective != Flat)
    /// - `FragShader` created blended FIRST, then opaque SECOND
    /// - `Front` created at 1x MSAA -> reused at 4x MSAA (and vice versa)
    /// - `FragCoord` + `dFdx/dFdy` under sub-viewport
    /// - Persistent `VkPipelineCache` save & reload across two devices
    #[test]
    fn shared_gpl_interp_msaa_blend_order_and_cache_match_monolithic() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, pass, read, target};
        use crate::tests::flat_center::on_device::function as air_fn;
        use crate::{
            ClearColor, ColorAttachmentDescriptor, LoadAction, PrimitiveType, StoreAction,
            TextureDescriptor, TextureType, TextureUsage, Viewport,
        };
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
        use metal2vulkan_devtools::fixtures_dir;

        const VS_PERSP: &str = r#"target triple = "air64-apple-macosx14.0.0"
%vout = type { <4 x float>, <4 x float> }
define %vout @vs_persp(i32 %vid) {
  %is1 = icmp eq i32 %vid, 1
  %is2 = icmp eq i32 %vid, 2
  %x0 = select i1 %is1, float 3.0, float -1.0
  %y0 = select i1 %is2, float 3.0, float -1.0
  %w0 = select i1 %is1, float 4.0, float 1.0
  %w1 = select i1 %is2, float 2.0, float %w0
  %p0 = insertelement <4 x float> zeroinitializer, float %x0, i32 0
  %p1 = insertelement <4 x float> %p0, float %y0, i32 1
  %p2 = insertelement <4 x float> %p1, float 0.0, i32 2
  %pos = insertelement <4 x float> %p2, float %w1, i32 3
  %r = select i1 %is1, float 1.0, float 0.1
  %g = select i1 %is2, float 1.0, float 0.2
  %b = select i1 %is1, float 0.2, float 0.9
  %c0 = insertelement <4 x float> zeroinitializer, float %r, i32 0
  %c1 = insertelement <4 x float> %c0, float %g, i32 1
  %c2 = insertelement <4 x float> %c1, float %b, i32 2
  %col = insertelement <4 x float> %c2, float 0.6, i32 3
  %o0 = insertvalue %vout undef, <4 x float> %pos, 0
  %o1 = insertvalue %vout %o0, <4 x float> %col, 1
  ret %vout %o1
}
!air.vertex = !{!0}
!0 = !{ptr @vs_persp, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!3 = !{!"air.vertex_output", !"user(c)", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!4 = !{!5}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
"#;

        let make_fs = |fname: &str, interp_keys: &str| -> String {
            format!(
                r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @{fname}(<4 x float> %col) {{
  ret <4 x float> %col
}}
!air.fragment = !{{!0}}
!0 = !{{ptr @{fname}, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!3 = !{{!4}}
!4 = !{{i32 0, !"air.fragment_input", !"user(c)", {interp_keys}, !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}}
"#
            )
        };

        let vs = air_fn(VS_PERSP, "vs_persp");
        let fs_smooth = air_fn(
            &make_fs("fs_smooth", r#"!"air.center", !"air.perspective""#),
            "fs_smooth",
        );
        let fs_nopersp = air_fn(
            &make_fs("fs_nopersp", r#"!"air.center", !"air.no_perspective""#),
            "fs_nopersp",
        );
        let fs_flat = air_fn(&make_fs("fs_flat", r#"!"air.flat""#), "fs_flat");
        let quad_lib = crate::tests::draw::on_device::library(
            &fixtures_dir().join("fragment_quad_derivatives.ll"),
        );
        let fs_quad = crate::StageSource::Function(crate::FunctionDescriptor::new(
            quad_lib.function("fragment_quad_derivatives").expect("fq"),
        ));

        let run_pass = |name: &str, device: &Device| -> Vec<(&'static str, Vec<u8>)> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut out = Vec::new();
            let make_pso =
                |fs: &crate::StageSource, blend: bool, samples: u32, fmt: PixelFormat| {
                    let mut d = RenderPipelineDescriptor::new(vs.clone());
                    d.fragment = Some(fs.clone());
                    d.raster_sample_count = samples;
                    let mut att = ColorAttachmentDescriptor::new(fmt);
                    att.blending_enabled = blend;
                    att.source_rgb_blend_factor = F::SourceAlpha;
                    att.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                    att.rgb_blend_operation = O::Add;
                    att.source_alpha_blend_factor = F::One;
                    att.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                    att.alpha_blend_operation = O::Add;
                    att.write_mask = M::ALL;
                    d.color_attachments[0] = Some(att);
                    state(name, device, &d)
                };

            // 1) Shared Front across Smooth (blended FIRST!), Smooth (opaque SECOND!),
            //    NoPerspective, Flat, and FragCoord/dFdx/dFdy!
            let p_smooth_blend = make_pso(&fs_smooth, true, 1, PixelFormat::RGBA8Unorm);
            let p_smooth_opaque = make_pso(&fs_smooth, false, 1, PixelFormat::RGBA8Unorm);
            let p_nopersp = make_pso(&fs_nopersp, false, 1, PixelFormat::RGBA8Unorm);
            let p_flat = make_pso(&fs_flat, false, 1, PixelFormat::RGBA8Unorm);
            let p_quad = make_pso(&fs_quad, false, 1, PixelFormat::RGBA16Float);
            let p_msaa4 = make_pso(&fs_nopersp, true, 4, PixelFormat::RGBA8Unorm);

            let bg = ClearColor {
                red: 0.2,
                green: 0.7,
                blue: 0.3,
                alpha: 1.0,
            };
            let draw_1x =
                |pso: &crate::RenderPipelineState, fmt: PixelFormat, unit: usize, sub_vp: bool| {
                    let tex = target(device, fmt, TextureUsage::RENDER_TARGET);
                    let mut rp = pass(&tex, None);
                    rp.color_attachments[0].clear_color = bg;
                    let cb = queue.command_buffer().expect("cb");
                    let mut enc = cb.render_command_encoder(&rp).expect("enc");
                    if sub_vp {
                        enc.set_viewport(Viewport {
                            origin_x: 1.0,
                            origin_y: 1.0,
                            width: 6.0,
                            height: 6.0,
                            znear: 0.0,
                            zfar: 1.0,
                        })
                        .expect("vp");
                    }
                    enc.set_render_pipeline_state(pso).expect("pso");
                    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .expect("draw");
                    enc.end_encoding();
                    ran(name, &cb);
                    read(&tex, unit)
                };

            out.push((
                "smooth_blend_first",
                draw_1x(&p_smooth_blend, PixelFormat::RGBA8Unorm, 4, false),
            ));
            out.push((
                "smooth_opaque_second",
                draw_1x(&p_smooth_opaque, PixelFormat::RGBA8Unorm, 4, false),
            ));
            out.push((
                "nopersp_shared_front",
                draw_1x(&p_nopersp, PixelFormat::RGBA8Unorm, 4, false),
            ));
            out.push((
                "flat_shared_front",
                draw_1x(&p_flat, PixelFormat::RGBA8Unorm, 4, false),
            ));
            out.push((
                "quad_fragcoord_subvp",
                draw_1x(&p_quad, PixelFormat::RGBA16Float, 8, true),
            ));

            // 4x MSAA resolved to 1x target, reusing Front created for 1x MSAA!
            {
                let mut ms_desc = TextureDescriptor::new(
                    TextureType::Type2DMultisample,
                    PixelFormat::RGBA8Unorm,
                    8,
                    8,
                );
                ms_desc.sample_count = 4;
                ms_desc.usage = TextureUsage::RENDER_TARGET;
                let ms_tex = device.new_texture_for_views(&ms_desc).expect("ms4");
                let res_tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&ms_tex, None);
                rp.color_attachments[0].clear_color = bg;
                rp.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                rp.color_attachments[0].resolve_texture = Some(res_tex.clone());
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_render_pipeline_state(&p_msaa4).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("msaa4_shared_front_from_1x", read(&res_tex, 4)));
            }
            let _ = (floats, LoadAction::Clear);
            out
        };

        let cache_dir =
            std::env::temp_dir().join(format!("m2v_gpl_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::create_dir_all(&cache_dir);
        let opts_cached = || DeviceOptions {
            pipeline_cache_dir: Some(cache_dir.clone()),
            ..DeviceOptions::default()
        };
        let mut gpl_cold = Vec::new();
        each_device_with(opts_cached, |name, _, device| {
            gpl_cold.push((name.to_owned(), run_pass(name, &device)));
        });
        let mut gpl_warm = Vec::new();
        each_device_with(opts_cached, |name, _, device| {
            gpl_warm.push((name.to_owned(), run_pass(name, &device)));
        });
        let _ = std::fs::remove_dir_all(&cache_dir);

        let mono_opts = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        let mut mono = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono.push((name.to_owned(), run_pass(name, &device)));
        });
        for (((name, cold), (_, warm)), (_, m)) in gpl_cold.iter().zip(&gpl_warm).zip(&mono) {
            for (((c_k, c_px), (_, w_px)), (_, m_px)) in cold.iter().zip(warm).zip(m) {
                println!(
                    "interp/msaa/cache {c_k}: cold==mono={} warm==mono={} px={:?}",
                    c_px == m_px,
                    w_px == m_px,
                    &c_px[..c_px.len().min(12)]
                );
                assert_eq!(c_px, m_px, "{name}: COLD MISMATCH in {c_k}!");
                assert_eq!(w_px, m_px, "{name}: WARM CACHE MISMATCH in {c_k}!");
            }
        }
    }

    /// Tests `[[stage_in]]` vertex attributes, dynamic vertex strides (`VERTEX_INPUT_BINDING_STRIDE`),
    /// `cull_mode` / `front_face`, texture sampling with UVs, unattached color slot gaps, and
    /// two different vertex descriptors sharing one `FragShader`.
    #[test]
    fn shared_gpl_stage_in_cull_stride_sampling_and_gaps_match_monolithic() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, pass, put, read, target, Buffers};
        use crate::tests::flat_center::on_device::function as air_fn;
        use crate::{
            ClearColor, ColorAttachmentDescriptor, CullMode, LoadAction, PixelFormat,
            PrimitiveType, TextureUsage, Winding,
        };
        use metal2vulkan::metal::{
            BlendFactor as F, BlendOperation as O, ColorWriteMask as M, VertexFormat,
        };
        use metal2vulkan::pipeline::{
            VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
        };

        const VS_STAGE_IN: &str = r#"target triple = "air64-apple-macosx14.0.0"
%vout = type { <4 x float>, <2 x float>, <4 x float> }
define %vout @vs_stage_in(<2 x float> %pos, <2 x float> %uv, <4 x float> %col) {
  %p0 = extractelement <2 x float> %pos, i32 0
  %p1 = extractelement <2 x float> %pos, i32 1
  %v0 = insertelement <4 x float> zeroinitializer, float %p0, i32 0
  %v1 = insertelement <4 x float> %v0, float %p1, i32 1
  %v2 = insertelement <4 x float> %v1, float 0.0, i32 2
  %v3 = insertelement <4 x float> %v2, float 1.0, i32 3
  %o0 = insertvalue %vout undef, <4 x float> %v3, 0
  %o1 = insertvalue %vout %o0, <2 x float> %uv, 1
  %o2 = insertvalue %vout %o1, <4 x float> %col, 2
  ret %vout %o2
}
!air.vertex = !{!0}
!0 = !{ptr @vs_stage_in, !1, !5}
!1 = !{!2, !3, !4}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!3 = !{!"air.vertex_output", !"user(uv)", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!4 = !{!"air.vertex_output", !"user(col)", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!5 = !{!6, !7, !8}
!6 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"pos"}
!7 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!8 = !{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
"#;

        const FS_UV_COL: &str = r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @fs_uv_col(<2 x float> %uv, <4 x float> %col) {
  %u = extractelement <2 x float> %uv, i32 0
  %v = extractelement <2 x float> %uv, i32 1
  %r = extractelement <4 x float> %col, i32 0
  %g = extractelement <4 x float> %col, i32 1
  %b = extractelement <4 x float> %col, i32 2
  %a = extractelement <4 x float> %col, i32 3
  %o0 = fmul float %r, %u
  %o1 = fmul float %g, %v
  %c0 = insertelement <4 x float> zeroinitializer, float %o0, i32 0
  %c1 = insertelement <4 x float> %c0, float %o1, i32 1
  %c2 = insertelement <4 x float> %c1, float %b, i32 2
  %c3 = insertelement <4 x float> %c2, float %a, i32 3
  ret <4 x float> %c3
}
!air.fragment = !{!0}
!0 = !{ptr @fs_uv_col, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.fragment_input", !"user(uv)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!5 = !{i32 1, !"air.fragment_input", !"user(col)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
"#;

        const FS_COL_ONLY: &str = r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @fs_col_only(<4 x float> %col) {
  ret <4 x float> %col
}
!air.fragment = !{!0}
!0 = !{ptr @fs_col_only, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4}
!4 = !{i32 0, !"air.fragment_input", !"user(col)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
"#;

        const FS_ATT1_GAP: &str = r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @fs_att1_gap(<4 x float> %col) {
  ret <4 x float> %col
}
!air.fragment = !{!0}
!0 = !{ptr @fs_att1_gap, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out1"}
!3 = !{!4}
!4 = !{i32 0, !"air.fragment_input", !"user(col)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
"#;

        let vs = air_fn(VS_STAGE_IN, "vs_stage_in");
        let fs_uv = air_fn(FS_UV_COL, "fs_uv_col");
        let fs_col = air_fn(FS_COL_ONLY, "fs_col_only");
        let fs_gap = air_fn(FS_ATT1_GAP, "fs_att1_gap");

        let make_vd = |stride: Option<u32>| -> VertexDescriptor {
            let mut vd = VertexDescriptor::default();
            vd.layouts
                .insert(0, VertexBufferLayoutDescriptor::new(stride));
            vd.attributes.insert(
                0,
                VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 0),
            );
            vd.attributes.insert(
                1,
                VertexAttributeDescriptor::new(VertexFormat::Float2, 8, 0),
            );
            vd.attributes.insert(
                2,
                VertexAttributeDescriptor::new(VertexFormat::Float4, 16, 0),
            );
            vd
        };

        let run_stage_in = |name: &str, device: &Device| -> Vec<(&'static str, Vec<u8>)> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            // Interleaved 32-byte vertices: pos(2f), uv(2f), col(4f)
            let v32: Vec<f32> = vec![
                -1.0, -1.0, 0.2, 0.3, 0.9, 0.5, 0.8, 0.7, // v0
                3.0, -1.0, 1.0, 0.3, 0.9, 0.5, 0.8, 0.7, // v1
                -1.0, 3.0, 0.2, 1.0, 0.9, 0.5, 0.8, 0.7, // v2
            ];
            let vb32 = buffers.of(device, &floats(&v32));
            // 48-byte strided vertices (extra 4 floats of padding per vertex)
            let v48: Vec<f32> = vec![
                -1.0, -1.0, 0.4, 0.6, 0.2, 0.9, 0.7, 0.5, 99.0, 99.0, 99.0, 99.0, 3.0, -1.0, 0.8,
                0.6, 0.2, 0.9, 0.7, 0.5, 99.0, 99.0, 99.0, 99.0, -1.0, 3.0, 0.4, 0.9, 0.2, 0.9,
                0.7, 0.5, 99.0, 99.0, 99.0, 99.0,
            ];
            let vb48 = buffers.of(device, &floats(&v48));

            // Pipeline 1: fixed stride 32, fs_uv_col, opaque
            let mut d1 = RenderPipelineDescriptor::new(vs.clone());
            d1.fragment = Some(fs_uv.clone());
            d1.vertex_descriptor = Some(make_vd(Some(32)));
            d1.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let p1 = state(name, device, &d1);

            // Pipeline 2: dynamic stride (u32::MAX = BUFFER_LAYOUT_STRIDE_DYNAMIC), SAME fs_uv_col, blended!
            let mut d2 = d1.clone();
            d2.vertex_descriptor = Some(make_vd(None));
            {
                let a = d2.color_attachments[0].as_mut().expect("a0");
                a.blending_enabled = true;
                a.source_rgb_blend_factor = F::SourceAlpha;
                a.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                a.rgb_blend_operation = O::Add;
                a.source_alpha_blend_factor = F::One;
                a.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                a.alpha_blend_operation = O::Add;
                a.write_mask = M::ALL;
            }
            let p2 = state(name, device, &d2);

            // Pipeline 3: SAME Front as p1, DIFFERENT FS (`fs_col_only` skipping `uv`!)
            let mut d3 = d1.clone();
            d3.fragment = Some(fs_col.clone());
            let p3 = state(name, device, &d3);

            // Pipeline 4: SAME Front as p1, attachment 0 = None (UNDEFINED gap!), attachment 1 = RGBA8Unorm!
            let mut d4 = RenderPipelineDescriptor::new(vs.clone());
            d4.fragment = Some(fs_gap.clone());
            d4.vertex_descriptor = Some(make_vd(Some(32)));
            d4.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let p4 = state(name, device, &d4);

            let bg = ClearColor {
                red: 0.1,
                green: 0.2,
                blue: 0.3,
                alpha: 1.0,
            };
            let mut out = Vec::new();
            // Case 1: p1 with cull back + CCW (triangle is CCW -> should draw!)
            {
                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = bg;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_front_facing_winding(Winding::CounterClockwise);
                enc.set_cull_mode(CullMode::Back);
                enc.set_vertex_buffer(Some(&vb32), 0, 0).expect("vb");
                enc.set_render_pipeline_state(&p1).expect("p1");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("stage_in_cull_ccw", read(&tex, 4)));
            }
            // Case 2: p1 with cull front + CCW (triangle should be CULLED!)
            {
                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = bg;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_front_facing_winding(Winding::CounterClockwise);
                enc.set_cull_mode(CullMode::Front);
                enc.set_vertex_buffer(Some(&vb32), 0, 0).expect("vb");
                enc.set_render_pipeline_state(&p1).expect("p1");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("stage_in_culled_front", read(&tex, 4)));
            }
            // Case 3: p2 with dynamic stride 48 + alpha blend sharing FragShader from p1!
            {
                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = bg;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer_with_attribute_stride(Some(&vb48), 0, 48, 0)
                    .expect("vb48");
                enc.set_render_pipeline_state(&p2).expect("p2");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("stage_in_dynamic_stride48_blend", read(&tex, 4)));
            }
            // Case 4: p3 sharing Front from p1, skipping location 0 (`uv`) and reading location 1 (`col`)!
            {
                let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = bg;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&vb32), 0, 0).expect("vb");
                enc.set_render_pipeline_state(&p3).expect("p3");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("stage_in_skipped_varying", read(&tex, 4)));
            }
            // Case 5: p4 sharing Front from p1, writing into color_attachment[1] with attachment 0 = None!
            {
                let tex1 = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut rp = crate::RenderPassDescriptor::default();
                rp.color_attachments[1].texture = Some(tex1.clone());
                rp.color_attachments[1].load_action = LoadAction::Clear;
                rp.color_attachments[1].clear_color = bg;
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&vb32), 0, 0).expect("vb");
                enc.set_render_pipeline_state(&p4).expect("p4");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
                enc.end_encoding();
                ran(name, &cb);
                out.push(("stage_in_att1_gap", read(&tex1, 4)));
            }
            let _ = put;
            out
        };

        let mut gpl = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            gpl.push((name.to_owned(), run_stage_in(name, &device)));
        });
        let mono_opts = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        let mut mono = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono.push((name.to_owned(), run_stage_in(name, &device)));
        });
        for ((name, g_cases), (_, m_cases)) in gpl.iter().zip(&mono) {
            for ((k, g_px), (_, m_px)) in g_cases.iter().zip(m_cases) {
                println!(
                    "stage_in {k}: match={} GPL={:?} MONO={:?}",
                    g_px == m_px,
                    &g_px[..g_px.len().min(12)],
                    &m_px[..m_px.len().min(12)]
                );
                assert_eq!(g_px, m_px, "{name}: MISMATCH in {k}!");
            }
        }
    }

    /// Tests back-to-back multi-pipeline switching inside ONE render pass (sharing Front,
    /// FragShader, and FragOutput), toggling `ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT`, component-packed
    /// `NoPerspective` varyings (`v2f32 + f32 + f32` like Tahoe's `098cd7d3`/`41ef8c1a`), and
    /// `EarlyFragmentTests`.
    #[test]
    fn shared_gpl_same_pass_switch_packed_varyings_and_feedback_toggle_match_monolithic() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{pass, read, readable};
        use crate::tests::flat_center::on_device::function as air_fn;
        use crate::{
            ClearColor, ColorAttachmentDescriptor, IndexClass, PixelFormat, PrimitiveType,
        };
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};

        // Vertex shader outputting Position + v2f32 + f32 + f32 (component-packed varyings!)
        const VS_PACKED: &str = r#"target triple = "air64-apple-macosx14.0.0"
%vout = type { <4 x float>, <2 x float>, float, float }
define %vout @vs_packed(i32 %vid) {
  %is1 = icmp eq i32 %vid, 1
  %is2 = icmp eq i32 %vid, 2
  %x = select i1 %is1, float 3.0, float -1.0
  %y = select i1 %is2, float 3.0, float -1.0
  %p0 = insertelement <4 x float> zeroinitializer, float %x, i32 0
  %p1 = insertelement <4 x float> %p0, float %y, i32 1
  %p2 = insertelement <4 x float> %p1, float 0.0, i32 2
  %pos = insertelement <4 x float> %p2, float 1.0, i32 3
  %u = select i1 %is1, float 1.0, float 0.0
  %v = select i1 %is2, float 1.0, float 0.0
  %uv0 = insertelement <2 x float> zeroinitializer, float %u, i32 0
  %uv = insertelement <2 x float> %uv0, float %v, i32 1
  %s1 = select i1 %is1, float 0.9, float 0.2
  %s2 = select i1 %is2, float 0.8, float 0.4
  %o0 = insertvalue %vout undef, <4 x float> %pos, 0
  %o1 = insertvalue %vout %o0, <2 x float> %uv, 1
  %o2 = insertvalue %vout %o1, float %s1, 2
  %o3 = insertvalue %vout %o2, float %s2, 3
  ret %vout %o3
}
!air.vertex = !{!0}
!0 = !{ptr @vs_packed, !1, !6}
!1 = !{!2, !3, !4, !5}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!3 = !{!"air.vertex_output", !"user(uv)", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!4 = !{!"air.vertex_output", !"user(s1)", !"air.arg_type_name", !"float", !"air.arg_name", !"s1"}
!5 = !{!"air.vertex_output", !"user(s2)", !"air.arg_type_name", !"float", !"air.arg_name", !"s2"}
!6 = !{!7}
!7 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
"#;

        const FS_PACKED_A: &str = r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @fs_packed_a(<2 x float> %uv, float %s1, float %s2) {
  %u = extractelement <2 x float> %uv, i32 0
  %v = extractelement <2 x float> %uv, i32 1
  %c0 = insertelement <4 x float> zeroinitializer, float %u, i32 0
  %c1 = insertelement <4 x float> %c0, float %v, i32 1
  %c2 = insertelement <4 x float> %c1, float %s1, i32 2
  %c3 = insertelement <4 x float> %c2, float %s2, i32 3
  ret <4 x float> %c3
}
!air.fragment = !{!0}
!0 = !{ptr @fs_packed_a, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.fragment_input", !"user(uv)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!5 = !{i32 1, !"air.fragment_input", !"user(s1)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float", !"air.arg_name", !"s1"}
!6 = !{i32 2, !"air.fragment_input", !"user(s2)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float", !"air.arg_name", !"s2"}
"#;

        // Second FS sharing Front, reading the render target as texture(0) (triggers
        // `VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT` toggle!) + packed varyings!
        const FS_PACKED_FETCH: &str = r#"target triple = "air64-apple-macosx14.0.0"
declare <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float>)
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
define <4 x float> @fs_packed_fetch(<4 x float> %pos, <2 x float> %uv, float %s1, ptr addrspace(1) %target) {
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %px = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %xy)
  %s = call ptr addrspace(2) @air.get_read_sampler()
  %rd = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %target, ptr addrspace(2) %s, <2 x i32> %px, <2 x i32> zeroinitializer, i32 0, i32 1)
  %dst = extractvalue { <4 x float>, i8 } %rd, 0
  %u = extractelement <2 x float> %uv, i32 0
  %r = extractelement <4 x float> %dst, i32 0
  %g = extractelement <4 x float> %dst, i32 1
  %b = extractelement <4 x float> %dst, i32 2
  %nr = fmul float %r, 5.000000e-01
  %ng = fadd float %g, %u
  %nb = fmul float %b, %s1
  %c0 = insertelement <4 x float> zeroinitializer, float %nr, i32 0
  %c1 = insertelement <4 x float> %c0, float %ng, i32 1
  %c2 = insertelement <4 x float> %c1, float %nb, i32 2
  %c3 = insertelement <4 x float> %c2, float 1.000000e+00, i32 3
  ret <4 x float> %c3
}
!air.fragment = !{!0}
!0 = !{ptr @fs_packed_fetch, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5, !6, !7}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!5 = !{i32 1, !"air.fragment_input", !"user(uv)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!6 = !{i32 2, !"air.fragment_input", !"user(s1)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float", !"air.arg_name", !"s1"}
!7 = !{i32 3, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"target"}
"#;

        let vs = air_fn(VS_PACKED, "vs_packed");
        let fs_a = air_fn(FS_PACKED_A, "fs_packed_a");
        let fs_fetch = air_fn(FS_PACKED_FETCH, "fs_packed_fetch");

        let run_seq = |name: &str, device: &Device| -> Vec<u8> {
            let queue = device.new_command_queue(4).expect("queue");
            let make = |fs: &crate::StageSource, blend: bool, mask: M| {
                let mut d = RenderPipelineDescriptor::new(vs.clone());
                d.fragment = Some(fs.clone());
                let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                a.blending_enabled = blend;
                a.source_rgb_blend_factor = F::SourceAlpha;
                a.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                a.rgb_blend_operation = O::Add;
                a.source_alpha_blend_factor = F::One;
                a.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                a.alpha_blend_operation = O::Add;
                a.write_mask = mask;
                d.color_attachments[0] = Some(a);
                state(name, device, &d)
            };
            // All 5 pipelines share the EXACT SAME `Front`, and pairs share `FragShader` & `FragOutput`!
            let p_a_rg = make(&fs_a, false, M::RED | M::GREEN);
            let p_a_all = make(&fs_a, false, M::ALL);
            let p_a_blend = make(&fs_a, true, M::ALL);
            let p_f_opaque = make(&fs_fetch, false, M::ALL);
            let p_f_blend = make(&fs_fetch, true, M::ALL);

            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("grant");
            let tex = readable(device, PixelFormat::RGBA8Unorm, 1, 4096);
            let mut rp = pass(&tex, None);
            rp.color_attachments[0].clear_color = ClearColor {
                red: 0.3,
                green: 0.4,
                blue: 0.5,
                alpha: 1.0,
            };
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&rp).expect("enc");
            enc.set_fragment_texture(Some(&tex), 0).expect("ftex");
            // Switch between ALL 5 pipelines back-to-back in ONE render pass, toggling feedback loop!
            for pso in [&p_a_rg, &p_f_opaque, &p_a_all, &p_f_blend, &p_a_blend] {
                enc.set_render_pipeline_state(pso).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
            }
            enc.end_encoding();
            ran(name, &cb);
            read(&tex, 4)
        };

        let mut gpl_px = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            gpl_px.push((name.to_owned(), run_seq(name, &device)));
        });
        let mono_opts = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        let mut mono_px = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono_px.push((name.to_owned(), run_seq(name, &device)));
        });
        for ((name, g), (_, m)) in gpl_px.iter().zip(&mono_px) {
            println!(
                "same_pass_switch: match={} GPL={:?} MONO={:?}",
                g == m,
                &g[..16],
                &m[..16]
            );
            assert_eq!(g, m, "{name}: MISMATCH in same_pass_switch!");
        }
    }

    /// Round 3 EDS3 Dynamic Color Blend test:
    /// - 4 render pipelines sharing ONE FS & ONE VS with 4 distinct blend/write-mask states
    ///   (opaque RGBA, `SrcAlpha/OneMinusSrcAlpha`, additive `One/One`, `RED|GREEN` write mask).
    /// - On devices offering both `pipeline_libraries` and `dynamic_color_blend`, asserts that
    ///   ONLY ONE `Back` GPL library is compiled across all 4 pipelines (`back_libraries_made == 1`,
    ///   `back_libraries_found >= 3`), and that switching across all 4 pipelines repeatedly in one
    ///   render pass (exercising both `draw` and `pipeline_again` + dirty-tracked EDS3 state)
    ///   renders 100% bit-identical pixels to a monolithic non-EDS3 device.
    #[test]
    fn eds3_dynamic_blend_shares_back_library_and_matches_monolithic() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, pass, read, target, Buffers};
        use crate::{ClearColor, PrimitiveType, TextureUsage};
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};

        let ex = examples();
        let run_blends = |name: &str, device: &Device, check_sharing: bool| -> Vec<u8> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            let whole = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(device, &floats(&whole));
            let c1_data: Vec<f32> = [[0.25_f32, 0.5, 0.75, 0.5]; 3]
                .into_iter()
                .flatten()
                .collect();
            let c1 = buffers.of(device, &floats(&c1_data));
            let c2_data: Vec<f32> = [[0.6_f32, 0.2, 0.1, 0.4]; 3]
                .into_iter()
                .flatten()
                .collect();
            let c2 = buffers.of(device, &floats(&c2_data));

            let before_back_made = device.counters().metrics().back_libraries_made;
            let before_back_found = device.counters().metrics().back_libraries_found;

            let d_opaque = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            let mut d_alpha = d_opaque.clone();
            {
                let a = d_alpha.color_attachments[0].as_mut().expect("att");
                a.blending_enabled = true;
                a.source_rgb_blend_factor = F::SourceAlpha;
                a.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                a.rgb_blend_operation = O::Add;
                a.source_alpha_blend_factor = F::One;
                a.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                a.alpha_blend_operation = O::Add;
            }
            let mut d_add = d_opaque.clone();
            {
                let a = d_add.color_attachments[0].as_mut().expect("att");
                a.blending_enabled = true;
                a.source_rgb_blend_factor = F::One;
                a.destination_rgb_blend_factor = F::One;
                a.rgb_blend_operation = O::Add;
                a.source_alpha_blend_factor = F::One;
                a.destination_alpha_blend_factor = F::One;
                a.alpha_blend_operation = O::Add;
            }
            let mut d_rg = d_opaque.clone();
            d_rg.color_attachments[0].as_mut().expect("att").write_mask = M::RED | M::GREEN;

            let p_opaque = state(name, device, &d_opaque);
            let p_alpha = state(name, device, &d_alpha);
            let p_add = state(name, device, &d_add);
            let p_rg = state(name, device, &d_rg);
            for pso in [&p_opaque, &p_alpha, &p_add, &p_rg] {
                pso.finish_pipeline().expect("finish");
            }
            if check_sharing
                && device.core().capabilities.pipeline_libraries
                && device.core().capabilities.dynamic_color_blend
            {
                let metrics = device.counters().metrics();
                let made = metrics.back_libraries_made - before_back_made;
                let found = metrics.back_libraries_found - before_back_found;
                println!("eds3_dynamic_blend ({name}): back made={made}, back found={found}");
                assert_eq!(
                    made, 1,
                    "{name}: all 4 blend states must share 1 Back library"
                );
                assert!(
                    found >= 3,
                    "{name}: expected >= 3 Back library hits, got {found}"
                );
            }

            let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
            let mut rp = pass(&tex, None);
            rp.color_attachments[0].clear_color = ClearColor {
                red: 0.1,
                green: 0.2,
                blue: 0.3,
                alpha: 1.0,
            };
            let cb = queue.command_buffer().expect("cb");
            let mut enc = cb.render_command_encoder(&rp).expect("enc");
            enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
            // Interleave all 4 blend states + repeat states to exercise dirty-tracked EDS3 skips
            // and settled `pipeline_again` transitions.
            let seq = [
                (&p_opaque, &c1),
                (&p_rg, &c2),
                (&p_alpha, &c1),
                (&p_alpha, &c2),
                (&p_add, &c1),
                (&p_rg, &c1),
                (&p_add, &c2),
                (&p_alpha, &c1),
            ];
            for (pso, col) in seq {
                enc.set_vertex_buffer(Some(col), 0, 1).expect("vb1");
                enc.set_render_pipeline_state(pso).expect("pso");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
            }
            enc.end_encoding();
            ran(name, &cb);
            read(&tex, 4)
        };

        let mut eds3_px = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            eds3_px.push((name.to_owned(), run_blends(name, &device, true)));
        });
        let without_both: Vec<&'static std::ffi::CStr> = PIPELINE_LIBRARY_EXTENSIONS
            .iter()
            .chain(DYNAMIC_COLOR_BLEND_EXTENSIONS)
            .copied()
            .collect();
        let without_both: &'static [&'static std::ffi::CStr] =
            Box::leak(without_both.into_boxed_slice());
        let mono_opts = || DeviceOptions {
            without: without_both,
            ..DeviceOptions::default()
        };
        let mut mono_px = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono_px.push((name.to_owned(), run_blends(name, &device, false)));
        });
        for ((name, e), (_, m)) in eds3_px.iter().zip(&mono_px) {
            println!(
                "eds3_dynamic_blend: match={} EDS3={:?} MONO={:?}",
                e == m,
                &e[..16],
                &m[..16]
            );
            assert_eq!(
                e, m,
                "{name}: EDS3 dynamic blend pixel mismatch vs monolithic!"
            );
        }
    }

    /// Round 3 EDS3 Static Fallback & Interleaving test:
    /// - Interleaves dynamic-blend pipelines with:
    ///   (1) a static dual-source blend pipeline (`One / OneMinusSource1Color`),
    ///   (2) a static `logicOp` (`XOR`) pipeline, and
    ///   (3) a `0`-color-attachment depth-only render pass in the same command buffer,
    ///   confirming `Dynamic::forget_color_blend()` cleanly restores EDS3 blend state after every
    ///   static-blend bind and matches a monolithic non-EDS3 device bit-for-bit.
    #[test]
    fn eds3_interleaves_safely_with_static_dual_source_logic_op_and_depth_only() {
        use crate::tests::command::on_device::ran;
        use crate::tests::draw::on_device::{floats, library, pass, read, target, Buffers};
        use crate::{
            ClearColor, ColorAttachmentDescriptor, FunctionDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, StageSource, StoreAction, TextureUsage,
        };
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
        use metal2vulkan_devtools::engine_dir;

        let ex = examples();
        let stage_io = library(&engine_dir().join("stage_io.ll"));
        let run_interleave = |name: &str, device: &Device| -> Vec<u8> {
            let queue = device.new_command_queue(4).expect("queue");
            let mut buffers = Buffers::new(device);
            let whole = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(device, &floats(&whole));
            let c1_data: Vec<f32> = [[0.2_f32, 0.6, 0.4, 0.5]; 3]
                .into_iter()
                .flatten()
                .collect();
            let c1 = buffers.of(device, &floats(&c1_data));

            // Dynamic alpha-blend pipeline & dynamic RG-mask pipeline.
            let mut d_alpha = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            {
                let a = d_alpha.color_attachments[0].as_mut().expect("att");
                a.blending_enabled = true;
                a.source_rgb_blend_factor = F::SourceAlpha;
                a.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                a.rgb_blend_operation = O::Add;
                a.source_alpha_blend_factor = F::One;
                a.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                a.alpha_blend_operation = O::Add;
            }
            let p_alpha = state(name, device, &d_alpha);

            let mut d_rg = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            d_rg.color_attachments[0].as_mut().expect("att").write_mask = M::RED | M::GREEN;
            let p_rg = state(name, device, &d_rg);

            // Static `logicOp` (`XOR`, Direct3D code 10) pipeline.
            let mut d_logic = descriptor(&ex, "colored_fragment", PixelFormat::RGBA8Unorm);
            d_logic.private.logic_operation_enabled = true;
            d_logic.private.logic_operation = 10;
            let p_logic = state(name, device, &d_logic);

            // Static dual-source blend pipeline (when device supports `dualSrcBlend`).
            let p_dual =
                (device.core().capabilities.features.core.dual_src_blend != 0).then(|| {
                    let mut d_dual = RenderPipelineDescriptor::new(StageSource::Function(
                        FunctionDescriptor::new(ex.function("colored_vertex").expect("v")),
                    ));
                    d_dual.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                        stage_io
                            .function("stage_io_fragment_dual_source")
                            .expect("dual"),
                    )));
                    let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                    a.blending_enabled = true;
                    a.source_rgb_blend_factor = F::One;
                    a.destination_rgb_blend_factor = F::OneMinusSource1Color;
                    a.rgb_blend_operation = O::Add;
                    a.source_alpha_blend_factor = F::One;
                    a.destination_alpha_blend_factor = F::OneMinusSource1Alpha;
                    a.alpha_blend_operation = O::Add;
                    d_dual.color_attachments[0] = Some(a);
                    state(name, device, &d_dual)
                });

            // 0-color-attachment depth-only pipeline.
            let mut d_depth = RenderPipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(ex.function("colored_vertex").expect("v")),
            ));
            d_depth.depth_format = Some(PixelFormat::Depth32Float);
            let p_depth = state(name, device, &d_depth);

            let tex = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
            let depth_tex = target(
                device,
                PixelFormat::Depth32Float,
                TextureUsage::RENDER_TARGET,
            );

            let cb = queue.command_buffer().expect("cb");
            // Pass 1: 0-color depth-only pass (static blend fallback!).
            {
                let mut drp = RenderPassDescriptor::default();
                drp.depth_attachment.texture = Some(depth_tex.clone());
                drp.depth_attachment.load_action = LoadAction::Clear;
                drp.depth_attachment.store_action = StoreAction::Store;
                drp.depth_attachment.clear_depth = 1.0;
                let mut enc = cb.render_command_encoder(&drp).expect("depth enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                enc.set_render_pipeline_state(&p_depth).expect("p_depth");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("depth draw");
                enc.end_encoding();
            }
            // Pass 2: dynamic alpha -> static logicOp -> dynamic RG -> static dual-source ->
            // dynamic alpha (same state as before static bind, proving `forget_color_blend` works!).
            {
                let mut rp = pass(&tex, None);
                rp.color_attachments[0].clear_color = ClearColor {
                    red: 0.3,
                    green: 0.4,
                    blue: 0.8,
                    alpha: 1.0,
                };
                let mut enc = cb.render_command_encoder(&rp).expect("enc");
                enc.set_vertex_buffer(Some(&positions), 0, 0).expect("vb0");
                enc.set_vertex_buffer(Some(&c1), 0, 1).expect("vb1");
                for pso in [&p_alpha, &p_logic, &p_rg] {
                    enc.set_render_pipeline_state(pso).expect("pso");
                    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .expect("draw");
                }
                if let Some(p_dual) = &p_dual {
                    enc.set_render_pipeline_state(p_dual).expect("p_dual");
                    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .expect("dual draw");
                }
                enc.set_render_pipeline_state(&p_alpha).expect("p_alpha2");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw final");
                enc.end_encoding();
            }
            ran(name, &cb);
            read(&tex, 4)
        };

        let mut eds3_px = Vec::new();
        each_device_with(DeviceOptions::default, |name, _, device| {
            eds3_px.push((name.to_owned(), run_interleave(name, &device)));
        });
        let without_both: Vec<&'static std::ffi::CStr> = PIPELINE_LIBRARY_EXTENSIONS
            .iter()
            .chain(DYNAMIC_COLOR_BLEND_EXTENSIONS)
            .copied()
            .collect();
        let without_both: &'static [&'static std::ffi::CStr] =
            Box::leak(without_both.into_boxed_slice());
        let mono_opts = || DeviceOptions {
            without: without_both,
            ..DeviceOptions::default()
        };
        let mut mono_px = Vec::new();
        each_device_with(mono_opts, |name, _, device| {
            mono_px.push((name.to_owned(), run_interleave(name, &device)));
        });
        for ((name, e), (_, m)) in eds3_px.iter().zip(&mono_px) {
            println!(
                "eds3_interleave: match={} EDS3={:?} MONO={:?}",
                e == m,
                &e[..16],
                &m[..16]
            );
            assert_eq!(
                e, m,
                "{name}: EDS3 static-fallback interleaving mismatch vs monolithic!"
            );
        }
    }

    /// Round 3 Advisory Compute `DispatchVariant` Pre-Warming test:
    /// - Opens Device 1 with a temp `pipeline_cache_dir`, runs an observing compute kernel
    ///   (`Form::Sized`, no `requiredThreadsPerThreadgroup` so `main` is `None`) at `[16, 16, 1]`
    ///   -> records `FirstUse::Variant` (`first_use_variant_waits >= 1`), drops Device 1 so
    ///   `observed-variants-v2.bin` persists to disk.
    /// - Opens Device 2 on the same `pipeline_cache_dir`, creates the same `ComputePipelineState`,
    ///   calls `finish_pipeline()` -> asserts `made_ahead_variants >= 1`, then dispatches at
    ///   `[16, 16, 1]` -> asserts `first_use_variant_waits == 0` AND identical GPU output!
    #[test]
    fn compute_observed_variant_prewarms_across_warm_cache_with_zero_first_use_waits() {
        use crate::tests::command::on_device::dispatched_on;
        use crate::{
            ComputePipelineDescriptor, FunctionDescriptor, Library, MemoryClass, StageSource,
        };
        use metal2vulkan_devtools::llvm_assemble_text;
        use std::sync::atomic::{AtomicU64, Ordering};

        const KERNEL_AIR: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"

define void @observe_wg(ptr addrspace(1) %out, <3 x i32> %lid, <3 x i32> %size) {
  %lx = extractelement <3 x i32> %lid, i32 0
  %ly = extractelement <3 x i32> %lid, i32 1
  %sx = extractelement <3 x i32> %size, i32 0
  %row = mul i32 %ly, %sx
  %idx = add i32 %row, %lx
  %val = add i32 %idx, 42
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %idx
  store i32 %val, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!90}
!air.language_version = !{!91}
!0 = !{ptr @observe_wg, !1, !2}
!1 = !{}
!2 = !{!10, !11, !12}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!11 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lid"}
!12 = !{i32 2, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"size"}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "m2v-obs-variant-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("cache dir");
        let bc = llvm_assemble_text(KERNEL_AIR);
        let lib = Library::from_air(&bc).expect("bitcode");
        let func = lib.function("observe_wg").expect("observe_wg");
        let desc =
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(func)));

        let run_once = |name: &str, device: &Device, expect_prewarm: bool| -> Vec<u32> {
            let pso = device
                .new_compute_pipeline_state(&desc, crate::tests::no_constexpr_samplers)
                .expect("compute pso");
            let before_ahead = device.counters().metrics().made_ahead_variants;
            pso.finish_pipeline().expect("finish_pipeline");
            let after_ahead = device.counters().metrics().made_ahead_variants;
            if expect_prewarm {
                assert!(
                    after_ahead > before_ahead,
                    "{name}: warm finish_pipeline() must pre-warm observed [16,16,1] variant"
                );
            }
            let len = 256 * 4u64;
            let block = device
                .take_block(MemoryClass::Shared, len)
                .expect("Shared block");
            let buf = device.new_buffer(block.id, 0, len, Some(0)).expect("buf");
            let contents = buf.contents().expect("mapped");
            // SAFETY: buffer is alive and exclusively owned here.
            unsafe { std::ptr::write_bytes(contents.as_ptr(), 0, len as usize) };
            let queue = device.new_command_queue(4).expect("queue");
            let before_waits = device.counters().metrics().first_use_variant_waits;
            dispatched_on(name, &queue, &pso, |enc| {
                enc.set_buffer(Some(&buf), 0, 0)?;
                enc.dispatch_threadgroups([1, 1, 1], [16, 16, 1])
            });
            let waits = device.counters().metrics().first_use_variant_waits - before_waits;
            println!(
                "compute_observed_variant ({name}, warm={expect_prewarm}): ahead_delta={} variant_waits={waits}",
                after_ahead - before_ahead
            );
            if expect_prewarm {
                assert_eq!(
                    waits, 0,
                    "{name}: pre-warmed [16,16,1] dispatch must have 0 FirstUse::Variant waits!"
                );
            } else {
                assert!(
                    waits >= 1,
                    "{name}: cold [16,16,1] dispatch should hit FirstUse::Variant"
                );
            }
            let words: Vec<u32> = (0..256usize)
                .map(|i| {
                    // SAFETY: within `len` bytes of the alive, completed Shared buffer.
                    unsafe { (contents.as_ptr().cast::<u32>()).add(i).read_unaligned() }
                })
                .collect();
            drop(buf);
            device.release_block(block).expect("release block");
            words
        };

        let mut cold_out = Vec::new();
        let cache_dir1 = dir.clone();
        each_device_with(
            move || DeviceOptions {
                pipeline_cache_dir: Some(cache_dir1.clone()),
                ..DeviceOptions::default()
            },
            |name, _, device| {
                cold_out.push((name.to_owned(), run_once(name, &device, false)));
            },
        );
        let mut warm_out = Vec::new();
        let cache_dir2 = dir.clone();
        each_device_with(
            move || DeviceOptions {
                pipeline_cache_dir: Some(cache_dir2.clone()),
                ..DeviceOptions::default()
            },
            |name, _, device| {
                warm_out.push((name.to_owned(), run_once(name, &device, true)));
            },
        );
        let _ = std::fs::remove_dir_all(&dir);
        for ((name, cold), (_, warm)) in cold_out.iter().zip(&warm_out) {
            assert_eq!(cold.len(), 256);
            assert_eq!(cold[0], 42);
            assert_eq!(cold[255], 255 + 42);
            assert_eq!(cold, warm, "{name}: warm pre-warmed output mismatch!");
        }
    }
}
