//! GPU vertex-cache probing on wgpu: draws index patterns while counting
//! vertex shader invocations with pipeline-statistics queries, so cache
//! behavior can be observed rather than modeled. See the vcachetester binary
//! docs for the modes.
#![cfg(feature = "tester")]

use gltfpack::fast_obj::read_obj;
use optimesh::vcacheoptimizer::{optimize_vertex_cache, optimize_vertex_cache_fifo};

/// The vertex payload carries five interpolated attributes so the shader has a
/// realistic output weight per vertex, closer to a production vertex shader.
const SHADER: &str = "
struct Payload {
    @builtin(position) position: vec4f,
    @location(0) v0: vec4f,
    @location(1) v1: vec4f,
    @location(2) v2: vec4f,
    @location(3) v3: vec4f,
    @location(4) v4: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Payload {
    let i = index % 3u;
    var out: Payload;
    out.v0 = vec4f(0.0);
    out.v1 = vec4f(1.0);
    out.v2 = vec4f(2.0);
    out.v3 = vec4f(3.0);
    out.v4 = vec4f(4.0);
    out.position = vec4f(f32(i != 0u), f32(i != 2u), 0.0, 1.0);
    return out;
}

@fragment
fn ps(in: Payload) -> @location(0) vec4f {
    return in.v0 + in.v1 + in.v2 + in.v3 + in.v4;
}
";

/// One adapter's query machinery: a trivial pipeline, an offscreen target,
/// and a single-slot vertex-shader-invocations query.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    target: wgpu::TextureView,
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl Gpu {
    /// Builds the query pipeline and offscreen target on `adapter`. None if the
    /// device cannot be created (for example without pipeline-statistics
    /// queries).
    fn new(adapter: &wgpu::Adapter) -> Option<Gpu> {
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vcachetester"),
                required_features: wgpu::Features::PIPELINE_STATISTICS_QUERY,
                ..Default::default()
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("ps"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::PipelineStatistics(
                wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS,
            ),
            count: 1,
        });

        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Some(Gpu {
            device,
            queue,
            pipeline,
            target: texture.create_view(&Default::default()),
            queries,
            resolve,
            readback,
        })
    }

    /// Draws `indices` once and returns the number of vertex shader
    /// invocations the driver reports.
    fn query_vs_invocations(&self, indices: &[u32]) -> u64 {
        if indices.is_empty() {
            return 0;
        }

        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            },
        );

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.begin_pipeline_statistics_query(&self.queries, 0);
            pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
            pass.end_pipeline_statistics_query();
        }
        encoder.resolve_query_set(&self.queries, 0..1, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, 8);
        self.queue.submit([encoder.finish()]);

        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).expect("map callback delivers");
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map completes").expect("readback maps");

        let value = u64::from_le_bytes(
            slice.get_mapped_range()[..8]
                .try_into()
                .expect("8-byte counter"),
        );
        self.readback.unmap();
        value
    }
}

/// A rectangular region of a `width`-cell grid, in cell coordinates.
#[derive(Clone, Copy)]
struct GridSpan {
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    width: u32,
}

/// Appends a strip-order traversal of a grid row band, optionally preceded by
/// a degenerate prefetch strip that warms the cache with the top row.
fn strip_gen(indices: &mut Vec<u32>, span: GridSpan, prefetch: bool) {
    if prefetch {
        for x in span.x0..span.x1 {
            indices.push(x);
            indices.push(x);
            indices.push(x + 1);
        }
    }

    let row = span.width + 1;
    for y in span.y0..span.y1 {
        for x in span.x0..span.x1 {
            indices.push(row * y + x);
            indices.push(row * (y + 1) + x);
            indices.push(row * y + (x + 1));

            indices.push(row * y + (x + 1));
            indices.push(row * (y + 1) + x);
            indices.push(row * (y + 1) + (x + 1));
        }
    }
}

/// Splits the grid into vertical bands sized to the assumed cache so each band
/// strips within cache capacity.
fn grid_gen(indices: &mut Vec<u32>, span: GridSpan, cache_size: u32, prefetch: bool) {
    if span.x1 - span.x0 + 1 < cache_size {
        let prefetch_strip = 2 * (span.x1 - span.x0) + 1 > cache_size && prefetch;
        strip_gen(indices, span, prefetch_strip);
    } else {
        let xm = span.x0 + cache_size - 2;
        grid_gen(indices, GridSpan { x1: xm, ..span }, cache_size, prefetch);
        grid_gen(indices, GridSpan { x0: xm, ..span }, cache_size, prefetch);
    }
}

/// Sweeps assumed cache sizes and prints each strategy's transform rate; the
/// rates drop to ~1 when the assumed size matches the hardware.
fn inspect_cache(gpu: &Gpu) {
    let max_cache_size = 200u32;
    let grid_size = 100u32;

    for cache_size in 3..=max_cache_size {
        let span = GridSpan {
            x0: 0,
            x1: grid_size,
            y0: 0,
            y1: grid_size,
            width: grid_size,
        };

        let mut grid1 = Vec::new();
        grid_gen(&mut grid1, span, cache_size, true);

        let mut grid2 = Vec::new();
        grid_gen(&mut grid2, span, cache_size, false);

        // A plain indexed grid (band size above the grid width avoids striping
        // and degenerate triangles), then optimized for FIFO/LRU caches.
        let vertex_count = ((grid_size + 1) * (grid_size + 1)) as usize;
        let mut base = Vec::new();
        grid_gen(&mut base, span, grid_size * 4, false);

        let mut grid3 = vec![0u32; base.len()];
        optimize_vertex_cache_fifo(&mut grid3, &base, vertex_count, cache_size);

        let mut grid4 = vec![0u32; base.len()];
        optimize_vertex_cache(&mut grid4, &base, vertex_count);

        let ideal = ((grid_size + 1) * (grid_size + 1)) as f64;
        println!(
            "{}, {:.6}, {:.6}, {:.6}, {:.6}",
            cache_size,
            gpu.query_vs_invocations(&grid1) as f64 / ideal,
            gpu.query_vs_invocations(&grid2) as f64 / ideal,
            gpu.query_vs_invocations(&grid3) as f64 / ideal,
            gpu.query_vs_invocations(&grid4) as f64 / ideal
        );
    }
}

/// Parses one sequence argument: `N`, `A-B` (inclusive range, either
/// direction), `N*K` (N repeated K times), or `WxH` (a prefetch strip grid).
fn parse_range(arg: &str, indices: &mut Vec<u32>) -> bool {
    let digits = arg.chars().take_while(|c| c.is_ascii_digit()).count();
    let Ok(i0) = arg[..digits].parse::<u32>() else {
        return false;
    };
    let rest = &arg[digits..];

    match rest.chars().next() {
        None => {
            indices.push(i0);
            true
        }
        Some('-') => {
            let Ok(i1) = rest[1..].parse::<u32>() else {
                return false;
            };
            if i0 < i1 {
                indices.extend(i0..=i1);
            } else {
                indices.extend((i1..=i0).rev());
            }
            true
        }
        Some('*') => {
            let Ok(count) = rest[1..].parse::<u32>() else {
                return false;
            };
            count != 0 && {
                indices.extend(std::iter::repeat_n(i0, count as usize));
                true
            }
        }
        Some('x') => {
            let Ok(i1) = rest[1..].parse::<u32>() else {
                return false;
            };
            strip_gen(
                indices,
                GridSpan {
                    x0: 0,
                    x1: i0,
                    y0: 0,
                    y1: i1,
                    width: i0,
                },
                true,
            );
            true
        }
        _ => false,
    }
}

/// Draws an explicit index sequence and infers, per index, whether it was
/// transformed or served from the cache, by drawing growing prefixes and
/// bisecting ambiguous triangles with repeated-index probes.
fn test_cache_sequence(gpu: &Gpu, args: &[String]) {
    let mut ib: Vec<u32> = Vec::new();

    for arg in args {
        if !parse_range(arg, &mut ib) {
            println!("Unrecognized index range: {arg}");
            return;
        }
    }

    ib.truncate(ib.len() - ib.len() % 3);

    let mut xformed = vec![false; ib.len()];

    for i in (0..ib.len()).step_by(3) {
        let inv0 = if i == 0 {
            0
        } else {
            gpu.query_vs_invocations(&ib[..i])
        };
        let inv1 = gpu.query_vs_invocations(&ib[..i + 3]);

        assert!(
            inv0 <= inv1 && inv0 + 3 >= inv1,
            "invocations grow by 0..=3 per triangle"
        );

        match inv1 - inv0 {
            0 => {}
            3 => {
                xformed[i] = true;
                xformed[i + 1] = true;
                xformed[i + 2] = true;
            }
            diff => {
                let (a, b, c) = (ib[i], ib[i + 1], ib[i + 2]);

                ib[i] = a;
                ib[i + 1] = a;
                ib[i + 2] = a;
                let inva = gpu.query_vs_invocations(&ib[..i + 3]);

                ib[i + 1] = b;
                ib[i + 2] = b;
                let invb = gpu.query_vs_invocations(&ib[..i + 3]);

                ib[i + 2] = c;
                let invc = gpu.query_vs_invocations(&ib[..i + 3]);

                assert!(inv0 <= inva && inva <= inv1);
                assert!(inv0 <= invb && invb <= inv1);
                assert!(inv0 <= invc && invc <= inv1);

                if diff == 1 && a == c && inva == inv1 && invb == inv0 && invc == inv1 {
                    // Repeating the first index reads as one transform of it;
                    // only the closing index actually ran.
                    xformed[i + 2] = true;
                } else {
                    assert!(inva <= invb && invb <= invc);
                    xformed[i] = inva == inv0 + 1;
                    xformed[i + 1] = invb == inva + 1;
                    xformed[i + 2] = invc == invb + 1;
                }
            }
        }
    }

    let xformed_total = xformed.iter().filter(|&&x| x).count() as u64;

    print!("// Sequence: {} indices", ib.len());
    for (i, &index) in ib.iter().enumerate() {
        if i % 12 == 0 {
            print!("\n// {:3}*3:", i / 3);
        }
        if xformed[i] {
            print!(" {index:3}*");
        } else {
            print!(" {index:3} ");
        }
    }
    println!();

    // An index is still cached at the end if appending a degenerate triangle
    // of it adds no invocations.
    let mut cached: Vec<u32> = Vec::new();
    for i in 0..ib.len() {
        let index = ib[i];
        let inv0 = gpu.query_vs_invocations(&ib);

        ib.push(index);
        ib.push(index);
        ib.push(index);
        let inv1 = gpu.query_vs_invocations(&ib);
        ib.truncate(ib.len() - 3);

        if inv1 == inv0 {
            cached.push(index);
        }
    }
    cached.sort_unstable();
    cached.dedup();

    print!("// Cached  :");
    for index in &cached {
        print!(" {index}");
    }
    println!(" ({})", cached.len());

    let invocations = gpu.query_vs_invocations(&ib);
    println!("// Invocations: {invocations}");

    assert_eq!(
        xformed_total, invocations,
        "per-index inference sums to the total"
    );
}

/// Measures OBJ meshes' transformed vertex ratios: raw and LRU-optimized
/// (plus FIFO at sizes 12..=24), or aggregate ATVR with `--stat`.
fn test_cache_meshes(gpu: &Gpu, args: &[String]) {
    let stat = args.iter().any(|a| a == "--stat");

    let mut atvr_sum = 0f64;
    let mut atvr_count = 0f64;
    let mut total_invocations = 0u64;
    let mut total_vertices = 0u64;

    for path in args.iter().filter(|a| *a != "--stat") {
        let Ok(input) = std::fs::read(path) else {
            println!("Error loading {path}: file not found");
            continue;
        };
        let obj = read_obj(&input, Some(path));

        // Fan-triangulated position indices only.
        let mut ib1: Vec<u32> = Vec::new();
        let mut index_offset = 0usize;
        for &fv in &obj.face_vertices {
            if fv <= 2 {
                index_offset += fv as usize;
                continue;
            }
            for j in 0..fv as usize {
                if j >= 3 {
                    let i0 = ib1[ib1.len() - 3];
                    let i1 = ib1[ib1.len() - 1];
                    ib1.push(i0);
                    ib1.push(i1);
                }
                ib1.push(obj.indices[index_offset + j].p);
            }
            index_offset += fv as usize;
        }

        let vertex_count = obj.positions.len() / 3;

        let invocations1 = gpu.query_vs_invocations(&ib1);

        if stat {
            let mut ib2 = vec![0u32; ib1.len()];
            optimize_vertex_cache(&mut ib2, &ib1, vertex_count);

            let invocations = gpu.query_vs_invocations(&ib2);

            atvr_sum += invocations as f64 / vertex_count as f64;
            atvr_count += 1.0;
            total_invocations += invocations;
            total_vertices += vertex_count as u64;
        } else {
            println!(
                "{path}: baseline    {:.6}",
                invocations1 as f64 / vertex_count as f64
            );

            let mut ib3 = vec![0u32; ib1.len()];
            optimize_vertex_cache(&mut ib3, &ib1, vertex_count);
            println!(
                "{path}: forsyth     {:.6}",
                gpu.query_vs_invocations(&ib3) as f64 / vertex_count as f64
            );

            for cache_size in 12..=24 {
                let mut ib2 = vec![0u32; ib1.len()];
                optimize_vertex_cache_fifo(&mut ib2, &ib1, vertex_count, cache_size);
                println!(
                    "{path}: tipsify({cache_size}) {:.6}",
                    gpu.query_vs_invocations(&ib2) as f64 / vertex_count as f64
                );
            }
        }
    }

    if stat {
        println!(
            "ATVR: average {:.6} cumulative {:.6}; {} vertices",
            atvr_sum / atvr_count,
            total_invocations as f64 / total_vertices as f64,
            total_vertices
        );
    }
}

/// Enumerates adapters and runs the selected mode on each capable one.
pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);

    let mut probed = 0;
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();

        // Software rasterizers say nothing about hardware caches.
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        if !adapter
            .features()
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
        {
            continue;
        }

        println!(
            "// GPU {index}: {} ({:?}, Vendor {:04x} Device {:04x})",
            info.name, info.backend, info.vendor, info.device
        );

        let Some(gpu) = Gpu::new(adapter) else {
            println!("// GPU {index}: device creation failed");
            continue;
        };
        probed += 1;

        if args.is_empty() {
            inspect_cache(&gpu);
        } else if args[0] == "--" {
            test_cache_sequence(&gpu, &args[1..]);
        } else {
            test_cache_meshes(&gpu, &args);
        }
    }

    if probed == 0 {
        println!("// no adapters with pipeline statistics support found");
    }
}
