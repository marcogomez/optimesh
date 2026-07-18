//! A portable GPU meshlet decoder: dispatches the WGSL companion to
//! encode_meshlet on wgpu (Vulkan/DX12/Metal/software) and reads the decoded
//! vertex and triangle indices back. It exists to exercise and verify the
//! reference GPU decode path against the library's CPU decoder; the shader
//! itself is meant as a starting point for applications.

#![cfg(feature = "tester")]

use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("meshletdec.wgsl");

/// One meshlet's placement in the concatenated input stream and the output
/// buffer. Byte offsets and counts are in the stream's own units; the output
/// region is `[output_offset, output_offset + vertex_count + triangle_count)`.
pub struct Descriptor {
    pub stream_offset: u32,
    pub output_offset: u32,
    pub encoded_size: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// A compute device with the meshlet-decode pipeline loaded.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    backend: String,
}

impl Gpu {
    /// Picks a compute adapter (preferring real hardware over a software
    /// rasterizer) and builds the pipeline. None if no adapter is available.
    pub fn new() -> Option<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapters = instance.enumerate_adapters(wgpu::Backends::all());

        let adapter = adapters
            .iter()
            .find(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .or_else(|| adapters.first())?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("meshletdec"),
                ..Default::default()
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("meshletdec"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("meshletdec"),
            layout: None,
            module: &shader,
            entry_point: Some("decodeMeshlets"),
            compilation_options: Default::default(),
            cache: None,
        });

        let info = adapter.get_info();
        let backend = format!("{} ({:?})", info.name, info.backend);

        Some(Gpu {
            device,
            queue,
            pipeline,
            backend,
        })
    }

    /// A human-readable adapter name and backend.
    pub fn backend(&self) -> &str {
        &self.backend
    }

    /// Decodes every meshlet in `stream` per `descriptors`, returning an
    /// `output_len`-word buffer with each meshlet's vertices followed by its
    /// triangles at its output offset (triangles packed as `a | b<<8 | c<<16`).
    pub fn decode(&self, stream: &[u8], descriptors: &[Descriptor], output_len: usize) -> Vec<u32> {
        if descriptors.is_empty() || output_len == 0 {
            return vec![0; output_len];
        }

        // Pad to whole words plus slack so the shader's branchless 4-byte reads
        // near the end of the last meshlet stay in bounds.
        let mut stream_bytes = stream.to_vec();
        stream_bytes.resize(stream.len().next_multiple_of(4) + 16, 0);

        let stream_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stream"),
                contents: &stream_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let desc_words: Vec<u32> = descriptors
            .iter()
            .flat_map(|d| {
                [
                    d.stream_offset,
                    d.output_offset,
                    d.encoded_size,
                    d.vertex_count,
                    d.triangle_count,
                ]
            })
            .collect();
        let desc_bytes: Vec<u8> = desc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let desc_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("meshlets"),
                contents: &desc_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let output_bytes = (output_len * 4) as u64;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // 16-byte uniform: meshlet count plus padding.
        let config = [descriptors.len() as u32, 0u32, 0, 0];
        let config_bytes: Vec<u8> = config.iter().flat_map(|w| w.to_le_bytes()).collect();
        let config_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("config"),
                contents: &config_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: stream_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: desc_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: config_buffer.as_entire_binding(),
                },
            ],
        });

        let workgroups = (descriptors.len() as u32).div_ceil(32);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).expect("map callback delivers");
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map completes").expect("readback maps");

        let mapped = slice.get_mapped_range();
        let result: Vec<u32> = mapped
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4-byte word")))
            .collect();
        drop(mapped);
        readback.unmap();

        result
    }
}
