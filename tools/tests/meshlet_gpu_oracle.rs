//! GPU differential test for the meshlet decoder: encodes a batch of meshlets
//! with the library's encoder, decodes them on the GPU via the WGSL shader,
//! and asserts the GPU output matches the library's CPU decoder byte for byte.
//!
//! Behind the `tester` feature (it pulls in wgpu); skips when no GPU or
//! software adapter is available, so it is safe to run anywhere.
#![cfg(feature = "tester")]

use meshopt_tools::meshletgpu::{Descriptor, Gpu};
use optimesh::meshletcodec::{decode_meshlet_raw, encode_meshlet, encode_meshlet_bound};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Generates one meshlet, alternating between the common cache-optimized case
/// (increasing indices with small deltas) and fully random indices, so both
/// vertex-encoding branches are exercised.
fn random_meshlet(rng: &mut ChaCha8Rng) -> (Vec<u32>, Vec<u8>) {
    let vertex_count = rng.gen_range(1usize..=256);
    let triangle_count = rng.gen_range(0usize..=256);

    let vertices: Vec<u32> = if rng.gen_bool(0.5) {
        let mut v = Vec::with_capacity(vertex_count);
        let mut acc = rng.gen_range(0u32..1000);
        for _ in 0..vertex_count {
            v.push(acc);
            acc = acc.wrapping_add(rng.gen_range(0u32..2000));
        }
        v
    } else {
        (0..vertex_count).map(|_| rng.gen()).collect()
    };

    let triangles: Vec<u8> = (0..triangle_count * 3)
        .map(|_| rng.gen_range(0..vertex_count) as u8)
        .collect();

    (vertices, triangles)
}

/// Encodes a batch of random meshlets, decodes them on the GPU, and checks the
/// result against the CPU decoder element by element.
#[test]
fn meshlet_gpu_decode_matches_cpu() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("note: no GPU or software adapter available; meshlet GPU decode test skipped");
        return;
    };
    eprintln!("meshlet GPU decode: {}", gpu.backend());

    let mut rng = ChaCha8Rng::seed_from_u64(20260711);

    let mut stream: Vec<u8> = Vec::new();
    let mut descriptors: Vec<Descriptor> = Vec::new();
    // The CPU reference, laid out exactly like the GPU output: each meshlet's
    // vertices followed by its triangles at its output offset.
    let mut expected: Vec<u32> = Vec::new();
    let mut output_len = 0usize;

    let meshlet_count = 4096;
    for _ in 0..meshlet_count {
        let (vertices, triangles) = random_meshlet(&mut rng);
        let vertex_count = vertices.len();
        let triangle_count = triangles.len() / 3;

        // Encode into the shared stream.
        let mut buffer = vec![0u8; encode_meshlet_bound(vertex_count, triangle_count)];
        let encoded_size = encode_meshlet(
            &mut buffer,
            &vertices,
            vertex_count,
            &triangles,
            triangle_count,
        );
        assert!(encoded_size > 0, "meshlet encodes");

        let stream_offset = stream.len() as u32;
        stream.extend_from_slice(&buffer[..encoded_size]);

        // CPU decode into the expected layout.
        let mut cpu_vertices = vec![0u32; vertex_count];
        let mut cpu_triangles = vec![0u32; triangle_count];
        decode_meshlet_raw(
            &mut cpu_vertices,
            &mut cpu_triangles,
            vertex_count,
            triangle_count,
            &buffer[..encoded_size],
        )
        .expect("cpu decode");

        let output_offset = output_len as u32;
        expected.extend_from_slice(&cpu_vertices);
        expected.extend_from_slice(&cpu_triangles);
        output_len += vertex_count + triangle_count;

        descriptors.push(Descriptor {
            stream_offset,
            output_offset,
            encoded_size: encoded_size as u32,
            vertex_count: vertex_count as u32,
            triangle_count: triangle_count as u32,
        });
    }

    let gpu_output = gpu.decode(&stream, &descriptors, output_len);
    assert_eq!(gpu_output.len(), expected.len(), "output length");

    // Report the first mismatch with its meshlet for a legible failure.
    for (i, desc) in descriptors.iter().enumerate() {
        let base = desc.output_offset as usize;
        let vc = desc.vertex_count as usize;
        let tc = desc.triangle_count as usize;

        for j in 0..vc + tc {
            let (g, e) = (gpu_output[base + j], expected[base + j]);
            assert_eq!(
                g,
                e,
                "meshlet {i} ({vc} vtx, {tc} tri): {} element {} differs (gpu {g:#010x} != cpu {e:#010x})",
                if j < vc { "vertex" } else { "triangle" },
                if j < vc { j } else { j - vc }
            );
        }
    }
}
