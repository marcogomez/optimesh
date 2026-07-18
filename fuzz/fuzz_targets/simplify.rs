//! Fuzzes the three simplifier entry points over small random meshes across a
//! range of simplification options, requiring the resulting index buffers (and
//! the updated vertex data for the in-place variant) to match the vendored C
//! reference exactly.
//!
//! Vertex data comes from a fixed xorshift generator rather than platform libc
//! rand(), so the same input bytes produce the same mesh everywhere.
#![no_main]
#![allow(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use optimesh::simplifier::{
    simplify, simplify_with_attributes, simplify_with_update, Attributes, AttributesMut,
    SimplifyTarget, VertexData, VertexDataMut, SIMPLIFY_LOCK_BORDER, SIMPLIFY_PERMISSIVE,
    SIMPLIFY_PRUNE, SIMPLIFY_SPARSE,
};

extern "C" {
    fn meshopt_simplify(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        target_index_count: usize,
        target_error: f32,
        options: u32,
        result_error: *mut f32,
    ) -> usize;
    fn meshopt_simplifyWithAttributes(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        vertex_attributes: *const f32,
        vertex_attributes_stride: usize,
        attribute_weights: *const f32,
        attribute_count: usize,
        vertex_lock: *const u8,
        target_index_count: usize,
        target_error: f32,
        options: u32,
        result_error: *mut f32,
    ) -> usize;
    fn meshopt_simplifyWithUpdate(
        indices: *mut u32,
        index_count: usize,
        vertex_positions: *mut f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        vertex_attributes: *mut f32,
        vertex_attributes_stride: usize,
        attribute_weights: *const f32,
        attribute_count: usize,
        vertex_lock: *const u8,
        target_index_count: usize,
        target_error: f32,
        options: u32,
        result_error: *mut f32,
    ) -> usize;
}

/// Runs one simplify configuration through the Rust and C paths and asserts the
/// surviving index count and the indices themselves match.
fn compare_simplify(label: &str, ib: &[u32], vb: &[f32], target_error: f32, options: u32) {
    let vertices = VertexData {
        positions: vb,
        count: 100,
        stride: 16,
    };
    let target = SimplifyTarget {
        target_index_count: 0,
        target_error,
        options,
    };

    let mut got = vec![0u32; ib.len()];
    let (got_n, _) = simplify(&mut got, ib, &vertices, &target);

    let mut want = vec![0u32; ib.len()];
    let want_n = unsafe {
        meshopt_simplify(
            want.as_mut_ptr(),
            ib.as_ptr(),
            ib.len(),
            vb.as_ptr(),
            100,
            16,
            0,
            target_error,
            options,
            std::ptr::null_mut(),
        )
    };

    assert_eq!(got_n, want_n, "{label}: result count");
    assert_eq!(got[..got_n], want[..want_n], "{label}: result indices");
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }

    let mut state = data[0] as u32 | 0x100;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % 10
    };
    let vb: Vec<f32> = (0..400).map(|_| next() as f32).collect();

    let index_count = (data.len() - 1).min(999) / 3 * 3;
    let ib: Vec<u32> = data[1..1 + index_count]
        .iter()
        .map(|&b| (b % 100) as u32)
        .collect();

    compare_simplify("error-bounded", &ib, &vb, 1e-1, 0);
    compare_simplify("unbounded", &ib, &vb, f32::MAX, 0);
    compare_simplify("lock-border", &ib, &vb, f32::MAX, SIMPLIFY_LOCK_BORDER);
    compare_simplify("sparse", &ib, &vb, f32::MAX, SIMPLIFY_SPARSE);
    compare_simplify("prune", &ib, &vb, f32::MAX, SIMPLIFY_PRUNE);
    compare_simplify("permissive", &ib, &vb, f32::MAX, SIMPLIFY_PERMISSIVE);

    // Attribute-aware simplification: the fourth float of each vertex is the
    // attribute channel, weighted 1.
    let weights = [1.0f32];
    let vertices = VertexData {
        positions: &vb,
        count: 100,
        stride: 16,
    };
    let attributes = Attributes {
        data: &vb[3..],
        stride: 16,
        weights: &weights,
        count: 1,
    };
    let target = SimplifyTarget {
        target_index_count: 0,
        target_error: f32::MAX,
        options: 0,
    };

    let mut got = vec![0u32; ib.len()];
    let (got_n, _) = simplify_with_attributes(&mut got, &ib, &vertices, &attributes, None, &target);

    let mut want = vec![0u32; ib.len()];
    let want_n = unsafe {
        meshopt_simplifyWithAttributes(
            want.as_mut_ptr(),
            ib.as_ptr(),
            ib.len(),
            vb.as_ptr(),
            100,
            16,
            vb.as_ptr().add(3),
            16,
            weights.as_ptr(),
            1,
            std::ptr::null(),
            0,
            f32::MAX,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(got_n, want_n, "attributes: result count");
    assert_eq!(got[..got_n], want[..want_n], "attributes: result indices");

    // The updating variant modifies everything in place; both sides must agree
    // on the surviving indices and the solved vertex data bit for bit. The
    // reference harness aliases positions and attributes in one buffer, which
    // exclusive borrows cannot express; both sides get disjoint buffers here.
    let mut got_ib = ib.clone();
    let mut got_vb = vb.clone();
    let mut got_attr = vb.clone();
    let (got_n, _) = {
        let mut vertices = VertexDataMut {
            positions: &mut got_vb,
            count: 100,
            stride: 16,
        };
        let mut attributes = AttributesMut {
            data: &mut got_attr[3..],
            stride: 16,
            weights: &weights,
            count: 1,
        };
        simplify_with_update(&mut got_ib, &mut vertices, &mut attributes, None, &target)
    };

    let mut want_ib = ib.clone();
    let mut want_vb = vb.clone();
    let mut want_attr = vb.clone();
    let want_n = unsafe {
        meshopt_simplifyWithUpdate(
            want_ib.as_mut_ptr(),
            want_ib.len(),
            want_vb.as_mut_ptr(),
            100,
            16,
            want_attr.as_mut_ptr().add(3),
            16,
            weights.as_ptr(),
            1,
            std::ptr::null(),
            0,
            f32::MAX,
            0,
            std::ptr::null_mut(),
        )
    };

    assert_eq!(got_n, want_n, "update: result count");
    assert_eq!(got_ib[..got_n], want_ib[..want_n], "update: result indices");
    let got_bits: Vec<u32> = got_vb.iter().map(|f| f.to_bits()).collect();
    let want_bits: Vec<u32> = want_vb.iter().map(|f| f.to_bits()).collect();
    assert_eq!(got_bits, want_bits, "update: solved positions");
});
