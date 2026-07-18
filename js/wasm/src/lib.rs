//! C-ABI exports for the JavaScript modules. The JS glue in `js/` expects a
//! fixed set of symbol names, argument orders, and an sbrk-based allocation
//! protocol; this crate provides that ABI over the pure-Rust library.
//!
//! Everything here is a raw-pointer boundary with untrusted-but-cooperative
//! JavaScript on the other side, so unlike the library crates this one is
//! unsafe FFI by nature; each export immediately reconstructs slices and hands
//! off to the safe Rust API.
#![allow(unsafe_code)]
#![allow(non_snake_case)]

use std::sync::atomic::{AtomicUsize, Ordering};

/// The JS protocol's bump allocator: positive increments reserve, negative
/// increments release (the glue resets with `sbrk(ptr - sbrk(0))`), and the
/// old break is returned. Wasm memory grows on demand.
#[no_mangle]
pub extern "C" fn sbrk(increment: isize) -> usize {
    static BREAK: AtomicUsize = AtomicUsize::new(0);

    extern "C" {
        // The linker places this symbol at the end of static data.
        static __heap_base: u8;
    }

    let base = unsafe { &__heap_base as *const u8 as usize };
    let current = match BREAK.load(Ordering::Relaxed) {
        0 => base,
        brk => brk,
    };

    let increment = (increment + 3) & !3;
    let next = (current as isize + increment) as usize;

    #[cfg(target_arch = "wasm32")]
    {
        const PAGE: usize = 64 * 1024;
        let heap_size = core::arch::wasm32::memory_size(0) * PAGE;
        if next > heap_size {
            let pages = (next - heap_size).div_ceil(PAGE);
            if core::arch::wasm32::memory_grow(0, pages) == usize::MAX {
                return usize::MAX;
            }
        }
    }

    BREAK.store(next, Ordering::Relaxed);
    current
}

/// Maps a vertex decode error to the numeric code the JS ABI returns.
#[cfg(feature = "decoder")]
fn error_code(error: optimesh::vertexcodec::DecodeError) -> i32 {
    use optimesh::vertexcodec::DecodeError;
    match error {
        DecodeError::Header => -1,
        DecodeError::BufferSize => -2,
        DecodeError::ExtraData => -3,
    }
}

/// Maps an index decode error to the numeric code the JS ABI returns.
#[cfg(feature = "decoder")]
fn index_error_code(error: optimesh::indexcodec::DecodeError) -> i32 {
    use optimesh::indexcodec::DecodeError;
    match error {
        DecodeError::Header => -1,
        DecodeError::BufferSize => -2,
        DecodeError::ExtraData => -3,
    }
}

/// Vertex and index decode exports, plus the vertex decode filters.
#[cfg(feature = "decoder")]
mod decoder {
    use super::{error_code, index_error_code};
    use optimesh::indexcodec::{decode_index_buffer, decode_index_sequence};
    use optimesh::vertexcodec::decode_vertex_buffer;
    use optimesh::vertexfilter::{
        decode_filter_color16, decode_filter_color8, decode_filter_exp, decode_filter_oct16,
        decode_filter_oct8, decode_filter_quat,
    };

    /// # Safety
    /// `destination` must hold `count * size` bytes and `buffer` `buffer_size`.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeVertexBuffer(
        destination: *mut u8,
        count: usize,
        size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32 {
        let destination = std::slice::from_raw_parts_mut(destination, count * size);
        let buffer = std::slice::from_raw_parts(buffer, buffer_size);
        match decode_vertex_buffer(destination, count, size, buffer) {
            Ok(()) => 0,
            Err(error) => error_code(error),
        }
    }

    /// # Safety
    /// `destination` must hold `count` indices of `size` (2 or 4) bytes.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeIndexBuffer(
        destination: *mut u8,
        count: usize,
        size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32 {
        let buffer = std::slice::from_raw_parts(buffer, buffer_size);
        let result = if size == 2 {
            decode_index_buffer(
                std::slice::from_raw_parts_mut(destination.cast::<u16>(), count),
                buffer,
            )
        } else {
            decode_index_buffer(
                std::slice::from_raw_parts_mut(destination.cast::<u32>(), count),
                buffer,
            )
        };
        match result {
            Ok(()) => 0,
            Err(error) => index_error_code(error),
        }
    }

    /// # Safety
    /// `destination` must hold `count` indices of `size` (2 or 4) bytes.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeIndexSequence(
        destination: *mut u8,
        count: usize,
        size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32 {
        let buffer = std::slice::from_raw_parts(buffer, buffer_size);
        let result = if size == 2 {
            decode_index_sequence(
                std::slice::from_raw_parts_mut(destination.cast::<u16>(), count),
                buffer,
            )
        } else {
            decode_index_sequence(
                std::slice::from_raw_parts_mut(destination.cast::<u32>(), count),
                buffer,
            )
        };
        match result {
            Ok(()) => 0,
            Err(error) => index_error_code(error),
        }
    }

    /// # Safety
    /// `buffer` must hold `count * stride` bytes; `stride` is 4 or 8.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeFilterOct(buffer: *mut u8, count: usize, stride: usize) {
        if stride == 4 {
            decode_filter_oct8(std::slice::from_raw_parts_mut(
                buffer.cast::<i8>(),
                count * 4,
            ));
        } else {
            decode_filter_oct16(std::slice::from_raw_parts_mut(
                buffer.cast::<i16>(),
                count * 4,
            ));
        }
    }

    /// # Safety
    /// `buffer` must hold `count * 8` bytes.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeFilterQuat(
        buffer: *mut u8,
        count: usize,
        _stride: usize,
    ) {
        decode_filter_quat(std::slice::from_raw_parts_mut(
            buffer.cast::<i16>(),
            count * 4,
        ));
    }

    /// # Safety
    /// `buffer` must hold `count * stride` bytes; `stride` is a multiple of 4.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeFilterExp(buffer: *mut u8, count: usize, stride: usize) {
        decode_filter_exp(std::slice::from_raw_parts_mut(
            buffer.cast::<u32>(),
            count * (stride / 4),
        ));
    }

    /// # Safety
    /// `buffer` must hold `count * stride` bytes; `stride` is 4 or 8.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_decodeFilterColor(
        buffer: *mut u8,
        count: usize,
        stride: usize,
    ) {
        if stride == 4 {
            decode_filter_color8(std::slice::from_raw_parts_mut(buffer, count * 4));
        } else {
            decode_filter_color16(std::slice::from_raw_parts_mut(
                buffer.cast::<u16>(),
                count * 4,
            ));
        }
    }
}

/// Vertex and index encode exports, their size bounds, stream-version
/// selectors, and encode filters.
#[cfg(feature = "encoder")]
mod encoder {
    use optimesh::indexcodec::{
        encode_index_buffer, encode_index_buffer_bound, encode_index_sequence,
        encode_index_sequence_bound, set_encode_index_version,
    };
    use optimesh::vertexcodec::{
        encode_vertex_buffer, encode_vertex_buffer_bound, encode_vertex_buffer_level,
        set_encode_vertex_version,
    };
    use optimesh::vertexfilter::{
        encode_filter_color16, encode_filter_color8, encode_filter_exp, encode_filter_oct16,
        encode_filter_oct8, encode_filter_quat, ExpMode,
    };

    /// # Safety
    /// `buffer` must hold `buffer_size` bytes and `vertices` `count * size`.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeVertexBuffer(
        buffer: *mut u8,
        buffer_size: usize,
        vertices: *const u8,
        count: usize,
        size: usize,
    ) -> usize {
        encode_vertex_buffer(
            std::slice::from_raw_parts_mut(buffer, buffer_size),
            std::slice::from_raw_parts(vertices, count * size),
            count,
            size,
        )
    }

    /// # Safety
    /// As [`meshopt_encodeVertexBuffer`].
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeVertexBufferLevel(
        buffer: *mut u8,
        buffer_size: usize,
        vertices: *const u8,
        count: usize,
        size: usize,
        level: i32,
        version: i32,
    ) -> usize {
        encode_vertex_buffer_level(
            std::slice::from_raw_parts_mut(buffer, buffer_size),
            std::slice::from_raw_parts(vertices, count * size),
            count,
            size,
            level,
            version,
        )
    }

    /// Worst-case encoded byte size for `count` vertices of `size` bytes each.
    #[no_mangle]
    pub extern "C" fn meshopt_encodeVertexBufferBound(count: usize, size: usize) -> usize {
        encode_vertex_buffer_bound(count, size)
    }

    /// Selects the vertex codec stream format version the encoder produces.
    #[no_mangle]
    pub extern "C" fn meshopt_encodeVertexVersion(version: i32) {
        set_encode_vertex_version(version);
    }

    /// # Safety
    /// `buffer` must hold `buffer_size` bytes and `indices` `count` u32s.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeIndexBuffer(
        buffer: *mut u8,
        buffer_size: usize,
        indices: *const u32,
        count: usize,
    ) -> usize {
        encode_index_buffer(
            std::slice::from_raw_parts_mut(buffer, buffer_size),
            std::slice::from_raw_parts(indices, count),
        )
    }

    /// Worst-case encoded byte size for `index_count` triangle indices that
    /// address `vertex_count` vertices.
    #[no_mangle]
    pub extern "C" fn meshopt_encodeIndexBufferBound(
        index_count: usize,
        vertex_count: usize,
    ) -> usize {
        encode_index_buffer_bound(index_count, vertex_count)
    }

    /// # Safety
    /// As [`meshopt_encodeIndexBuffer`].
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeIndexSequence(
        buffer: *mut u8,
        buffer_size: usize,
        indices: *const u32,
        count: usize,
    ) -> usize {
        encode_index_sequence(
            std::slice::from_raw_parts_mut(buffer, buffer_size),
            std::slice::from_raw_parts(indices, count),
        )
    }

    /// Worst-case encoded byte size for an `index_count`-long index sequence that
    /// addresses `vertex_count` vertices.
    #[no_mangle]
    pub extern "C" fn meshopt_encodeIndexSequenceBound(
        index_count: usize,
        vertex_count: usize,
    ) -> usize {
        encode_index_sequence_bound(index_count, vertex_count)
    }

    /// Selects the index codec stream format version the encoder produces.
    #[no_mangle]
    pub extern "C" fn meshopt_encodeIndexVersion(version: i32) {
        set_encode_index_version(version);
    }

    /// # Safety
    /// `destination` must hold `count * stride` bytes and `data` `count * 4` floats.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeFilterOct(
        destination: *mut u8,
        count: usize,
        stride: usize,
        bits: i32,
        data: *const f32,
    ) {
        let data = std::slice::from_raw_parts(data, count * 4);
        if stride == 4 {
            encode_filter_oct8(
                std::slice::from_raw_parts_mut(destination.cast::<i8>(), count * 4),
                bits as u32,
                data,
            );
        } else {
            encode_filter_oct16(
                std::slice::from_raw_parts_mut(destination.cast::<i16>(), count * 4),
                bits as u32,
                data,
            );
        }
    }

    /// # Safety
    /// `destination` must hold `count * 8` bytes and `data` `count * 4` floats.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeFilterQuat(
        destination: *mut u8,
        count: usize,
        _stride: usize,
        bits: i32,
        data: *const f32,
    ) {
        encode_filter_quat(
            std::slice::from_raw_parts_mut(destination.cast::<i16>(), count * 4),
            bits as u32,
            std::slice::from_raw_parts(data, count * 4),
        );
    }

    /// # Safety
    /// `destination` must hold `count * stride` bytes and `data` the matching floats.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeFilterExp(
        destination: *mut u8,
        count: usize,
        stride: usize,
        bits: i32,
        data: *const f32,
        mode: i32,
    ) {
        let mode = match mode {
            0 => ExpMode::Separate,
            1 => ExpMode::SharedVector,
            2 => ExpMode::SharedComponent,
            _ => ExpMode::Clamped,
        };
        let words = count * (stride / 4);
        encode_filter_exp(
            std::slice::from_raw_parts_mut(destination.cast::<u32>(), words),
            stride,
            bits as u32,
            std::slice::from_raw_parts(data, words),
            mode,
        );
    }

    /// # Safety
    /// `destination` must hold `count * stride` bytes and `data` `count * 4` floats.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_encodeFilterColor(
        destination: *mut u8,
        count: usize,
        stride: usize,
        bits: i32,
        data: *const f32,
    ) {
        let data = std::slice::from_raw_parts(data, count * 4);
        if stride == 4 {
            encode_filter_color8(
                std::slice::from_raw_parts_mut(destination, count * 4),
                bits as u32,
                data,
            );
        } else {
            encode_filter_color16(
                std::slice::from_raw_parts_mut(destination.cast::<u16>(), count * 4),
                bits as u32,
                data,
            );
        }
    }
}

/// Mesh simplification exports and the position remap.
#[cfg(feature = "simplifier")]
mod simplifier {
    use optimesh::indexgenerator::generate_position_remap;
    use optimesh::simplifier::{
        simplify, simplify_points, simplify_prune, simplify_scale, simplify_sloppy,
        simplify_with_attributes, simplify_with_update, Attributes, AttributesMut, SimplifyTarget,
        VertexData, VertexDataMut,
    };

    /// Stores the achieved simplification error through `result_error` when the
    /// caller passed a non-null pointer.
    unsafe fn write_error(result_error: *mut f32, error: f32) {
        if !result_error.is_null() {
            *result_error = error;
        }
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplify.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplify(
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
    ) -> usize {
        let vertices = VertexData {
            positions: std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        let target = SimplifyTarget {
            target_index_count,
            target_error,
            options,
        };
        let (count, error) = simplify(
            std::slice::from_raw_parts_mut(destination, index_count),
            std::slice::from_raw_parts(indices, index_count),
            &vertices,
            &target,
        );
        write_error(result_error, error);
        count
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplifyWithAttributes.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifyWithAttributes(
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
    ) -> usize {
        let vertices = VertexData {
            positions: std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        let attributes = Attributes {
            data: if vertex_attributes.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(
                    vertex_attributes,
                    vertex_count * vertex_attributes_stride / 4,
                )
            },
            stride: vertex_attributes_stride,
            weights: std::slice::from_raw_parts(attribute_weights, attribute_count),
            count: attribute_count,
        };
        let lock = if vertex_lock.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(vertex_lock, vertex_count))
        };
        let target = SimplifyTarget {
            target_index_count,
            target_error,
            options,
        };
        let (count, error) = simplify_with_attributes(
            std::slice::from_raw_parts_mut(destination, index_count),
            std::slice::from_raw_parts(indices, index_count),
            &vertices,
            &attributes,
            lock,
            &target,
        );
        write_error(result_error, error);
        count
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplifyWithUpdate;
    /// positions and attributes must not alias.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifyWithUpdate(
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
    ) -> usize {
        let mut vertices = VertexDataMut {
            positions: std::slice::from_raw_parts_mut(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        let mut attributes = AttributesMut {
            data: if vertex_attributes.is_null() {
                &mut []
            } else {
                std::slice::from_raw_parts_mut(
                    vertex_attributes,
                    vertex_count * vertex_attributes_stride / 4,
                )
            },
            stride: vertex_attributes_stride,
            weights: if attribute_weights.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(attribute_weights, attribute_count)
            },
            count: attribute_count,
        };
        let lock = if vertex_lock.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(vertex_lock, vertex_count))
        };
        let target = SimplifyTarget {
            target_index_count,
            target_error,
            options,
        };
        let (count, error) = simplify_with_update(
            std::slice::from_raw_parts_mut(indices, index_count),
            &mut vertices,
            &mut attributes,
            lock,
            &target,
        );
        write_error(result_error, error);
        count
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplifySloppy.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifySloppy(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        vertex_lock: *const u8,
        target_index_count: usize,
        target_error: f32,
        result_error: *mut f32,
    ) -> usize {
        let vertices = VertexData {
            positions: std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        let lock = if vertex_lock.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(vertex_lock, vertex_count))
        };
        let (count, error) = simplify_sloppy(
            std::slice::from_raw_parts_mut(destination, index_count),
            std::slice::from_raw_parts(indices, index_count),
            &vertices,
            lock,
            target_index_count,
            target_error,
        );
        write_error(result_error, error);
        count
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplifyPrune.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifyPrune(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        target_error: f32,
    ) -> usize {
        let vertices = VertexData {
            positions: std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        simplify_prune(
            std::slice::from_raw_parts_mut(destination, index_count),
            std::slice::from_raw_parts(indices, index_count),
            &vertices,
            target_error,
        )
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_simplifyPoints.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifyPoints(
        destination: *mut u32,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        vertex_colors: *const f32,
        vertex_colors_stride: usize,
        color_weight: f32,
        target_vertex_count: usize,
    ) -> usize {
        let vertices = VertexData {
            positions: std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            count: vertex_count,
            stride: vertex_positions_stride,
        };
        let colors = if vertex_colors.is_null() {
            None
        } else {
            Some((
                std::slice::from_raw_parts(vertex_colors, vertex_count * vertex_colors_stride / 4),
                vertex_colors_stride,
            ))
        };
        simplify_points(
            std::slice::from_raw_parts_mut(destination, target_vertex_count),
            &vertices,
            colors,
            color_weight,
            target_vertex_count,
        )
    }

    /// # Safety
    /// `vertex_positions` must hold `vertex_count` vertices of the given stride.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_simplifyScale(
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
    ) -> f32 {
        simplify_scale(
            std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            vertex_count,
            vertex_positions_stride,
        )
    }

    /// # Safety
    /// `destination` must hold `vertex_count` u32s.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_generatePositionRemap(
        destination: *mut u32,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
    ) {
        generate_position_remap(
            std::slice::from_raw_parts_mut(destination, vertex_count),
            std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            vertex_count,
            vertex_positions_stride,
        );
    }
}

/// Reordering exports shared by the encoder and simplifier modules.
#[cfg(any(feature = "encoder", feature = "simplifier"))]
mod reorder {
    use optimesh::spatialorder::spatial_sort_remap;
    use optimesh::vcacheoptimizer::{optimize_vertex_cache, optimize_vertex_cache_strip};
    use optimesh::vfetchoptimizer::optimize_vertex_fetch_remap;

    /// The JS glue may pass a destination that overlaps the source (in-place
    /// operation); Rust's exclusive slices cannot alias, so an overlapping
    /// source is copied first.
    unsafe fn source_indices(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
    ) -> std::borrow::Cow<'static, [u32]> {
        let src = indices as usize;
        let dst = destination as usize;
        if src + index_count * 4 > dst && dst + index_count * 4 > src {
            std::borrow::Cow::Owned(std::slice::from_raw_parts(indices, index_count).to_vec())
        } else {
            std::borrow::Cow::Borrowed(std::slice::from_raw_parts(indices, index_count))
        }
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_optimizeVertexCache.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_optimizeVertexCache(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_count: usize,
    ) {
        let indices = source_indices(destination, indices, index_count);
        optimize_vertex_cache(
            std::slice::from_raw_parts_mut(destination, index_count),
            &indices,
            vertex_count,
        );
    }

    /// # Safety
    /// Slice extents follow the C contract for meshopt_optimizeVertexCacheStrip.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_optimizeVertexCacheStrip(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_count: usize,
    ) {
        let indices = source_indices(destination, indices, index_count);
        optimize_vertex_cache_strip(
            std::slice::from_raw_parts_mut(destination, index_count),
            &indices,
            vertex_count,
        );
    }

    /// # Safety
    /// `destination` must hold `vertex_count` u32s.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_optimizeVertexFetchRemap(
        destination: *mut u32,
        indices: *const u32,
        index_count: usize,
        vertex_count: usize,
    ) -> usize {
        optimize_vertex_fetch_remap(
            std::slice::from_raw_parts_mut(destination, vertex_count),
            std::slice::from_raw_parts(indices, index_count),
        )
    }

    /// # Safety
    /// `destination` must hold `vertex_count` u32s.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_spatialSortRemap(
        destination: *mut u32,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
    ) {
        spatial_sort_remap(
            std::slice::from_raw_parts_mut(destination, vertex_count),
            std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            vertex_count,
            vertex_positions_stride,
        );
    }
}

/// Meshlet building, bounds, and optimization exports.
#[cfg(feature = "clusterizer")]
mod clusterizer {
    use optimesh::clusterizer::{
        build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, Meshlet, MeshletBuffers,
        MeshletOptions, Positions,
    };
    use optimesh::meshletutils::{
        compute_cluster_bounds, compute_meshlet_bounds, compute_sphere_bounds, optimize_meshlet,
        Bounds,
    };

    /// Writes a Bounds in the C struct layout (11 floats then 4 snorm bytes).
    unsafe fn write_bounds(out: *mut u8, bounds: &Bounds) {
        let floats: [f32; 11] = [
            bounds.center[0],
            bounds.center[1],
            bounds.center[2],
            bounds.radius,
            bounds.cone_apex[0],
            bounds.cone_apex[1],
            bounds.cone_apex[2],
            bounds.cone_axis[0],
            bounds.cone_axis[1],
            bounds.cone_axis[2],
            bounds.cone_cutoff,
        ];
        for (i, value) in floats.iter().enumerate() {
            out.add(i * 4).cast::<f32>().write_unaligned(*value);
        }
        for (i, value) in bounds.cone_axis_s8.iter().enumerate() {
            out.add(44 + i).cast::<i8>().write(*value);
        }
        out.add(47).cast::<i8>().write(bounds.cone_cutoff_s8);
    }

    /// Copies meshlet descriptors out in the C struct layout (4 u32 fields).
    unsafe fn write_meshlets(out: *mut u32, meshlets: &[Meshlet]) {
        for (i, m) in meshlets.iter().enumerate() {
            out.add(i * 4).write(m.vertex_offset);
            out.add(i * 4 + 1).write(m.triangle_offset);
            out.add(i * 4 + 2).write(m.vertex_count);
            out.add(i * 4 + 3).write(m.triangle_count);
        }
    }

    /// Upper bound on the meshlet count for `index_count` indices under the given
    /// per-meshlet vertex and triangle limits.
    #[no_mangle]
    pub extern "C" fn meshopt_buildMeshletsBound(
        index_count: usize,
        max_vertices: usize,
        max_triangles: usize,
    ) -> usize {
        build_meshlets_bound(index_count, max_vertices, max_triangles)
    }

    /// # Safety
    /// Output arrays must be sized per meshopt_buildMeshletsBound.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_buildMeshletsFlex(
        meshlets: *mut u32,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        max_vertices: usize,
        min_triangles: usize,
        max_triangles: usize,
        cone_weight: f32,
        split_factor: f32,
    ) -> usize {
        let bound =
            build_meshlets_bound(index_count, max_vertices, max_triangles.max(min_triangles));
        let mut descriptors = vec![Meshlet::default(); bound];
        let count = build_meshlets_flex(
            &mut MeshletBuffers {
                meshlets: &mut descriptors,
                vertices: std::slice::from_raw_parts_mut(meshlet_vertices, index_count),
                triangles: std::slice::from_raw_parts_mut(meshlet_triangles, index_count),
            },
            std::slice::from_raw_parts(indices, index_count),
            &Positions {
                data: std::slice::from_raw_parts(
                    vertex_positions,
                    vertex_count * vertex_positions_stride / 4,
                ),
                count: vertex_count,
                stride: vertex_positions_stride,
            },
            &MeshletOptions {
                max_vertices,
                min_triangles,
                max_triangles,
                cone_weight,
                split_factor,
            },
        );
        write_meshlets(meshlets, &descriptors[..count]);
        count
    }

    /// # Safety
    /// Output arrays must be sized per meshopt_buildMeshletsBound.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_buildMeshletsSpatial(
        meshlets: *mut u32,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        max_vertices: usize,
        min_triangles: usize,
        max_triangles: usize,
        fill_weight: f32,
    ) -> usize {
        let bound =
            build_meshlets_bound(index_count, max_vertices, max_triangles.max(min_triangles));
        let mut descriptors = vec![Meshlet::default(); bound];
        let count = build_meshlets_spatial(
            &mut MeshletBuffers {
                meshlets: &mut descriptors,
                vertices: std::slice::from_raw_parts_mut(meshlet_vertices, index_count),
                triangles: std::slice::from_raw_parts_mut(meshlet_triangles, index_count),
            },
            std::slice::from_raw_parts(indices, index_count),
            &Positions {
                data: std::slice::from_raw_parts(
                    vertex_positions,
                    vertex_count * vertex_positions_stride / 4,
                ),
                count: vertex_count,
                stride: vertex_positions_stride,
            },
            max_vertices,
            min_triangles,
            max_triangles,
            fill_weight,
        );
        write_meshlets(meshlets, &descriptors[..count]);
        count
    }

    /// # Safety
    /// `result` must hold 48 bytes; inputs follow the C contract.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_computeClusterBounds(
        result: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
    ) {
        let bounds = compute_cluster_bounds(
            std::slice::from_raw_parts(indices, index_count),
            std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            vertex_count,
            vertex_positions_stride,
        );
        write_bounds(result, &bounds);
    }

    /// # Safety
    /// `result` must hold 48 bytes; inputs follow the C contract.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_computeMeshletBounds(
        result: *mut u8,
        meshlet_vertices: *const u32,
        meshlet_triangles: *const u8,
        triangle_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
    ) -> usize {
        let vertex_span = meshlet_span(meshlet_triangles, triangle_count);
        let bounds = compute_meshlet_bounds(
            std::slice::from_raw_parts(meshlet_vertices, vertex_span),
            std::slice::from_raw_parts(meshlet_triangles, triangle_count * 3),
            triangle_count,
            std::slice::from_raw_parts(
                vertex_positions,
                vertex_count * vertex_positions_stride / 4,
            ),
            vertex_count,
            vertex_positions_stride,
        );
        write_bounds(result, &bounds);
        0
    }

    /// The number of meshlet-vertex slots the triangles reference.
    unsafe fn meshlet_span(meshlet_triangles: *const u8, triangle_count: usize) -> usize {
        let triangles = std::slice::from_raw_parts(meshlet_triangles, triangle_count * 3);
        triangles.iter().map(|&t| t as usize + 1).max().unwrap_or(0)
    }

    /// # Safety
    /// `result` must hold 48 bytes; inputs follow the C contract.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_computeSphereBounds(
        result: *mut u8,
        positions: *const f32,
        count: usize,
        positions_stride: usize,
        radii: *const f32,
        radii_stride: usize,
    ) {
        let radii = if radii.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(radii, count * radii_stride / 4))
        };
        let bounds = compute_sphere_bounds(
            std::slice::from_raw_parts(positions, count * positions_stride / 4),
            count,
            positions_stride,
            radii,
            radii_stride,
        );
        write_bounds(result, &bounds);
    }

    /// # Safety
    /// Arrays follow the C contract for meshopt_optimizeMeshlet.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_optimizeMeshlet(
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        triangle_count: usize,
        vertex_count: usize,
    ) {
        optimize_meshlet(
            std::slice::from_raw_parts_mut(meshlet_vertices, vertex_count),
            std::slice::from_raw_parts_mut(meshlet_triangles, triangle_count * 3),
            triangle_count,
            vertex_count,
        );
    }
}

/// Tangent-space generation export.
#[cfg(feature = "tangents")]
mod tangents {
    use optimesh::tangentspace::{generate_tangents, VertexStream};

    /// # Safety
    /// Slice extents follow the C contract for meshopt_generateTangents.
    #[no_mangle]
    pub unsafe extern "C" fn meshopt_generateTangents(
        result: *mut f32,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        vertex_normals: *const f32,
        vertex_normals_stride: usize,
        vertex_uvs: *const f32,
        vertex_uvs_stride: usize,
        options: u32,
    ) {
        let indices = if indices.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(indices, index_count))
        };
        generate_tangents(
            std::slice::from_raw_parts_mut(result, index_count * 4),
            indices,
            VertexStream {
                data: std::slice::from_raw_parts(
                    vertex_positions,
                    vertex_count * vertex_positions_stride / 4,
                ),
                stride: vertex_positions_stride,
            },
            VertexStream {
                data: std::slice::from_raw_parts(
                    vertex_normals,
                    vertex_count * vertex_normals_stride / 4,
                ),
                stride: vertex_normals_stride,
            },
            VertexStream {
                data: std::slice::from_raw_parts(vertex_uvs, vertex_count * vertex_uvs_stride / 4),
                stride: vertex_uvs_stride,
            },
            vertex_count,
            options,
        );
    }
}
