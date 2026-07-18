//! The only place in the library that dereferences a raw pointer.
//!
//! Vector arithmetic itself is safe: inside a `#[target_feature]` function the
//! intrinsics carry no safety obligation, because the feature they need is known
//! at compile time. Only moving a vector to or from memory is unchecked, so that
//! is all this module does.
//!
//! Every function here takes a fixed-size array reference. The reference is the
//! proof: a `&[u8; 16]` cannot exist unless sixteen bytes are readable, so the
//! load has nothing left to get wrong and its callers stay safe.
//!
//! A caller with a short tail pads it into an array of its own and reads that,
//! rather than asking for a partial load.

#![allow(unsafe_code)]

/// Defines a load and a store for one vector type, over an array of the exact
/// size that vector occupies.
macro_rules! chunk_accessors {
    ($load:ident, $store:ident, $elem:ty, $lanes:expr, $vec:ty, $loadfn:path, $storefn:path) => {
        /// Reads one vector from a chunk of exactly the right size.
        #[inline]
        pub fn $load(chunk: &[$elem; $lanes]) -> $vec {
            // SAFETY: the array reference guarantees the read is in bounds, and
            // the unaligned load has no alignment requirement.
            unsafe { $loadfn(chunk.as_ptr() as *const _) }
        }

        /// Writes one vector into a chunk of exactly the right size.
        #[inline]
        pub fn $store(chunk: &mut [$elem; $lanes], value: $vec) {
            // SAFETY: as above, and the chunk is exclusively borrowed.
            unsafe { $storefn(chunk.as_mut_ptr() as *mut _, value) }
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use core::arch::x86_64::*;

    chunk_accessors!(
        load_i8x16,
        store_i8x16,
        i8,
        16,
        __m128i,
        _mm_loadu_si128,
        _mm_storeu_si128
    );
    chunk_accessors!(
        load_u8x16,
        store_u8x16,
        u8,
        16,
        __m128i,
        _mm_loadu_si128,
        _mm_storeu_si128
    );
    chunk_accessors!(
        load_i16x8,
        store_i16x8,
        i16,
        8,
        __m128i,
        _mm_loadu_si128,
        _mm_storeu_si128
    );
    chunk_accessors!(
        load_u16x8,
        store_u16x8,
        u16,
        8,
        __m128i,
        _mm_loadu_si128,
        _mm_storeu_si128
    );
    chunk_accessors!(
        load_f32x4,
        store_f32x4,
        f32,
        4,
        __m128,
        _mm_loadu_ps,
        _mm_storeu_ps
    );

    /// Reads the low eight bytes of a vector from a chunk.
    #[inline]
    pub fn load_u8x8_low(chunk: &[u8; 8]) -> __m128i {
        // SAFETY: the array reference guarantees eight readable bytes, which is
        // all this load touches.
        unsafe { _mm_loadl_epi64(chunk.as_ptr() as *const __m128i) }
    }

    /// Writes a vector into four 32-bit slots.
    #[inline]
    pub fn store_u32x4(chunk: &mut [u32; 4], value: __m128i) {
        // SAFETY: four u32 slots are exactly the sixteen bytes this writes.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr() as *mut __m128i, value) }
    }

    /// Writes a vector into a pair of 64-bit slots.
    #[inline]
    pub fn store_u64x2(chunk: &mut [u64; 2], value: __m128i) {
        // SAFETY: two u64 slots are exactly the sixteen bytes this writes.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr() as *mut __m128i, value) }
    }

    /// Writes the low eight bytes of a vector into a pair of 32-bit slots.
    #[inline]
    pub fn store_u32x2_low(chunk: &mut [u32; 2], value: __m128i) {
        // SAFETY: two u32 slots are exactly the eight bytes this writes.
        unsafe { _mm_storel_epi64(chunk.as_mut_ptr() as *mut __m128i, value) }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use core::arch::aarch64::*;

    chunk_accessors!(
        load_f32x4,
        store_f32x4,
        f32,
        4,
        float32x4_t,
        vld1q_f32,
        vst1q_f32
    );

    /// Reads sixteen bytes into a vector.
    #[inline]
    pub fn load_u8x16(chunk: &[u8; 16]) -> uint8x16_t {
        // SAFETY: the array reference guarantees sixteen readable bytes.
        unsafe { vld1q_u8(chunk.as_ptr()) }
    }

    /// Writes a vector into four 32-bit slots.
    #[inline]
    pub fn store_u32x4(chunk: &mut [u32; 4], value: uint32x4_t) {
        // SAFETY: four u32 slots are exactly the sixteen bytes this writes.
        unsafe { vst1q_u32(chunk.as_mut_ptr(), value) }
    }

    /// Writes a vector into a pair of 64-bit slots.
    #[inline]
    pub fn store_u64x2(chunk: &mut [u64; 2], value: uint64x2_t) {
        // SAFETY: two u64 slots are exactly the sixteen bytes this writes.
        unsafe { vst1q_u64(chunk.as_mut_ptr(), value) }
    }

    /// Reads eight bytes into a half-width vector.
    #[inline]
    pub fn load_u8x8(chunk: &[u8; 8]) -> uint8x8_t {
        // SAFETY: the array reference guarantees eight readable bytes.
        unsafe { vld1_u8(chunk.as_ptr()) }
    }

    /// Writes the low two lanes of a vector into a pair of 32-bit slots.
    #[inline]
    pub fn store_u32x2(chunk: &mut [u32; 2], value: uint32x2_t) {
        // SAFETY: two u32 slots are exactly the eight bytes this writes.
        unsafe { vst1_u32(chunk.as_mut_ptr(), value) }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm {
    use core::arch::wasm32::*;

    chunk_accessors!(load_i8x16, store_i8x16, i8, 16, v128, v128_load, v128_store);
    chunk_accessors!(load_u8x16, store_u8x16, u8, 16, v128, v128_load, v128_store);
    chunk_accessors!(load_i16x8, store_i16x8, i16, 8, v128, v128_load, v128_store);
    chunk_accessors!(load_u16x8, store_u16x8, u16, 8, v128, v128_load, v128_store);

    /// Reads eight bytes into the low half of a vector, zeroing the rest.
    #[inline]
    pub fn load_u64x1_zero(chunk: &[u8; 8]) -> v128 {
        // SAFETY: the array reference guarantees eight readable bytes.
        unsafe { v128_load64_zero(chunk.as_ptr() as *const u64) }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon_bytes {
    use core::arch::aarch64::*;

    /// Reads sixteen signed bytes as four 32-bit lanes.
    #[inline]
    pub fn load_i32x4_from_i8(chunk: &[i8; 16]) -> int32x4_t {
        // SAFETY: the array reference guarantees sixteen readable bytes.
        unsafe { vld1q_s32(chunk.as_ptr() as *const i32) }
    }

    /// Writes four 32-bit lanes back as sixteen signed bytes.
    #[inline]
    pub fn store_i32x4_to_i8(chunk: &mut [i8; 16], value: int32x4_t) {
        // SAFETY: as above, and the chunk is exclusively borrowed.
        unsafe { vst1q_s32(chunk.as_mut_ptr() as *mut i32, value) }
    }

    /// Reads sixteen unsigned bytes as four 32-bit lanes.
    #[inline]
    pub fn load_i32x4_from_u8(chunk: &[u8; 16]) -> int32x4_t {
        // SAFETY: the array reference guarantees sixteen readable bytes.
        unsafe { vld1q_s32(chunk.as_ptr() as *const i32) }
    }

    /// Writes four 32-bit lanes back as sixteen unsigned bytes.
    #[inline]
    pub fn store_i32x4_to_u8(chunk: &mut [u8; 16], value: int32x4_t) {
        // SAFETY: as above, and the chunk is exclusively borrowed.
        unsafe { vst1q_s32(chunk.as_mut_ptr() as *mut i32, value) }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon_pairs {
    use core::arch::aarch64::*;

    /// Reads eight 16-bit lanes as four 32-bit lanes.
    #[inline]
    pub fn load_i32x4_from_i16(chunk: &[i16; 8]) -> int32x4_t {
        // SAFETY: the array reference guarantees sixteen readable bytes.
        unsafe { vld1q_s32(chunk.as_ptr() as *const i32) }
    }

    /// Writes four 32-bit lanes back as eight 16-bit lanes.
    #[inline]
    pub fn store_i32x4_to_i16(chunk: &mut [i16; 8], value: int32x4_t) {
        // SAFETY: as above, and the chunk is exclusively borrowed.
        unsafe { vst1q_s32(chunk.as_mut_ptr() as *mut i32, value) }
    }

    /// Reads eight unsigned 16-bit lanes as four 32-bit lanes.
    #[inline]
    pub fn load_i32x4_from_u16(chunk: &[u16; 8]) -> int32x4_t {
        // SAFETY: the array reference guarantees sixteen readable bytes.
        unsafe { vld1q_s32(chunk.as_ptr() as *const i32) }
    }

    /// Writes four 32-bit lanes back as eight unsigned 16-bit lanes.
    #[inline]
    pub fn store_i32x4_to_u16(chunk: &mut [u16; 8], value: int32x4_t) {
        // SAFETY: as above, and the chunk is exclusively borrowed.
        unsafe { vst1q_s32(chunk.as_mut_ptr() as *mut i32, value) }
    }
}
