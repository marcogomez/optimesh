//! Conversion between triangle lists and triangle strips.
//!
//! Stripification walks from triangle to triangle along shared edges, emitting
//! one new vertex per triangle so a strip of N triangles needs about N+2
//! indices instead of 3N. It is based on Evans, Skiena and Varshney,
//! "Optimizing Triangle Strips for Fast Rendering" (1996).

/// Picks the buffered triangle whose least-used vertex has the lowest valence.
///
/// Starting a strip at a low-valence corner tends to produce longer strips,
/// because high-valence vertices are better saved for the middle of a strip
/// where more triangles can fan around them. Returns the buffer slot to start
/// from.
fn find_strip_first(buffer: &[[u32; 3]], valence: &[u8]) -> usize {
    let mut index = 0;
    let mut min_valence = u32::MAX;

    for (slot, triangle) in buffer.iter().enumerate() {
        let va = valence[triangle[0] as usize];
        let vb = valence[triangle[1] as usize];
        let vc = valence[triangle[2] as usize];
        let lowest = if va < vb && va < vc {
            va
        } else if vb < vc {
            vb
        } else {
            vc
        };

        if (lowest as u32) < min_valence {
            index = slot;
            min_valence = lowest as u32;
        }
    }

    index
}

/// Finds a buffered triangle that continues the strip along directed edge
/// `e0 -> e1`.
///
/// The return value packs the buffer slot in the high bits and, in the low two
/// bits, which corner of that triangle is the new tip vertex (the one not on the
/// shared edge), so the caller can both locate and orient the next triangle.
/// Returns `-1` when no triangle shares the edge.
fn find_strip_next(buffer: &[[u32; 3]], e0: u32, e1: u32) -> i32 {
    for (slot, triangle) in buffer.iter().enumerate() {
        let [a, b, c] = *triangle;
        let slot = slot as i32;

        if e0 == a && e1 == b {
            return (slot << 2) | 2;
        } else if e0 == b && e1 == c {
            // tip corner index 0 needs no low bits
            return slot << 2;
        } else if e0 == c && e1 == a {
            return (slot << 2) | 1;
        }
    }

    -1
}

/// Largest number of unprocessed triangles kept in the lookahead buffer.
const BUFFER_CAPACITY: usize = 8;

/// Converts a triangle list into a single triangle strip.
///
/// With `restart_index` nonzero the output uses that value as a primitive
/// restart marker between disjoint strips. With `restart_index` of zero the
/// strips are joined with degenerate (zero-area) triangles instead, producing
/// one continuous strip that needs no restart support. `destination` must hold
/// at least [`stripify_bound`] indices. `vertex_count` is the size of the vertex
/// range the indices address, and the index count must be a multiple of 3.
/// Returns the number of indices written.
pub fn stripify(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    restart_index: u32,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));

    // small lookahead window of triangles not yet placed into a strip
    let mut buffer = [[0u32; 3]; BUFFER_CAPACITY];
    let mut buffer_size = 0usize;
    let mut index_offset = 0usize;

    // the last edge of the strip (the two trailing vertices) and which winding
    // the next triangle should have
    let mut strip = [0u32; 2];
    let mut parity = 0u32;
    let mut strip_size = 0usize;

    // 8-bit valence counters; a vertex used more than 255 times wraps to a wrong
    // valence, which can only shift which triangle seeds a strip, not the
    // correctness of the result
    let mut valence = vec![0u8; vertex_count];
    for &index in indices {
        debug_assert!((index as usize) < vertex_count);
        valence[index as usize] = valence[index as usize].wrapping_add(1);
    }

    // -1 means no triangle continues the current strip; otherwise it is the
    // packed (slot, tip-corner) result from find_strip_next
    let mut next: i32 = -1;

    while buffer_size > 0 || index_offset < indices.len() {
        debug_assert!(next < 0 || ((next >> 2) as usize) < buffer_size && (next & 3) < 3);

        while buffer_size < BUFFER_CAPACITY && index_offset < indices.len() {
            buffer[buffer_size] = [
                indices[index_offset],
                indices[index_offset + 1],
                indices[index_offset + 2],
            ];
            buffer_size += 1;
            index_offset += 3;
        }
        debug_assert!(buffer_size > 0);

        if next >= 0 {
            let slot = (next >> 2) as usize;
            let [a, b, c] = buffer[slot];
            let tip = buffer[slot][(next & 3) as usize];

            buffer.copy_within(slot + 1..buffer_size, slot);
            buffer_size -= 1;

            valence[a as usize] = valence[a as usize].wrapping_sub(1);
            valence[b as usize] = valence[b as usize].wrapping_sub(1);
            valence[c as usize] = valence[c as usize].wrapping_sub(1);

            // the outgoing edge flips orientation each step, so the edge to match
            // depends on parity; the default continuation edge is the strip tail,
            // and on failure we try the other outgoing edge with a swap
            let (cont_e0, cont_e1) = if parity != 0 {
                (strip[1], tip)
            } else {
                (tip, strip[1])
            };
            let cont = find_strip_next(&buffer[..buffer_size], cont_e0, cont_e1);
            let swap = if cont < 0 {
                let (swap_e0, swap_e1) = if parity != 0 {
                    (tip, strip[0])
                } else {
                    (strip[0], tip)
                };
                find_strip_next(&buffer[..buffer_size], swap_e0, swap_e1)
            } else {
                -1
            };

            if cont < 0 && swap >= 0 {
                // no straight continuation, but a swap edge works: re-emit a
                // strip vertex to change the outgoing edge without flipping
                destination[strip_size] = strip[0];
                destination[strip_size + 1] = tip;
                strip_size += 2;

                strip[1] = tip;
                next = swap;
            } else {
                // emit the tip and advance; the winding flips for the next step
                destination[strip_size] = tip;
                strip_size += 1;

                strip[0] = strip[1];
                strip[1] = tip;
                parity ^= 1;
                next = cont;
            }
        } else {
            let slot = find_strip_first(&buffer[..buffer_size], &valence);
            let [mut a, mut b, mut c] = buffer[slot];

            buffer.copy_within(slot + 1..buffer_size, slot);
            buffer_size -= 1;

            valence[a as usize] = valence[a as usize].wrapping_sub(1);
            valence[b as usize] = valence[b as usize].wrapping_sub(1);
            valence[c as usize] = valence[c as usize].wrapping_sub(1);

            // pre-rotate the seed triangle so one of its edges already matches a
            // buffered neighbor, picking the neighbor with the smallest slot to
            // keep the start stable
            let edge_a = find_strip_next(&buffer[..buffer_size], c, b);
            let edge_b = find_strip_next(&buffer[..buffer_size], a, c);
            let edge_c = find_strip_next(&buffer[..buffer_size], b, a);

            let mut smallest = i32::MAX;
            if edge_a >= 0 && smallest > edge_a {
                smallest = edge_a;
            }
            if edge_b >= 0 && smallest > edge_b {
                smallest = edge_b;
            }
            if edge_c >= 0 && smallest > edge_c {
                smallest = edge_c;
            }

            if edge_a == smallest {
                next = edge_a;
            } else if edge_b == smallest {
                let rotated = a;
                a = b;
                b = c;
                c = rotated;
                next = edge_b;
            } else if edge_c == smallest {
                let rotated = c;
                c = b;
                b = a;
                a = rotated;
                next = edge_c;
            }

            if restart_index != 0 {
                if strip_size != 0 {
                    destination[strip_size] = restart_index;
                    strip_size += 1;
                }

                destination[strip_size] = a;
                destination[strip_size + 1] = b;
                destination[strip_size + 2] = c;
                strip_size += 3;

                strip[0] = b;
                strip[1] = c;
                parity = 1;
            } else {
                if strip_size != 0 {
                    // bridge to the previous strip with degenerate triangles
                    destination[strip_size] = strip[1];
                    destination[strip_size + 1] = a;
                    strip_size += 2;
                }

                // orient the seed so its trailing edge is the b-c edge, wound to
                // the current parity
                let e0 = if parity != 0 { c } else { b };
                let e1 = if parity != 0 { b } else { c };

                destination[strip_size] = a;
                destination[strip_size + 1] = e0;
                destination[strip_size + 2] = e1;
                strip_size += 3;

                strip[0] = e0;
                strip[1] = e1;
                parity ^= 1;
            }
        }
    }

    strip_size
}

/// Upper bound on the index count [`stripify`] can produce for a given triangle
/// list size.
///
/// The worst case is 5 indices per triangle: 3 for the triangle plus 2 joining
/// indices (two degenerate-bridge indices without restarts, or one restart
/// index with them). `index_count` must be a multiple of 3.
pub fn stripify_bound(index_count: usize) -> usize {
    debug_assert!(index_count.is_multiple_of(3));
    (index_count / 3) * 5
}

/// Expands a triangle strip back into a triangle list.
///
/// Consecutive triples of strip indices become triangles, with the winding
/// flipped on every other triangle. A nonzero `restart_index` ends the current
/// strip wherever it appears. Degenerate triangles (which strips use as bridges
/// and swaps) are dropped. `destination` must hold at least [`unstripify_bound`]
/// indices. Returns the number of indices written.
pub fn unstripify(destination: &mut [u32], indices: &[u32], restart_index: u32) -> usize {
    let mut offset = 0usize;
    let mut start = 0usize;

    for i in 0..indices.len() {
        if restart_index != 0 && indices[i] == restart_index {
            start = i + 1;
        } else if i - start >= 2 {
            let mut a = indices[i - 2];
            let mut b = indices[i - 1];
            let c = indices[i];

            if (i - start) & 1 != 0 {
                std::mem::swap(&mut a, &mut b);
            }

            if a != b && a != c && b != c {
                destination[offset] = a;
                destination[offset + 1] = b;
                destination[offset + 2] = c;
                offset += 3;
            }
        }
    }

    offset
}

/// Upper bound on the index count [`unstripify`] can produce from a strip of
/// `index_count` indices.
///
/// A strip of N indices expands to at most N-2 triangles. `index_count` must be
/// zero or at least 3.
pub fn unstripify_bound(index_count: usize) -> usize {
    debug_assert!(index_count == 0 || index_count >= 3);
    if index_count == 0 {
        0
    } else {
        (index_count - 2) * 3
    }
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_stripify(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            restart_index: u32,
        ) -> usize;
        fn meshopt_stripifyBound(index_count: usize) -> usize;
        fn meshopt_unstripify(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            restart_index: u32,
        ) -> usize;
        fn meshopt_unstripifyBound(index_count: usize) -> usize;
    }

    /// Builds a random triangle mesh with indices drawn from a small vertex
    /// range, so triangles share vertices and the stripifier has adjacency to
    /// walk.
    fn random_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, usize) {
        let vertex_count = rng.gen_range(3usize..=300);
        let triangle_count = rng.gen_range(0usize..=400);
        let indices: Vec<u32> = (0..triangle_count * 3)
            .map(|_| rng.gen_range(0..vertex_count) as u32)
            .collect();
        (indices, vertex_count)
    }

    /// stripify and unstripify, with their bound helpers, reproduce the C
    /// reference over random meshes: the encoded strip and the re-expanded
    /// triangle list both match, with restart_index toggled between u32::MAX
    /// and zero so the primitive-restart and degenerate-bridge encodings are
    /// both exercised.
    #[test]
    fn stripify_then_unstripify_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(50);
        for _ in 0..8000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let restart = if rng.gen_bool(0.5) { 0 } else { u32::MAX };

            assert_eq!(stripify_bound(indices.len()), unsafe {
                meshopt_stripifyBound(indices.len())
            });

            // allocate at least one element so empty-mesh buffers do not alias as
            // the same dangling pointer, which the C oracle asserts against
            let bound = stripify_bound(indices.len()).max(1);
            let mut strip_got = vec![0u32; bound];
            let strip_got_len = stripify(&mut strip_got, &indices, vertex_count, restart);

            let mut strip_want = vec![0u32; bound];
            let strip_want_len = unsafe {
                meshopt_stripify(
                    strip_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    restart,
                )
            };

            assert_eq!(strip_got_len, strip_want_len);
            assert_eq!(strip_got[..strip_got_len], strip_want[..strip_want_len]);

            let strip = &strip_want[..strip_want_len];
            assert_eq!(unstripify_bound(strip.len()), unsafe {
                meshopt_unstripifyBound(strip.len())
            });

            let unbound = unstripify_bound(strip.len()).max(1);
            let mut tris_got = vec![0u32; unbound];
            let tris_got_len = unstripify(&mut tris_got, strip, restart);

            let mut tris_want = vec![0u32; unbound];
            let tris_want_len = unsafe {
                meshopt_unstripify(tris_want.as_mut_ptr(), strip.as_ptr(), strip.len(), restart)
            };

            assert_eq!(tris_got_len, tris_want_len);
            assert_eq!(tris_got[..tris_got_len], tris_want[..tris_want_len]);
        }
    }
}
