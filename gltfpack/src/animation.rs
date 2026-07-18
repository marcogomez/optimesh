//! Animation keyframe resampling: interpolating tracks onto a fixed-rate
//! timeline and measuring keyframe deltas for constant-track detection.
//!
//! Rotations use a polynomial slerp approximation and cubic tracks a Hermite
//! spline. Both avoid fused multiply-add so the float results stay
//! deterministic and reproducible bit for bit.

use crate::cgltf::{node_transform_world, AnimationPathType, Document, InterpolationType};
use crate::data::{Animation, Attr, Settings};

/// Relative magnitude of the difference between two scalars.
fn get_scale_delta(l: f32, r: f32) -> f32 {
    let d = (l - r).abs();
    let m = l.abs().max(r.abs());
    if m == 0.0 {
        0.0
    } else {
        d / m
    }
}

/// The per-path metric distance between two keyframe values.
pub fn get_delta(l: &Attr, r: &Attr, ty: AnimationPathType) -> f32 {
    match ty {
        AnimationPathType::Translation => (l.f[0] - r.f[0])
            .abs()
            .max((l.f[1] - r.f[1]).abs())
            .max((l.f[2] - r.f[2]).abs()),
        AnimationPathType::Rotation => {
            let dot = l.f[0] * r.f[0] + l.f[1] * r.f[1] + l.f[2] * r.f[2] + l.f[3] * r.f[3];
            2.0 * 1.0f32.min(dot.abs()).acos()
        }
        AnimationPathType::Scale => get_scale_delta(l.f[0], r.f[0])
            .max(get_scale_delta(l.f[1], r.f[1]))
            .max(get_scale_delta(l.f[2], r.f[2])),
        AnimationPathType::Weights => (l.f[0] - r.f[0]).abs(),
        _ => 0.0,
    }
}

/// The per-path tolerance under which a delta is considered negligible.
pub fn get_delta_tolerance(ty: AnimationPathType) -> f32 {
    match ty {
        AnimationPathType::Translation => 0.0001, // 0.1mm linear
        #[allow(clippy::approx_constant)]
        AnimationPathType::Rotation => 0.1 * (3.1415926 / 180.0), // 0.1 degrees
        AnimationPathType::Scale => 0.001,        // 0.1% ratio
        AnimationPathType::Weights => 0.001,      // 0.1% linear
        _ => 0.0,
    }
}

/// Interpolates two keyframes, using a polynomial slerp approximation (with
/// double-cover handling) for rotations and a plain lerp otherwise.
fn interpolate_linear(l: &Attr, r: &Attr, t: f32, ty: AnimationPathType) -> Attr {
    if ty == AnimationPathType::Rotation {
        let ca = l.f[0] * r.f[0] + l.f[1] * r.f[1] + l.f[2] * r.f[2] + l.f[3] * r.f[3];

        let d = ca.abs();
        let a = 1.0904 + d * (-3.2452 + d * (3.55645 - d * 1.43519));
        let b = 0.848013 + d * (-1.06021 + d * 0.215638);
        let k = a * (t - 0.5) * (t - 0.5) + b;
        let ot = t + t * (t - 0.5) * (t - 1.0) * k;

        let t0 = 1.0 - ot;
        let t1 = if ca > 0.0 { ot } else { -ot };

        let mut lerp = Attr {
            f: [
                l.f[0] * t0 + r.f[0] * t1,
                l.f[1] * t0 + r.f[1] * t1,
                l.f[2] * t0 + r.f[2] * t1,
                l.f[3] * t0 + r.f[3] * t1,
            ],
        };

        let len = (lerp.f[0] * lerp.f[0]
            + lerp.f[1] * lerp.f[1]
            + lerp.f[2] * lerp.f[2]
            + lerp.f[3] * lerp.f[3])
            .sqrt();
        if len > 0.0 {
            for c in &mut lerp.f {
                *c /= len;
            }
        }

        lerp
    } else {
        Attr {
            f: [
                l.f[0] * (1.0 - t) + r.f[0] * t,
                l.f[1] * (1.0 - t) + r.f[1] * t,
                l.f[2] * (1.0 - t) + r.f[2] * t,
                l.f[3] * (1.0 - t) + r.f[3] * t,
            ],
        }
    }
}

/// Evaluates a cubic Hermite spline segment, renormalizing rotations.
fn interpolate_hermite(
    v0: &Attr,
    m0: &Attr,
    v1: &Attr,
    m1: &Attr,
    t: f32,
    dt: f32,
    ty: AnimationPathType,
) -> Attr {
    let s0 = 1.0 + t * t * (2.0 * t - 3.0);
    let s1 = t + t * t * (t - 2.0);
    let s2 = 1.0 - s0;
    let s3 = t * t * (t - 1.0);

    let ts1 = dt * s1;
    let ts3 = dt * s3;

    let mut lerp = Attr {
        f: [
            s0 * v0.f[0] + ts1 * m0.f[0] + s2 * v1.f[0] + ts3 * m1.f[0],
            s0 * v0.f[1] + ts1 * m0.f[1] + s2 * v1.f[1] + ts3 * m1.f[1],
            s0 * v0.f[2] + ts1 * m0.f[2] + s2 * v1.f[2] + ts3 * m1.f[2],
            s0 * v0.f[3] + ts1 * m0.f[3] + s2 * v1.f[3] + ts3 * m1.f[3],
        ],
    };

    if ty == AnimationPathType::Rotation {
        let len = (lerp.f[0] * lerp.f[0]
            + lerp.f[1] * lerp.f[1]
            + lerp.f[2] * lerp.f[2]
            + lerp.f[3] * lerp.f[3])
            .sqrt();
        if len > 0.0 {
            for c in &mut lerp.f {
                *c /= len;
            }
        }
    }

    lerp
}

/// The evenly spaced timeline a track is resampled onto.
#[derive(Clone, Copy)]
pub struct Sampling {
    /// Number of output samples.
    pub frames: i32,
    /// Time of the first sample.
    pub mint: f32,
    /// Samples per unit time.
    pub freq: i32,
}

/// Resamples a track's keyframes onto the given evenly spaced timeline,
/// interpolating each component per the track's interpolation mode.
pub fn resample_keyframes(
    input: &[f32],
    output: &[Attr],
    ty: AnimationPathType,
    interpolation: InterpolationType,
    components: usize,
    sampling: &Sampling,
) -> Vec<Attr> {
    let mut data = Vec::new();
    let mut cursor = 0usize;

    for i in 0..sampling.frames {
        let time = sampling.mint + (i as f32) / (sampling.freq as f32);

        while cursor + 1 < input.len() {
            if input[cursor + 1] > time {
                break;
            }
            cursor += 1;
        }

        if cursor + 1 < input.len() {
            let cursor_time = input[cursor];
            let next_time = input[cursor + 1];

            let range = next_time - cursor_time;
            let inv_range = if range == 0.0 {
                0.0
            } else {
                1.0 / (next_time - cursor_time)
            };
            let t = (0.0f32).max((1.0f32).min((time - cursor_time) * inv_range));

            for j in 0..components {
                match interpolation {
                    InterpolationType::Linear => {
                        let v0 = &output[(cursor) * components + j];
                        let v1 = &output[(cursor + 1) * components + j];
                        data.push(interpolate_linear(v0, v1, t, ty));
                    }
                    InterpolationType::Step => {
                        data.push(output[cursor * components + j]);
                    }
                    InterpolationType::CubicSpline => {
                        // cubic spline stores three values per keyframe (in-tangent,
                        // value, out-tangent); take each endpoint value with its inner tangent.
                        let v0 = &output[(cursor * 3 + 1) * components + j];
                        let b0 = &output[(cursor * 3 + 2) * components + j];
                        let a1 = &output[(cursor * 3 + 3) * components + j];
                        let v1 = &output[(cursor * 3 + 4) * components + j];
                        data.push(interpolate_hermite(v0, b0, v1, a1, t, range, ty));
                    }
                }
            }
        } else {
            let offset = if interpolation == InterpolationType::CubicSpline {
                cursor * 3 + 1
            } else {
                cursor
            };
            for j in 0..components {
                data.push(output[offset * components + j]);
            }
        }
    }

    data
}

/// The largest per-component delta of every keyframe in `data` from the
/// reference `value`.
fn get_max_delta(data: &[Attr], ty: AnimationPathType, value: &[Attr], components: usize) -> f32 {
    let mut result = 0.0f32;
    let mut i = 0;
    while i < data.len() {
        for j in 0..components {
            let delta = get_delta(&value[j], &data[i + j], ty);
            if result < delta {
                result = delta;
            }
        }
        i += components;
    }
    result
}

/// The uniform scale of a node's world transform (cube root of the 3x3
/// determinant magnitude).
fn get_world_scale(doc: &Document, node: usize) -> f32 {
    let mut t = [0.0f32; 16];
    node_transform_world(&doc.nodes, node, &mut t);

    let a0 = t[5] * t[10] - t[6] * t[9];
    let a1 = t[4] * t[10] - t[6] * t[8];
    let a2 = t[4] * t[9] - t[5] * t[8];
    let det = t[0] * a0 - t[1] * a1 + t[2] * a2;

    det.abs().powf(1.0 / 3.0)
}

/// The node's default value for a given animated path, used to detect tracks
/// that merely restate the node's rest pose.
fn get_base_transform(
    doc: &Document,
    components: usize,
    ty: AnimationPathType,
    node: usize,
) -> Vec<Attr> {
    let mut result = vec![Attr::default(); components];
    let n = &doc.nodes[node];

    match ty {
        AnimationPathType::Translation => result[0].f[..3].copy_from_slice(&n.translation),
        AnimationPathType::Rotation => result[0].f = n.rotation,
        AnimationPathType::Scale => result[0].f[..3].copy_from_slice(&n.scale),
        AnimationPathType::Weights => {
            let source = if !n.weights.is_empty() {
                Some(&n.weights)
            } else {
                n.mesh
                    .map(|m| &doc.meshes[m].weights)
                    .filter(|w| !w.is_empty())
            };
            if let Some(weights) = source {
                for (slot, &value) in result.iter_mut().zip(weights) {
                    slot.f[0] = value;
                }
            }
        }
        _ => {}
    }

    result
}

/// Resamples every track of an animation to the target frequency and flags
/// tracks that are constant (and, of those, redundant with the rest pose).
pub fn process_animation(doc: &Document, animation: &mut Animation, settings: &Settings) {
    let mut mint = f32::MAX;
    let mut maxt = 0.0f32;
    for track in &animation.tracks {
        mint = mint.min(track.time[0]);
        maxt = maxt.max(*track.time.last().unwrap());
    }

    mint = mint.min(maxt);
    animation.start = mint;

    if settings.anim_freq != 0 {
        // Round frame count up so a near-final keyframe is preserved.
        animation.frames = 1 + ((maxt - mint) * settings.anim_freq as f32 + 0.8) as i32;
    }

    for track in &mut animation.tracks {
        if settings.anim_freq != 0 {
            let sampling = Sampling {
                frames: animation.frames,
                mint: animation.start,
                freq: settings.anim_freq,
            };
            track.data = resample_keyframes(
                &track.time,
                &track.data,
                track.path,
                track.interpolation,
                track.components,
                &sampling,
            );
            track.time.clear();
            if track.interpolation == InterpolationType::CubicSpline {
                track.interpolation = InterpolationType::Linear;
            }
        }

        // get_max_delta assumes linear or step interpolation.
        if track.interpolation == InterpolationType::CubicSpline {
            continue;
        }

        let mut tolerance = get_delta_tolerance(track.path);

        if let Some(parent) = doc.nodes[track.node].parent {
            if track.path == AnimationPathType::Translation {
                let scale = get_world_scale(doc, parent);
                tolerance /= if scale == 0.0 { 1.0 } else { scale };
            }
        }

        let deviation = get_max_delta(
            &track.data,
            track.path,
            &track.data[..track.components],
            track.components,
        );

        if deviation <= tolerance {
            track.constant = true;
            track.time.clear();
            track.data.truncate(track.components);

            let base = get_base_transform(doc, track.components, track.path, track.node);
            track.dummy =
                get_max_delta(&track.data, track.path, &base, track.components) <= tolerance;
        }
    }
}

/// Differential tests comparing each animation helper against the C oracle.
#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_get_delta(l: *const f32, r: *const f32, ty: i32) -> f32;
        fn gp_get_delta_tolerance(ty: i32) -> f32;
        #[allow(clippy::too_many_arguments)]
        fn gp_resample_keyframes(
            input: *const f32,
            input_count: i32,
            output: *const f32,
            output_count: i32,
            ty: i32,
            interp: i32,
            components: i32,
            frames: i32,
            mint: f32,
            freq: i32,
            out_data: *mut f32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_process_animation(
            anim_freq: i32,
            num_nodes: i32,
            parents: *const i32,
            trs: *const f32,
            weights_counts: *const i32,
            weights: *const f32,
            num_tracks: i32,
            track_node: *const i32,
            track_path: *const i32,
            track_interp: *const i32,
            track_comp: *const i32,
            time_counts: *const i32,
            times: *const f32,
            data: *const f32,
            out_frames: *mut i32,
            out_start: *mut f32,
            out_constant: *mut i32,
            out_dummy: *mut i32,
            out_interp: *mut i32,
            out_data_counts: *mut i32,
            out_data: *mut f32,
        ) -> i32;
    }

    const PATHS: [AnimationPathType; 4] = [
        AnimationPathType::Translation,
        AnimationPathType::Rotation,
        AnimationPathType::Scale,
        AnimationPathType::Weights,
    ];
    const INTERPS: [InterpolationType; 3] = [
        InterpolationType::Linear,
        InterpolationType::Step,
        InterpolationType::CubicSpline,
    ];

    /// A random keyframe value for `ty`; rotations are normalized quaternions.
    fn rand_value(rng: &mut ChaCha8Rng, ty: AnimationPathType) -> Attr {
        if ty == AnimationPathType::Rotation {
            let mut q: [f32; 4] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
            let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if len > 0.0 {
                for c in &mut q {
                    *c /= len;
                }
            }
            Attr { f: q }
        } else {
            Attr {
                f: std::array::from_fn(|_| rng.gen_range(-3.0..3.0)),
            }
        }
    }

    /// Checks get_delta and get_delta_tolerance against the oracle over random
    /// values of every path type.
    #[test]
    fn get_delta_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(700);
        for _ in 0..200_000 {
            let ty = PATHS[rng.gen_range(0..4)];
            let l = rand_value(&mut rng, ty);
            let r = rand_value(&mut rng, ty);
            let rust = get_delta(&l, &r, ty);
            let oracle = unsafe { gp_get_delta(l.f.as_ptr(), r.f.as_ptr(), ty as i32) };
            assert_eq!(rust.to_bits(), oracle.to_bits(), "get_delta {ty:?}");
        }
        for ty in PATHS {
            let rust = get_delta_tolerance(ty);
            let oracle = unsafe { gp_get_delta_tolerance(ty as i32) };
            assert_eq!(rust.to_bits(), oracle.to_bits(), "tolerance {ty:?}");
        }
    }

    /// Checks resample_keyframes against the oracle over random tracks,
    /// interpolation modes, and timelines.
    #[test]
    fn resample_keyframes_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(701);

        for _ in 0..20000 {
            let ty = PATHS[rng.gen_range(0..4)];
            let interp = INTERPS[rng.gen_range(0..3)];
            let components: usize = rng.gen_range(1..4);
            let keyframes: usize = rng.gen_range(2..6);

            // Sorted input times, occasionally with a zero-length range.
            let mut input: Vec<f32> = (0..keyframes).map(|_| rng.gen_range(0.0..10.0)).collect();
            input.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if rng.gen_bool(0.2) && keyframes >= 2 {
                input[1] = input[0];
            }

            let per_key = if interp == InterpolationType::CubicSpline {
                3
            } else {
                1
            };
            let output: Vec<Attr> = (0..keyframes * per_key * components)
                .map(|_| rand_value(&mut rng, ty))
                .collect();

            let frames: i32 = rng.gen_range(1..12);
            let freq: i32 = rng.gen_range(5..40);
            let mint: f32 = rng.gen_range(-1.0..11.0);

            let rust = resample_keyframes(
                &input,
                &output,
                ty,
                interp,
                components,
                &Sampling { frames, mint, freq },
            );

            let out_floats: Vec<f32> = output.iter().flat_map(|a| a.f).collect();
            let mut out_data = vec![0.0f32; (frames as usize) * components * 4];
            let n = unsafe {
                gp_resample_keyframes(
                    input.as_ptr(),
                    input.len() as i32,
                    out_floats.as_ptr(),
                    output.len() as i32,
                    ty as i32,
                    interp as i32,
                    components as i32,
                    frames,
                    mint,
                    freq,
                    out_data.as_mut_ptr(),
                )
            };
            assert_eq!(rust.len(), n as usize, "resample count");
            let rust_floats: Vec<f32> = rust.iter().flat_map(|a| a.f).collect();
            for (k, (a, b)) in rust_floats.iter().zip(out_data.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "resample {ty:?} {interp:?} value {k}"
                );
            }
        }
    }

    /// Checks process_animation (resampling plus constant and dummy track
    /// detection) against the oracle over random node trees and tracks.
    #[test]
    fn process_animation_matches_oracle() {
        use crate::cgltf::Node;
        use crate::data::{Animation, Track};
        let mut rng = ChaCha8Rng::seed_from_u64(702);
        const NW: usize = 2; // morph weight count per node

        for _ in 0..20000 {
            let num_nodes: usize = rng.gen_range(1..4);
            let mut parents = Vec::new();
            let mut trs = Vec::new();
            let mut weights_counts = Vec::new();
            let mut weights = Vec::new();
            let mut nodes: Vec<Node> = Vec::new();

            for n in 0..num_nodes {
                let parent = if n > 0 && rng.gen_bool(0.5) {
                    Some(rng.gen_range(0..n))
                } else {
                    None
                };
                parents.push(parent.map_or(-1, |p| p as i32));
                let translation: [f32; 3] = std::array::from_fn(|_| rng.gen_range(-2.0..2.0));
                let mut rotation: [f32; 4] = std::array::from_fn(|_| rng.gen_range(-1.0..1.0));
                let rl = (rotation.iter().map(|x| x * x).sum::<f32>()).sqrt();
                if rl > 0.0 {
                    for c in &mut rotation {
                        *c /= rl;
                    }
                }
                let scale: [f32; 3] = std::array::from_fn(|_| rng.gen_range(0.1..2.0));
                let node_weights: Vec<f32> = (0..NW).map(|_| rng.gen_range(0.0..1.0)).collect();

                trs.extend_from_slice(&translation);
                trs.extend_from_slice(&rotation);
                trs.extend_from_slice(&scale);
                weights_counts.push(NW as i32);
                weights.extend_from_slice(&node_weights);
                weights.resize(weights.len() + (8 - NW), 0.0);

                nodes.push(Node {
                    parent,
                    translation,
                    rotation,
                    scale,
                    weights: node_weights,
                    ..Default::default()
                });
            }

            let anim_freq = [0i32, 5, 10][rng.gen_range(0..3)];
            let num_tracks: usize = rng.gen_range(1..3);
            let paths = [
                AnimationPathType::Translation,
                AnimationPathType::Rotation,
                AnimationPathType::Scale,
                AnimationPathType::Weights,
            ];

            let mut track_node = Vec::new();
            let mut track_path = Vec::new();
            let mut track_interp = Vec::new();
            let mut track_comp = Vec::new();
            let mut time_counts = Vec::new();
            let mut times = Vec::new();
            let mut data_flat = Vec::new();
            let mut tracks: Vec<Track> = Vec::new();

            for _ in 0..num_tracks {
                let node = rng.gen_range(0..num_nodes);
                let path = paths[rng.gen_range(0..4)];
                let interp = INTERPS[rng.gen_range(0..3)];
                let components = if path == AnimationPathType::Weights {
                    NW
                } else {
                    1
                };
                let keyframes: usize = rng.gen_range(2..5);

                let mut time: Vec<f32> = (0..keyframes).map(|_| rng.gen_range(0.0..3.0)).collect();
                time.sort_by(|a, b| a.partial_cmp(b).unwrap());

                let per_key = if interp == InterpolationType::CubicSpline {
                    3
                } else {
                    1
                };
                let constant_track = rng.gen_bool(0.4);
                let use_base = constant_track && rng.gen_bool(0.5);
                let base_value = || -> Attr {
                    match path {
                        AnimationPathType::Translation => Attr {
                            f: [
                                nodes[node].translation[0],
                                nodes[node].translation[1],
                                nodes[node].translation[2],
                                0.0,
                            ],
                        },
                        AnimationPathType::Rotation => Attr {
                            f: nodes[node].rotation,
                        },
                        AnimationPathType::Scale => Attr {
                            f: [
                                nodes[node].scale[0],
                                nodes[node].scale[1],
                                nodes[node].scale[2],
                                0.0,
                            ],
                        },
                        _ => Attr::default(),
                    }
                };
                let const_val = rand_value(&mut rng, path);
                let track_data: Vec<Attr> = (0..keyframes * per_key * components)
                    .map(|idx| {
                        let comp = idx % components;
                        if use_base && path != AnimationPathType::Weights {
                            base_value()
                        } else if use_base {
                            Attr {
                                f: [nodes[node].weights[comp], 0.0, 0.0, 0.0],
                            }
                        } else if constant_track {
                            const_val
                        } else {
                            rand_value(&mut rng, path)
                        }
                    })
                    .collect();

                track_node.push(node as i32);
                track_path.push(path as i32);
                track_interp.push(interp as i32);
                track_comp.push(components as i32);
                time_counts.push(keyframes as i32);
                times.extend_from_slice(&time);
                for a in &track_data {
                    data_flat.extend_from_slice(&a.f);
                }
                tracks.push(Track {
                    node,
                    path,
                    components,
                    interpolation: interp,
                    time,
                    data: track_data,
                    ..Default::default()
                });
            }

            let doc = Document {
                nodes,
                ..Default::default()
            };
            let mut animation = Animation {
                tracks,
                ..Default::default()
            };
            let settings = Settings {
                anim_freq,
                ..Default::default()
            };

            let mut out_frames = 0i32;
            let mut out_start = 0.0f32;
            let mut out_constant = vec![0i32; num_tracks];
            let mut out_dummy = vec![0i32; num_tracks];
            let mut out_interp = vec![0i32; num_tracks];
            let mut out_data_counts = vec![0i32; num_tracks];
            let mut out_data = vec![0.0f32; 4096];
            unsafe {
                gp_process_animation(
                    anim_freq,
                    num_nodes as i32,
                    parents.as_ptr(),
                    trs.as_ptr(),
                    weights_counts.as_ptr(),
                    weights.as_ptr(),
                    num_tracks as i32,
                    track_node.as_ptr(),
                    track_path.as_ptr(),
                    track_interp.as_ptr(),
                    track_comp.as_ptr(),
                    time_counts.as_ptr(),
                    times.as_ptr(),
                    data_flat.as_ptr(),
                    &mut out_frames,
                    &mut out_start,
                    out_constant.as_mut_ptr(),
                    out_dummy.as_mut_ptr(),
                    out_interp.as_mut_ptr(),
                    out_data_counts.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                );
            }

            process_animation(&doc, &mut animation, &settings);

            assert_eq!(animation.frames, out_frames, "frames");
            assert_eq!(animation.start.to_bits(), out_start.to_bits(), "start");
            let mut off = 0;
            for (t, track) in animation.tracks.iter().enumerate() {
                assert_eq!(track.constant as i32, out_constant[t], "constant {t}");
                assert_eq!(track.dummy as i32, out_dummy[t], "dummy {t}");
                assert_eq!(track.interpolation as i32, out_interp[t], "interp {t}");
                assert_eq!(
                    track.data.len() as i32,
                    out_data_counts[t],
                    "data count {t}"
                );
                let flat: Vec<f32> = track.data.iter().flat_map(|a| a.f).collect();
                for (k, &v) in flat.iter().enumerate() {
                    assert_eq!(v.to_bits(), out_data[off + k].to_bits(), "data {t}/{k}");
                }
                off += flat.len();
            }
        }
    }
}
