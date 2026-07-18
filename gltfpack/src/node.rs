//! Node-level helpers: scene-graph pruning (which nodes to keep and how to
//! reindex them) and decomposing world matrices back into translation,
//! rotation, and scale for animation sampling and node serialization.

use crate::cgltf::Document;
use crate::data::{Animation, Mesh, NodeInfo, Settings};

/// Assigns each node the scene it belongs to (via its root), marking nodes
/// shared across scenes with -2.
pub fn mark_scenes(doc: &Document, nodes: &mut [NodeInfo]) {
    for ni in nodes.iter_mut() {
        ni.scene = -1;
    }

    for (i, scene) in doc.scenes.iter().enumerate() {
        for &node in &scene.nodes {
            let ni = &mut nodes[node];
            ni.scene = if ni.scene >= 0 { -2 } else { i as i32 };
        }
    }

    for i in 0..doc.nodes.len() {
        let mut root = i;
        while let Some(p) = doc.nodes[root].parent {
            root = p;
        }
        nodes[i].scene = nodes[root].scene;
    }
}

/// Marks nodes driven by a non-redundant animation track, propagating the
/// animated flag down to descendants.
pub fn mark_animated(doc: &Document, nodes: &mut [NodeInfo], animations: &[Animation]) {
    for animation in animations {
        for track in &animation.tracks {
            if !track.dummy {
                nodes[track.node].animated_path_mask |= 1u32 << track.path as u32;
            }
        }
    }

    for i in 0..doc.nodes.len() {
        let mut animated = nodes[i].animated;
        let mut node = Some(i);
        while let Some(n) = node {
            animated |= nodes[n].animated_path_mask != 0;
            node = doc.nodes[n].parent;
        }
        nodes[i].animated = animated;
    }
}

/// Marks every node that must be retained: skin joints, animated nodes, mesh
/// placements, light/camera carriers, and (optionally) named nodes.
pub fn mark_needed_nodes(
    doc: &Document,
    nodes: &mut [NodeInfo],
    meshes: &[Mesh],
    animations: &[Animation],
    settings: &Settings,
) {
    for skin in &doc.skins {
        for &joint in &skin.joints {
            nodes[joint].keep = true;
        }
    }

    for animation in animations {
        for track in &animation.tracks {
            if settings.anim_const || !track.dummy {
                nodes[track.node].keep = true;
            }
        }
    }

    for mesh in meshes {
        for &node in &mesh.nodes {
            nodes[node].keep = true;
        }
    }

    for (i, node) in doc.nodes.iter().enumerate() {
        if node.light.is_some() || node.camera.is_some() {
            nodes[i].keep = true;
        }
    }

    if settings.keep_nodes {
        for (i, node) in doc.nodes.iter().enumerate() {
            if node.name.as_deref().is_some_and(|n| !n.is_empty()) {
                nodes[i].keep = true;
            }
        }
    }
}

/// Extends retention up each kept node's ancestry, then assigns sequential
/// output indices to the kept nodes starting at `node_offset`.
pub fn remap_nodes(doc: &Document, nodes: &mut [NodeInfo], node_offset: &mut usize) {
    for i in 0..doc.nodes.len() {
        if !nodes[i].keep {
            continue;
        }
        let mut node = Some(i);
        while let Some(n) = node {
            nodes[n].keep = true;
            node = doc.nodes[n].parent;
        }
    }

    for ni in nodes.iter_mut() {
        if ni.keep {
            ni.remap = *node_offset as i32;
            *node_offset += 1;
        }
    }
}

/// Decomposes a column-major affine matrix into translation, a unit rotation
/// quaternion, and scale (with the sign of a mirroring transform folded into
/// the scale). Uses Mike Day's branchless matrix-to-quaternion conversion.
pub fn decompose_transform(transform: &[f32; 16]) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let m = |i: usize, j: usize| transform[i * 4 + j];

    let translation = [m(3, 0), m(3, 1), m(3, 2)];

    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(2, 1) * m(1, 2))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));

    let sign = if det < 0.0 { -1.0 } else { 1.0 };

    let scale = [
        (m(0, 0) * m(0, 0) + m(0, 1) * m(0, 1) + m(0, 2) * m(0, 2)).sqrt() * sign,
        (m(1, 0) * m(1, 0) + m(1, 1) * m(1, 1) + m(1, 2) * m(1, 2)).sqrt() * sign,
        (m(2, 0) * m(2, 0) + m(2, 1) * m(2, 1) + m(2, 2) * m(2, 2)).sqrt() * sign,
    ];

    let rsx = if scale[0] == 0.0 { 0.0 } else { 1.0 / scale[0] };
    let rsy = if scale[1] == 0.0 { 0.0 } else { 1.0 / scale[1] };
    let rsz = if scale[2] == 0.0 { 0.0 } else { 1.0 / scale[2] };

    let (r00, r10, r20) = (m(0, 0) * rsx, m(1, 0) * rsy, m(2, 0) * rsz);
    let (r01, r11, r21) = (m(0, 1) * rsx, m(1, 1) * rsy, m(2, 1) * rsz);
    let (r02, r12, r22) = (m(0, 2) * rsx, m(1, 2) * rsy, m(2, 2) * rsz);

    let qc: usize = if r22 < 0.0 {
        if r00 > r11 {
            0
        } else {
            1
        }
    } else if r00 < -r11 {
        2
    } else {
        3
    };
    let qs1 = if qc & 2 != 0 { -1.0 } else { 1.0 };
    let qs2 = if qc & 1 != 0 { -1.0 } else { 1.0 };
    let qs3 = if (qc as i32 - 1) & 2 != 0 { -1.0 } else { 1.0 };

    let qt = 1.0 - qs3 * r00 - qs2 * r11 - qs1 * r22;
    let qs = 0.5 / qt.sqrt();

    let mut rotation = [0.0f32; 4];
    rotation[qc] = qs * qt;
    rotation[qc ^ 1] = qs * (r01 + qs1 * r10);
    rotation[qc ^ 2] = qs * (r20 + qs2 * r02);
    rotation[qc ^ 3] = qs * (r12 + qs3 * r21);

    (translation, rotation, scale)
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::cgltf::{parse, AnimationPathType};
    use crate::data::{Animation, Stream, Track};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_decompose_transform(
            transform: *const f32,
            translation: *mut f32,
            rotation: *mut f32,
            scale: *mut f32,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_mark_nodes(
            json: *const u8,
            len: i32,
            num_meshes: i32,
            mesh_node_counts: *const i32,
            mesh_node_data: *const i32,
            num_tracks: i32,
            track_node: *const i32,
            track_path: *const i32,
            track_dummy: *const i32,
            anim_const: i32,
            keep_nodes: i32,
            out_scene: *mut i32,
            out_keep: *mut i32,
            out_animated: *mut i32,
            out_mask: *mut u32,
            out_remap: *mut i32,
            out_node_count: *mut i32,
        ) -> i32;
    }

    /// Scene assignment, animated-flag propagation, retention marking, and
    /// remapping over random node forests (carrying skins, cameras, named
    /// nodes, meshes, and animation tracks) reproduce the oracle's per-node
    /// fields and kept-node count.
    #[test]
    fn mark_nodes_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(800);

        for _ in 0..20000 {
            let n: usize = rng.gen_range(2..8);

            // Build a forest: each node may pick an earlier node as parent.
            let parent: Vec<Option<usize>> = (0..n)
                .map(|i| {
                    if i > 0 && rng.gen_bool(0.6) {
                        Some(rng.gen_range(0..i))
                    } else {
                        None
                    }
                })
                .collect();
            let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (i, &p) in parent.iter().enumerate() {
                if let Some(p) = p {
                    children[p].push(i);
                }
            }
            let roots: Vec<usize> = (0..n).filter(|&i| parent[i].is_none()).collect();

            let join = |v: &[usize]| {
                v.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };

            let node_json: Vec<String> = (0..n)
                .map(|i| {
                    let mut fields = Vec::new();
                    if !children[i].is_empty() {
                        fields.push(format!("\"children\":[{}]", join(&children[i])));
                    }
                    if rng.gen_bool(0.3) {
                        fields.push("\"camera\":0".to_string());
                    }
                    if rng.gen_bool(0.3) {
                        fields.push(format!("\"name\":\"n{i}\""));
                    }
                    format!("{{{}}}", fields.join(","))
                })
                .collect();

            let num_scenes = rng.gen_range(1..=2);
            let scene_json: Vec<String> = (0..num_scenes)
                .map(|_| {
                    let sel: Vec<usize> = roots
                        .iter()
                        .copied()
                        .filter(|_| rng.gen_bool(0.6))
                        .collect();
                    format!("{{\"nodes\":[{}]}}", join(&sel))
                })
                .collect();

            let joints: Vec<usize> = (0..n).filter(|_| rng.gen_bool(0.35)).collect();
            let skin_json = if joints.is_empty() {
                String::new()
            } else {
                format!(",\"skins\":[{{\"joints\":[{}]}}]", join(&joints))
            };

            let json = format!(
                "{{\"asset\":{{\"version\":\"2.0\"}},\
                 \"cameras\":[{{\"type\":\"perspective\",\"perspective\":{{\"yfov\":1.0,\"znear\":0.1}}}}],\
                 \"nodes\":[{}],\"scenes\":[{}]{}}}",
                node_json.join(","),
                scene_json.join(","),
                skin_json
            );
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");
            assert_eq!(doc.nodes.len(), n);

            // Synthetic meshes referencing nodes.
            let num_meshes: usize = rng.gen_range(0..3);
            let mut mesh_node_counts = Vec::new();
            let mut mesh_node_data = Vec::new();
            let mut meshes: Vec<Mesh> = Vec::new();
            for _ in 0..num_meshes {
                let mnodes: Vec<usize> = (0..n).filter(|_| rng.gen_bool(0.3)).collect();
                mesh_node_counts.push(mnodes.len() as i32);
                mesh_node_data.extend(mnodes.iter().map(|&x| x as i32));
                meshes.push(Mesh {
                    nodes: mnodes,
                    streams: vec![Stream::default()],
                    ..Default::default()
                });
            }

            // Synthetic animation tracks.
            let num_tracks: usize = rng.gen_range(0..4);
            let paths = [
                AnimationPathType::Translation,
                AnimationPathType::Rotation,
                AnimationPathType::Scale,
                AnimationPathType::Weights,
            ];
            let mut track_node = Vec::new();
            let mut track_path = Vec::new();
            let mut track_dummy = Vec::new();
            let mut tracks: Vec<Track> = Vec::new();
            for _ in 0..num_tracks {
                let node = rng.gen_range(0..n);
                let path = paths[rng.gen_range(0..4)];
                let dummy = rng.gen_bool(0.5);
                track_node.push(node as i32);
                track_path.push(path as i32);
                track_dummy.push(dummy as i32);
                tracks.push(Track {
                    node,
                    path,
                    dummy,
                    ..Default::default()
                });
            }
            let animations = vec![Animation {
                tracks,
                ..Default::default()
            }];

            let anim_const = rng.gen_bool(0.5);
            let keep_nodes = rng.gen_bool(0.5);
            let settings = Settings {
                anim_const,
                keep_nodes,
                ..Default::default()
            };

            let mut out_scene = vec![0i32; n];
            let mut out_keep = vec![0i32; n];
            let mut out_animated = vec![0i32; n];
            let mut out_mask = vec![0u32; n];
            let mut out_remap = vec![0i32; n];
            let mut out_count = 0i32;
            let node_offset = unsafe {
                gp_mark_nodes(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    num_meshes as i32,
                    mesh_node_counts.as_ptr(),
                    mesh_node_data.as_ptr(),
                    num_tracks as i32,
                    track_node.as_ptr(),
                    track_path.as_ptr(),
                    track_dummy.as_ptr(),
                    anim_const as i32,
                    keep_nodes as i32,
                    out_scene.as_mut_ptr(),
                    out_keep.as_mut_ptr(),
                    out_animated.as_mut_ptr(),
                    out_mask.as_mut_ptr(),
                    out_remap.as_mut_ptr(),
                    &mut out_count,
                )
            };
            assert_eq!(out_count, n as i32, "node count\n{json}");

            let mut nodes = vec![NodeInfo::default(); n];
            mark_scenes(&doc, &mut nodes);
            mark_animated(&doc, &mut nodes, &animations);
            mark_needed_nodes(&doc, &mut nodes, &meshes, &animations, &settings);
            let mut offset = 0usize;
            remap_nodes(&doc, &mut nodes, &mut offset);

            assert_eq!(offset as i32, node_offset, "node_offset\n{json}");
            for i in 0..n {
                assert_eq!(nodes[i].scene, out_scene[i], "scene {i}\n{json}");
                assert_eq!(nodes[i].keep as i32, out_keep[i], "keep {i}\n{json}");
                assert_eq!(
                    nodes[i].animated as i32, out_animated[i],
                    "animated {i}\n{json}"
                );
                assert_eq!(nodes[i].animated_path_mask, out_mask[i], "mask {i}\n{json}");
                assert_eq!(nodes[i].remap, out_remap[i], "remap {i}\n{json}");
            }
        }
    }

    /// Decomposing random affine matrices into translation, a rotation
    /// quaternion, and scale reproduces the oracle bit for bit, covering both
    /// mirrored (negative-determinant) and non-mirrored bases.
    #[test]
    fn decompose_transform_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(500);

        for _ in 0..200_000 {
            // Fill the upper-left 3x3 with random entries plus a random
            // translation, forming an arbitrary affine matrix. Its determinant
            // sign is random, so both the mirrored and non-mirrored decomposition
            // paths get exercised.
            let mut transform = [0.0f32; 16];
            for c in 0..3 {
                for r in 0..3 {
                    transform[c * 4 + r] = rng.gen_range(-2.0..2.0);
                }
            }
            transform[12] = rng.gen_range(-5.0..5.0);
            transform[13] = rng.gen_range(-5.0..5.0);
            transform[14] = rng.gen_range(-5.0..5.0);
            transform[15] = 1.0;

            let (t, r, s) = decompose_transform(&transform);

            let mut ot = [0.0f32; 3];
            let mut orr = [0.0f32; 4];
            let mut os = [0.0f32; 3];
            unsafe {
                gp_decompose_transform(
                    transform.as_ptr(),
                    ot.as_mut_ptr(),
                    orr.as_mut_ptr(),
                    os.as_mut_ptr(),
                )
            };

            for k in 0..3 {
                assert_eq!(t[k].to_bits(), ot[k].to_bits(), "translation");
                assert_eq!(s[k].to_bits(), os[k].to_bits(), "scale");
            }
            for k in 0..4 {
                assert_eq!(r[k].to_bits(), orr[k].to_bits(), "rotation");
            }
        }
    }
}
