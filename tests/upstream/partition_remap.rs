//! Cluster partitioning, custom vertex remapping, and empty-input tests.

use optimesh::indexgenerator::generate_vertex_remap_custom;
use optimesh::overdrawoptimizer::optimize_overdraw;
use optimesh::partition::partition_clusters;
use optimesh::vcacheoptimizer::{optimize_vertex_cache, optimize_vertex_cache_fifo};

/// Adjacency-only partitioning of four connected clusters: target sizes of
/// one, two, and four clusters per partition collapse to four, two, and one
/// partitions.
#[test]
fn partition_basic() {
    // 0   1   2
    //     3
    // 4 5 6 7 8
    //     9
    // 10 11  12
    let ci: [u32; 24] = [
        0, 1, 3, 4, 5, 6, 1, 2, 3, 6, 7, 8, 4, 5, 6, 9, 10, 11, 6, 7, 8, 9, 11, 12,
    ];
    let cc = [6u32; 4];
    let mut part = [0u32; 4];

    assert_eq!(partition_clusters(&mut part, &ci, &cc, None, 13, 0, 1), 4);
    assert_eq!(part, [0, 1, 2, 3]);

    assert_eq!(partition_clusters(&mut part, &ci, &cc, None, 13, 0, 2), 2);
    assert_eq!(part, [0, 0, 1, 1]);

    assert_eq!(partition_clusters(&mut part, &ci, &cc, None, 13, 0, 4), 1);
    assert_eq!(part, [0, 0, 0, 0]);
}

/// Without positions the clusters sharing a vertex merge by adjacency; adding
/// positions makes the spatial layout pick a different pair to merge.
#[test]
fn partition_spatial() {
    let ci: [u32; 9] = [0, 1, 2, 0, 3, 4, 0, 5, 6];
    let vb: [f32; 21] = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        0.0, -1.0, 0.0,
    ];
    let cc = [3u32; 3];
    let mut part = [0u32; 3];

    assert_eq!(partition_clusters(&mut part, &ci, &cc, None, 7, 0, 2), 2);
    assert_eq!(part, [0, 0, 1]);

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, Some(&vb), 7, 12, 2),
        2
    );
    assert_eq!(part, [0, 1, 0]);
}

/// Clusters with no shared vertices stay separate under adjacency, but
/// positions let the two spatially close clusters merge while the distant one
/// stays apart.
#[test]
fn partition_spatial_merge() {
    let ci: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let vb: [f32; 27] = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0,
        10.0, 0.0, 0.0, 10.0, 1.0, 0.0, 10.0, 2.0, 0.0,
    ];
    let cc = [3u32; 3];
    let mut part = [0u32; 3];

    assert_eq!(partition_clusters(&mut part, &ci, &cc, None, 9, 0, 2), 3);
    assert_eq!(part, [0, 1, 2]);

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, Some(&vb), 9, 12, 2),
        2
    );
    assert_eq!(part, [0, 0, 1]);
}

/// The custom equality callback overrides positional welding: the default
/// welds by float value, an always-equal callback matches that, and an
/// always-different callback keeps every vertex distinct.
#[test]
fn remap_custom() {
    let vb: [f32; 18] = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -0.0, 1.0,
    ];

    let mut remap = [0u32; 6];

    // No callback: positions weld by float value, so -0 and 0 are one vertex.
    let res = generate_vertex_remap_custom(&mut remap, None, &vb, 12, None);
    assert_eq!(res, 4);
    assert_eq!(remap, [0, 1, 2, 3, 1, 3]);

    // An always-equal callback matches the default welding.
    let res = generate_vertex_remap_custom(&mut remap, None, &vb, 12, Some(&|_, _| true));
    assert_eq!(res, 4);
    assert_eq!(remap, [0, 1, 2, 3, 1, 3]);

    // An always-different callback keeps every vertex distinct.
    let res = generate_vertex_remap_custom(&mut remap, None, &vb, 12, Some(&|_, _| false));
    assert_eq!(res, 6);
    assert_eq!(remap, [0, 1, 2, 3, 4, 5]);
}

/// Empty inputs to the vertex-cache and overdraw optimizers do nothing without
/// panicking or reading out of bounds.
#[test]
fn empty_mesh() {
    optimize_vertex_cache(&mut [], &[], 0);
    optimize_vertex_cache_fifo(&mut [], &[], 0, 16);
    optimize_overdraw(&mut [], &[], &[], 0, 12, 1.0);
}
