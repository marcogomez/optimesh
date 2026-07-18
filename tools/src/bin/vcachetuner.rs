//! Tunes the vertex-cache optimizer's score tables by differential evolution,
//! optimizing encoded (and deflated) index-buffer size against a 50x50 grid
//! plus any OBJ meshes given as arguments.
//!
//! Runs forever, printing each generation's best fitness (with per-mesh detail
//! every tenth generation) and the best weight vectors, and checkpointing the
//! population to `mutator.state` so a run can resume where it stopped.

use meshopt_tools::vcachetuner::{
    compute_metric, dump_state, dump_stats, gen0, gen_n, gridmesh, load_state, objmesh, save_state,
    Mesh, Pcg32,
};
use optimesh::indexcodec::set_encode_index_version;

/// Builds the tuning targets, seeds or restores the population, then evolves it
/// forever, printing and checkpointing each generation's best.
fn main() {
    set_encode_index_version(1);

    let mut rng = Pcg32::default();

    let mut meshes: Vec<Mesh> = vec![gridmesh(50)];
    for path in std::env::args().skip(1) {
        meshes.push(objmesh(&path));
    }

    let mut total_triangles = 0usize;
    for mesh in &mut meshes {
        let mut base = mesh.metric_base;
        compute_metric(None, mesh, &mut base);
        mesh.metric_base = base;

        total_triangles += mesh.indices.len() / 3;
    }

    let mut pop = match load_state("mutator.state") {
        Some(pop) => {
            println!("Loaded {} state vectors", pop.len());
            pop
        }
        None => gen0(95, &meshes, &mut rng),
    };

    println!(
        "{} meshes, {:.1}M triangles",
        meshes.len(),
        total_triangles as f64 / 1e6
    );

    let mut gen = 0u32;
    loop {
        let (best, bestfit) = gen_n(&mut pop, &meshes, &mut rng);
        gen += 1;

        if gen.is_multiple_of(10) {
            print!("{gen}: fitness {bestfit:.6};");
            dump_stats(&best, &meshes);
        } else {
            println!("{gen}: fitness {bestfit:.6}");
        }

        dump_state(&best);

        if save_state("mutator.state-temp", &pop)
            && std::fs::rename("mutator.state-temp", "mutator.state").is_ok()
        {
        } else {
            println!("ERROR: Can't save state");
        }
    }
}
