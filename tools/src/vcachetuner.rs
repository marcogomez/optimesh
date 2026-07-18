//! The differential-evolution tuner that derives the vertex-cache optimizer's
//! score tables: each candidate is a 16+8 weight vector, and fitness rewards
//! smaller encoded (and deflated) index buffers relative to the default table.
//!
//! Everything is deterministic: the PCG32 generator is seeded with a fixed
//! initializer, and candidate fitness values are independent, so parallel
//! evaluation returns bitwise-identical results in any schedule.

use crate::sdefl;
use optimesh::indexanalyzer::analyze_vertex_cache;
use optimesh::indexcodec::{encode_index_buffer, encode_index_buffer_bound};
use optimesh::indexgenerator::{generate_vertex_remap, remap_index_buffer};
use optimesh::vcacheoptimizer::{
    optimize_vertex_cache, optimize_vertex_cache_table, VertexScoreTable,
};
use optimesh::vfetchoptimizer::optimize_vertex_fetch_remap;

/// Number of cache-position weights being tuned.
pub const CACHE_SIZE_MAX: usize = 16;
/// Number of live-triangle weights being tuned.
pub const VALENCE_MAX: usize = 8;

/// A tuning target: its relative weight, vertex-cache model parameters (all
/// zero for the compression targets), and whether the encoded index buffer is
/// deflated before measuring.
pub struct Profile {
    pub weight: f32,
    pub cache: u32,
    pub warp: u32,
    pub triangle: u32,
    pub compression: bool,
}

/// The active tuning targets: encoded index size, plain and deflated.
pub const PROFILES: [Profile; 2] = [
    Profile {
        weight: 1.0,
        cache: 0,
        warp: 0,
        triangle: 0,
        compression: false,
    },
    Profile {
        weight: 1.0,
        cache: 0,
        warp: 0,
        triangle: 0,
        compression: true,
    },
];

/// One candidate: the score-table weights and the fitness they achieved.
#[derive(Clone, Copy, Default)]
pub struct State {
    pub cache: [f32; CACHE_SIZE_MAX],
    pub live: [f32; VALENCE_MAX],
    pub fitness: f32,
}

/// A tuning mesh: an index buffer plus each profile's metric under the default
/// score table (the baseline fitness is measured against).
pub struct Mesh {
    pub name: String,
    pub vertex_count: usize,
    pub indices: Vec<u32>,
    pub metric_base: [f32; PROFILES.len()],
}

/// A PCG32 pseudo-random generator. The [`Default`] impl seeds it with the
/// canonical PCG32 initializer, so the whole tuning run is reproducible.
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Default for Pcg32 {
    fn default() -> Self {
        Pcg32 {
            state: 0x853c_49e6_748f_ea9b,
            inc: 0xda3e_39cb_94b9_5bdb,
        }
    }
}

impl Pcg32 {
    /// Advances the state and returns the next 32-bit output (the PCG-XSH-RR
    /// permutation of the old state).
    pub fn rand32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc | 1);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        (xorshifted >> rot) | (xorshifted << (rot.wrapping_neg() & 31))
    }

    /// A float in `[0, 1)` from the next 32-bit output.
    pub fn rand01(&mut self) -> f32 {
        self.rand32() as f32 / (1u64 << 32) as f32
    }
}

/// A regular N x N grid mesh, the synthetic tuning target.
pub fn gridmesh(n: u32) -> Mesh {
    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for y in 0..n {
        for x in 0..n {
            indices.push(y * (n + 1) + x);
            indices.push(y * (n + 1) + (x + 1));
            indices.push((y + 1) * (n + 1) + x);

            indices.push((y + 1) * (n + 1) + x);
            indices.push(y * (n + 1) + (x + 1));
            indices.push((y + 1) * (n + 1) + (x + 1));
        }
    }
    Mesh {
        name: "grid".to_string(),
        vertex_count: ((n + 1) * (n + 1)) as usize,
        indices,
        metric_base: [0.0; PROFILES.len()],
    }
}

/// Loads an OBJ as a tuning target: triangulated, then welded by the full
/// position/normal/texcoord tuple. A missing file yields an empty mesh, with a
/// warning, so the target list keeps its shape.
pub fn objmesh(path: &str) -> Mesh {
    let Some(input) = std::fs::read(path).ok() else {
        println!("Error loading {path}: file not found");
        return Mesh {
            name: path.to_string(),
            vertex_count: 0,
            indices: Vec::new(),
            metric_base: [0.0; PROFILES.len()],
        };
    };
    let obj = gltfpack::fast_obj::read_obj(&input, Some(path));

    let mut total_indices = 0usize;
    for &fv in &obj.face_vertices {
        if fv > 2 {
            total_indices += 3 * (fv as usize - 2);
        }
    }

    // One 32-byte position/normal/texcoord tuple per triangulated corner,
    // fan-triangulated on the fly.
    let mut vertices = vec![[0f32; 8]; total_indices];
    let mut vertex_offset = 0usize;
    let mut index_offset = 0usize;

    for &fv in &obj.face_vertices {
        if fv <= 2 {
            index_offset += fv as usize;
            continue;
        }
        for j in 0..fv as usize {
            let gi = obj.indices[index_offset + j];
            let (p, n, t) = (gi.p as usize, gi.n as usize, gi.t as usize);
            let v = [
                obj.positions[p * 3],
                obj.positions[p * 3 + 1],
                obj.positions[p * 3 + 2],
                obj.normals[n * 3],
                obj.normals[n * 3 + 1],
                obj.normals[n * 3 + 2],
                obj.texcoords[t * 2],
                obj.texcoords[t * 2 + 1],
            ];

            if j >= 3 {
                vertices[vertex_offset] = vertices[vertex_offset - 3];
                vertices[vertex_offset + 1] = vertices[vertex_offset - 1];
                vertex_offset += 2;
            }
            vertices[vertex_offset] = v;
            vertex_offset += 1;
        }
        index_offset += fv as usize;
    }

    let vertex_bytes: Vec<u8> = vertices
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let mut remap = vec![0u32; total_indices];
    let total_vertices = generate_vertex_remap(&mut remap, None, &vertex_bytes, 32);

    let mut indices = vec![0u32; total_indices];
    remap_index_buffer(&mut indices, None, &remap);

    Mesh {
        name: path.to_string(),
        vertex_count: total_vertices,
        indices,
        metric_base: [0.0; PROFILES.len()],
    }
}

/// Deflates `data` at the tuner's level and returns the compressed size.
fn compress_size(data: &[u8]) -> usize {
    sdefl::deflate(data, sdefl::LEVEL_DEFAULT).len()
}

/// Evaluates every profile's metric for one mesh under `state`'s score table
/// (or the default table when absent).
pub fn compute_metric(state: Option<&State>, mesh: &Mesh, result: &mut [f32; PROFILES.len()]) {
    let mut indices = vec![0u32; mesh.indices.len()];

    if let Some(state) = state {
        let mut table = VertexScoreTable {
            cache: [0.0; 1 + CACHE_SIZE_MAX],
            live: [0.0; 1 + VALENCE_MAX],
        };
        table.cache[1..].copy_from_slice(&state.cache);
        table.live[1..].copy_from_slice(&state.live);
        optimize_vertex_cache_table(&mut indices, &mesh.indices, mesh.vertex_count, &table);
    } else {
        optimize_vertex_cache(&mut indices, &mesh.indices, mesh.vertex_count);
    }

    // Canonicalize the index values by fetch order so encoding sees the same
    // stream regardless of input vertex numbering.
    let mut remap = vec![0u32; mesh.vertex_count];
    optimize_vertex_fetch_remap(&mut remap, &indices);
    for index in &mut indices {
        *index = remap[*index as usize];
    }

    let mut ibuf = Vec::new();
    for profile in &PROFILES {
        if profile.cache == 0 {
            ibuf = vec![0u8; encode_index_buffer_bound(indices.len(), mesh.vertex_count)];
            let size = encode_index_buffer(&mut ibuf, &indices);
            ibuf.truncate(size);
        }
    }

    for (slot, profile) in result.iter_mut().zip(&PROFILES) {
        if profile.cache != 0 {
            let stats = analyze_vertex_cache(
                &indices,
                mesh.vertex_count,
                profile.cache,
                profile.warp,
                profile.triangle,
            );
            *slot = stats.atvr;
        } else {
            // Profile 0 measures the raw encoded size; profile 1 the size after
            // deflate.
            let csize = if profile.compression {
                compress_size(&ibuf)
            } else {
                ibuf.len()
            };
            *slot = (csize as f64 / (indices.len() / 3) as f64) as f32;
        }
    }
}

/// A candidate's fitness: the weighted mean of per-mesh improvements over the
/// default table.
pub fn fitness_score(state: &State, meshes: &[Mesh]) -> f32 {
    let mut result = 0f32;
    let mut count = 0f32;

    for mesh in meshes {
        let mut metric = [0f32; PROFILES.len()];
        compute_metric(Some(state), mesh, &mut metric);

        for (i, profile) in PROFILES.iter().enumerate() {
            result += mesh.metric_base[i] / metric[i] * profile.weight;
            count += profile.weight;
        }
    }

    result / count
}

/// The initial population: `count` candidates with uniformly random weights,
/// each scored for fitness.
pub fn gen0(count: usize, meshes: &[Mesh], rng: &mut Pcg32) -> Vec<State> {
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        let mut state = State::default();
        for slot in &mut state.cache {
            *slot = rng.rand01();
        }
        for slot in &mut state.live {
            *slot = rng.rand01();
        }
        state.fitness = fitness_score(&state, meshes);
        result.push(state);
    }
    result
}

/// One differential-evolution generation (DE/rand/1/bin) with fixed crossover
/// and differential-weight constants: each candidate is challenged by a mutant
/// drawn from three distinct others and keeps its slot only if fitter. Returns
/// the best candidate and its fitness.
pub fn gen_n(seed: &mut [State], meshes: &[Mesh], rng: &mut Pcg32) -> (State, f32) {
    const CROSSOVER: f32 = 0.8803;
    const WEIGHT: f32 = 0.4717;

    let mut result = vec![State::default(); seed.len()];

    for i in 0..seed.len() {
        loop {
            let a = (rng.rand32() as usize) % seed.len();
            let b = (rng.rand32() as usize) % seed.len();
            let c = (rng.rand32() as usize) % seed.len();

            if a == b || a == c || b == c || a == i || b == i || c == i {
                continue;
            }

            let rc = (rng.rand32() as usize) % CACHE_SIZE_MAX;
            let rl = (rng.rand32() as usize) % VALENCE_MAX;

            for j in 0..CACHE_SIZE_MAX {
                let r = rng.rand01();
                result[i].cache[j] = if r < CROSSOVER || j == rc {
                    (seed[a].cache[j] + WEIGHT * (seed[b].cache[j] - seed[c].cache[j]))
                        .clamp(0.0, 1.0)
                } else {
                    seed[i].cache[j]
                };
            }

            for j in 0..VALENCE_MAX {
                let r = rng.rand01();
                result[i].live[j] = if r < CROSSOVER || j == rl {
                    (seed[a].live[j] + WEIGHT * (seed[b].live[j] - seed[c].live[j])).clamp(0.0, 1.0)
                } else {
                    seed[i].live[j]
                };
            }

            break;
        }
    }

    // Fitness values are independent, so evaluating them in parallel keeps
    // results bitwise identical to a serial pass.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let chunk = result.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for part in result.chunks_mut(chunk) {
            scope.spawn(|| {
                for state in part {
                    state.fitness = fitness_score(state, meshes);
                }
            });
        }
    });

    let mut best = State::default();
    let mut bestfit = 0f32;

    for (slot, challenger) in seed.iter_mut().zip(result) {
        if challenger.fitness > slot.fitness {
            *slot = challenger;
        }
        if slot.fitness > bestfit {
            best = *slot;
            bestfit = slot.fitness;
        }
    }

    (best, bestfit)
}

/// Restores a population from `path` (25 little-endian f32 words per state).
pub fn load_state(path: &str) -> Option<Vec<State>> {
    let data = std::fs::read(path).ok()?;
    let mut result = Vec::new();
    for chunk in data.chunks_exact(25 * 4) {
        let mut words = chunk
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4-byte chunk")));
        let mut state = State::default();
        for slot in &mut state.cache {
            *slot = words.next().expect("25 words per state");
        }
        for slot in &mut state.live {
            *slot = words.next().expect("25 words per state");
        }
        state.fitness = words.next().expect("25 words per state");
        result.push(state);
    }
    Some(result)
}

/// Saves the population to `path` in the [`load_state`] format.
pub fn save_state(path: &str, states: &[State]) -> bool {
    let mut data = Vec::with_capacity(states.len() * 25 * 4);
    for state in states {
        for value in state
            .cache
            .iter()
            .chain(&state.live)
            .chain(std::iter::once(&state.fitness))
        {
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, data).is_ok()
}

/// Prints a candidate's weights.
pub fn dump_state(state: &State) {
    print!("cache:");
    for v in &state.cache {
        print!(" {v:.3}");
    }
    println!();

    print!("live:");
    for v in &state.live {
        print!(" {v:.3}");
    }
    println!();
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;

    // The C reference tuner: it runs `generations` DE generations from the same
    // fixed seed, writes the final population into `out_states` and the best
    // candidate into `out_best`, and returns the population size.
    extern "C" {
        fn tools_tuner_run(
            grid_n: i32,
            pop_size: i32,
            generations: i32,
            out_states: *mut f32,
            out_best: *mut f32,
        ) -> i32;
    }

    /// A candidate's 24 weights and its fitness as raw f32 bit patterns, so
    /// comparisons against the oracle are exact rather than tolerance-based.
    fn state_words(state: &State) -> Vec<u32> {
        state
            .cache
            .iter()
            .chain(&state.live)
            .chain(std::iter::once(&state.fitness))
            .map(|f| f.to_bits())
            .collect()
    }

    /// Runs several full evolution generations on both sides from the fixed
    /// PCG32 seed and requires every candidate (and the best) to be bitwise
    /// identical: RNG stream, crossover decisions, metric math, encoded index
    /// sizes, and deflated sizes all have to line up for this to hold.
    #[test]
    fn tuner_generations_match_oracle() {
        let _guard = crate::oracle_lock();
        const GRID: u32 = 30;
        const POP: usize = 16;
        const GENERATIONS: usize = 4;

        optimesh::indexcodec::set_encode_index_version(1);
        let mut rng = Pcg32::default();

        let mut meshes = vec![gridmesh(GRID)];
        for mesh in &mut meshes {
            let mut base = [0f32; PROFILES.len()];
            compute_metric(None, mesh, &mut base);
            mesh.metric_base = base;
        }

        let mut pop = gen0(POP, &meshes, &mut rng);
        let mut best = State::default();
        for _ in 0..GENERATIONS {
            let (b, _) = gen_n(&mut pop, &meshes, &mut rng);
            best = b;
        }

        let mut want_states = vec![0f32; POP * 25];
        let mut want_best = vec![0f32; 25];
        let n = unsafe {
            tools_tuner_run(
                GRID as i32,
                POP as i32,
                GENERATIONS as i32,
                want_states.as_mut_ptr(),
                want_best.as_mut_ptr(),
            )
        };
        assert_eq!(n as usize, POP);

        for (i, state) in pop.iter().enumerate() {
            let want: Vec<u32> = want_states[i * 25..(i + 1) * 25]
                .iter()
                .map(|f| f.to_bits())
                .collect();
            assert_eq!(state_words(state), want, "population state {i}");
        }
        let want: Vec<u32> = want_best.iter().map(|f| f.to_bits()).collect();
        assert_eq!(state_words(&best), want, "best state");
    }

    /// The state file round-trips through save and load unchanged.
    #[test]
    fn state_file_roundtrips() {
        let mut rng = Pcg32::default();
        let states: Vec<State> = (0..7)
            .map(|_| {
                let mut s = State::default();
                for v in &mut s.cache {
                    *v = rng.rand01();
                }
                for v in &mut s.live {
                    *v = rng.rand01();
                }
                s.fitness = rng.rand01();
                s
            })
            .collect();

        let path = std::env::temp_dir().join(format!("tuner_state_{}", std::process::id()));
        assert!(save_state(path.to_str().expect("utf-8 temp path"), &states));
        let loaded = load_state(path.to_str().expect("utf-8 temp path")).expect("state loads");
        std::fs::remove_file(&path).ok();

        assert_eq!(states.len(), loaded.len());
        for (a, b) in states.iter().zip(&loaded) {
            assert_eq!(state_words(a), state_words(b));
        }
    }
}

/// Prints each mesh's metrics under `state` and the mean improvement over the
/// baselines.
pub fn dump_stats(state: &State, meshes: &[Mesh]) {
    let mut improvement = [0f32; PROFILES.len()];

    for mesh in meshes {
        let mut metric = [0f32; PROFILES.len()];
        compute_metric(Some(state), mesh, &mut metric);

        print!(" {}", mesh.name);
        for m in metric {
            print!(" {m:.6}");
        }

        for (acc, (base, m)) in improvement
            .iter_mut()
            .zip(mesh.metric_base.iter().zip(metric))
        {
            *acc += base / m;
        }
    }

    print!("; improvement");
    for acc in improvement {
        print!(" {:.6}", acc / meshes.len() as f32);
    }

    println!();
}
