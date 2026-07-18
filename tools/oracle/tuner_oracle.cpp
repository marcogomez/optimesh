/* Exposes the vendored vcachetuner's evolution loop for differential testing.
   The tool is #included with main and its sdefl instantiation renamed (the
   sdefl oracle library already defines those symbols); its free functions and
   the global PCG32 state are then reachable directly. Built with NDEBUG for
   release semantics: the tuner canonicalizes indices via optimizeVertexFetch
   with a zero vertex size, which debug asserts would reject. */
#define sdefl_bound tuner_sdefl_bound
#define sdeflate tuner_sdeflate
#define zsdeflate tuner_zsdeflate
#define main tuner_main_unused
#include "vendor/tools/vcachetuner.cpp"
#undef main

#include <string.h>

extern "C" int tools_tuner_run(int grid_n, int pop_size, int generations, float* out_states, float* out_best)
{
	rngstate.state = 0x853c49e6748fea9bULL;
	rngstate.inc = 0xda3e39cb94b95bdbULL;
	meshopt_encodeIndexVersion(1);

	std::vector<Mesh> meshes;
	meshes.push_back(gridmesh(grid_n));
	for (auto& mesh : meshes)
		compute_metric(nullptr, mesh, mesh.metric_base);

	std::vector<State> pop = gen0(pop_size, meshes);
	State best = {};
	for (int g = 0; g < generations; ++g)
	{
		std::pair<State, float> r = genN(pop, meshes);
		best = r.first;
	}

	for (size_t i = 0; i < pop.size(); ++i)
		memcpy(out_states + i * 25, &pop[i], sizeof(State));
	memcpy(out_best, &best, sizeof(State));
	return (int)pop.size();
}
