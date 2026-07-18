// C-callable wrappers around gltfpack's animation resampling. Including
// animation.cpp brings its file-static interpolation/resampling helpers into
// scope; cgltf_node_transform_world is linked from the cgltf oracle.

#include "gltfpack.h"

#include "animation.cpp"

#include <vector>

extern "C" float gp_get_delta(const float* l, const float* r, int type)
{
	Attr la, ra;
	for (int k = 0; k < 4; ++k)
	{
		la.f[k] = l[k];
		ra.f[k] = r[k];
	}
	return getDelta(la, ra, (cgltf_animation_path_type)type);
}

extern "C" float gp_get_delta_tolerance(int type)
{
	return getDeltaTolerance((cgltf_animation_path_type)type);
}

extern "C" int gp_process_animation(
    int anim_freq,
    int num_nodes, const int* parents, const float* trs, const int* weights_counts, const float* weights,
    int num_tracks, const int* track_node, const int* track_path, const int* track_interp, const int* track_comp,
    const int* time_counts, const float* times, const float* data,
    int* out_frames, float* out_start,
    int* out_constant, int* out_dummy, int* out_interp, int* out_data_counts, float* out_data)
{
	static cgltf_node node_pool[64];
	static float weight_storage[256];

	int woff = 0;
	for (int n = 0; n < num_nodes; ++n)
	{
		memset(&node_pool[n], 0, sizeof(cgltf_node));
		node_pool[n].parent = parents[n] < 0 ? NULL : &node_pool[parents[n]];
		memcpy(node_pool[n].translation, trs + n * 10 + 0, 3 * sizeof(float));
		memcpy(node_pool[n].rotation, trs + n * 10 + 3, 4 * sizeof(float));
		memcpy(node_pool[n].scale, trs + n * 10 + 7, 3 * sizeof(float));
		node_pool[n].weights_count = weights_counts[n];
		if (weights_counts[n])
		{
			node_pool[n].weights = &weight_storage[woff];
			for (int k = 0; k < weights_counts[n]; ++k)
				weight_storage[woff++] = weights[n * 8 + k];
		}
	}

	Animation animation = {};
	animation.tracks.resize(num_tracks);
	int time_off = 0, data_off = 0;
	for (int t = 0; t < num_tracks; ++t)
	{
		Track& track = animation.tracks[t];
		track.node = &node_pool[track_node[t]];
		track.path = (cgltf_animation_path_type)track_path[t];
		track.interpolation = (cgltf_interpolation_type)track_interp[t];
		track.components = track_comp[t];

		int tc = time_counts[t];
		track.time.assign(times + time_off, times + time_off + tc);
		time_off += tc;

		int per_key = (track_interp[t] == cgltf_interpolation_type_cubic_spline) ? 3 : 1;
		int dc = tc * per_key * track_comp[t];
		track.data.resize(dc);
		for (int i = 0; i < dc; ++i)
			for (int k = 0; k < 4; ++k)
				track.data[i].f[k] = data[(data_off + i) * 4 + k];
		data_off += dc;
	}

	Settings settings = {};
	settings.anim_freq = anim_freq;
	processAnimation(animation, settings);

	*out_frames = animation.frames;
	*out_start = animation.start;

	int out_off = 0;
	for (int t = 0; t < num_tracks; ++t)
	{
		Track& track = animation.tracks[t];
		out_constant[t] = track.constant;
		out_dummy[t] = track.dummy;
		out_interp[t] = track.interpolation;
		out_data_counts[t] = (int)track.data.size();
		for (size_t i = 0; i < track.data.size(); ++i)
			for (int k = 0; k < 4; ++k)
				out_data[(out_off + i) * 4 + k] = track.data[i].f[k];
		out_off += (int)track.data.size();
	}
	return 0;
}

extern "C" int gp_resample_keyframes(
    const float* input, int input_count, const float* output, int output_count,
    int type, int interp, int components, int frames, float mint, int freq, float* out_data)
{
	std::vector<float> in(input, input + input_count);
	std::vector<Attr> out(output_count);
	for (int i = 0; i < output_count; ++i)
		for (int k = 0; k < 4; ++k)
			out[i].f[k] = output[i * 4 + k];

	std::vector<Attr> data;
	resampleKeyframes(data, in, out, (cgltf_animation_path_type)type, (cgltf_interpolation_type)interp, components, frames, mint, freq);

	for (size_t i = 0; i < data.size(); ++i)
		for (int k = 0; k < 4; ++k)
			out_data[i * 4 + k] = data[i].f[k];
	return (int)data.size();
}
