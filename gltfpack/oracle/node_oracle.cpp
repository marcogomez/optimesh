// C-callable wrappers around gltfpack's node helpers for differential tests.

#include "gltfpack.h"

#include <string.h>
#include <vector>

extern "C" void gp_decompose_transform(const float* transform, float* translation, float* rotation, float* scale)
{
	decomposeTransform(translation, rotation, scale, transform);
}

extern "C" int gp_mark_nodes(
    const char* json, int len,
    int num_meshes, const int* mesh_node_counts, const int* mesh_node_data,
    int num_tracks, const int* track_node, const int* track_path, const int* track_dummy,
    int anim_const, int keep_nodes,
    int* out_scene, int* out_keep, int* out_animated, unsigned int* out_mask, int* out_remap, int* out_node_count)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));

	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<NodeInfo> nodes(data->nodes_count);
	for (size_t i = 0; i < nodes.size(); ++i)
		nodes[i] = NodeInfo();

	std::vector<Mesh> meshes(num_meshes);
	int moff = 0;
	for (int m = 0; m < num_meshes; ++m)
		for (int k = 0; k < mesh_node_counts[m]; ++k)
			meshes[m].nodes.push_back(&data->nodes[mesh_node_data[moff++]]);

	std::vector<Animation> animations(1);
	for (int t = 0; t < num_tracks; ++t)
	{
		Track track = {};
		track.node = &data->nodes[track_node[t]];
		track.path = (cgltf_animation_path_type)track_path[t];
		track.dummy = track_dummy[t] != 0;
		animations[0].tracks.push_back(track);
	}

	Settings settings = {};
	settings.anim_const = anim_const != 0;
	settings.keep_nodes = keep_nodes != 0;

	markScenes(data, nodes);
	markAnimated(data, nodes, animations);
	markNeededNodes(data, nodes, meshes, animations, settings);

	size_t node_offset = 0;
	remapNodes(data, nodes, node_offset);

	for (size_t i = 0; i < nodes.size(); ++i)
	{
		out_scene[i] = nodes[i].scene;
		out_keep[i] = nodes[i].keep;
		out_animated[i] = nodes[i].animated;
		out_mask[i] = nodes[i].animated_path_mask;
		out_remap[i] = nodes[i].remap;
	}
	*out_node_count = (int)data->nodes_count;

	cgltf_free(data);
	return (int)node_offset;
}
