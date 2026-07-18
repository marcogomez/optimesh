// C-callable wrappers around gltfpack's geometry processing. Including mesh.cpp
// brings the file-static reindexMesh/optimizeMesh into scope so they can be
// driven directly for differential tests against the pure-Rust port.

#include "gltfpack.h"

#include "mesh.cpp"

#include <vector>

// areExtrasEqual links from process_oracle (the real parsegltf.cpp definition).

namespace
{
Mesh build_mesh(int num_streams, const int* types, const int* targets, const float* data, int vertices, const unsigned int* indices, int index_count)
{
	Mesh m = {};
	m.type = cgltf_primitive_type_triangles;
	m.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		m.streams[s].type = (cgltf_attribute_type)types[s];
		m.streams[s].target = targets[s];
		m.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				m.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}
	m.indices.assign(indices, indices + index_count);
	return m;
}

int emit_mesh(const Mesh& m, int num_streams, unsigned int* out_indices, float* out_data, int* out_vertices)
{
	for (size_t i = 0; i < m.indices.size(); ++i)
		out_indices[i] = m.indices[i];

	int vertices = (int)m.streams[0].data.size();
	*out_vertices = vertices;
	for (int s = 0; s < num_streams; ++s)
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				out_data[((size_t)s * vertices + i) * 4 + k] = m.streams[s].data[i].f[k];

	return (int)m.indices.size();
}
} // namespace

// Verbatim copies of gltfpack.cpp's static canTransformMesh/detachMesh (which
// we cannot #include because gltfpack.cpp has main()); they call the real
// mergeMeshInstances (mesh.cpp) and cgltf_node_transform_world.
static bool canTransformMesh(const Mesh& mesh)
{
	if (mesh.material && mesh.material->has_volume && mesh.material->volume.thickness_factor > 0.f)
		return false;
	return true;
}

static void detachMesh(Mesh& mesh, cgltf_data* data, const std::vector<NodeInfo>& nodes, const Settings& settings)
{
	if (!mesh.instances.empty())
		return;
	if (mesh.nodes.empty())
		return;
	if (settings.keep_nodes)
		return;
	if (mesh.skin || mesh.targets)
		return;

	bool any_animated = false;
	for (size_t j = 0; j < mesh.nodes.size(); ++j)
		any_animated |= nodes[mesh.nodes[j] - data->nodes].animated;
	if (any_animated)
		return;

	int scene = nodes[mesh.nodes[0] - data->nodes].scene;
	bool any_other_scene = false;
	for (size_t j = 0; j < mesh.nodes.size(); ++j)
		any_other_scene |= scene != nodes[mesh.nodes[j] - data->nodes].scene;
	if (scene < 0 || any_other_scene)
		return;

	if (mesh.nodes.size() > 1 && !settings.mesh_merge && !settings.mesh_instancing)
		return;
	if (mesh.nodes.size() == 1 && mesh.geometry_duplicate && !settings.mesh_merge)
		return;

	if (mesh.nodes.size() > 1 && settings.mesh_instancing)
	{
		mesh.instances.resize(mesh.nodes.size());
		for (size_t j = 0; j < mesh.nodes.size(); ++j)
		{
			Instance& obj = mesh.instances[j];
			cgltf_node_transform_world(mesh.nodes[j], obj.transform);
			obj.color[0] = obj.color[1] = obj.color[2] = obj.color[3] = 1.0f;
		}
		mesh.nodes.clear();
		mesh.scene = scene;
	}
	else if (canTransformMesh(mesh))
	{
		mergeMeshInstances(mesh);
		mesh.scene = scene;
	}
}

extern "C" void gp_detach_mesh(
    int num_nodes, const float* node_matrices, const int* node_parent, const int* node_animated, const int* node_scene,
    int mesh_num_nodes, const int* mesh_nodes, int mesh_skin, int mesh_targets, int mesh_geometry_duplicate,
    int mesh_material, int has_volume, float thickness,
    int vertex_count, const float* pos_data,
    int keep_nodes, int mesh_merge, int mesh_instancing,
    int* out_num_instances, float* out_instance_transforms, float* out_instance_colors,
    int* out_num_nodes_remaining, int* out_scene, int* out_vertex_count, float* out_pos_data)
{
	static cgltf_node node_pool[64];
	static cgltf_material material_pool[8];
	cgltf_data data;
	memset(&data, 0, sizeof(data));
	memset(node_pool, 0, sizeof(node_pool));
	memset(material_pool, 0, sizeof(material_pool));
	data.nodes = node_pool;
	data.nodes_count = num_nodes;
	data.materials = material_pool;
	data.materials_count = 8;

	for (int n = 0; n < num_nodes; ++n)
	{
		node_pool[n].has_matrix = true;
		memcpy(node_pool[n].matrix, node_matrices + n * 16, sizeof(float) * 16);
		node_pool[n].parent = node_parent[n] < 0 ? NULL : &node_pool[node_parent[n]];
	}
	if (mesh_material >= 0)
	{
		material_pool[mesh_material].has_volume = has_volume != 0;
		material_pool[mesh_material].volume.thickness_factor = thickness;
	}

	std::vector<NodeInfo> nodes(num_nodes);
	for (int n = 0; n < num_nodes; ++n)
	{
		memset(&nodes[n], 0, sizeof(NodeInfo));
		nodes[n].animated = node_animated[n] != 0;
		nodes[n].scene = node_scene[n];
	}

	Mesh mesh = {};
	mesh.type = cgltf_primitive_type_triangles;
	mesh.scene = 0;
	mesh.material = mesh_material < 0 ? NULL : &material_pool[mesh_material];
	mesh.skin = mesh_skin ? (cgltf_skin*)node_pool : NULL;
	mesh.targets = mesh_targets;
	mesh.geometry_duplicate = mesh_geometry_duplicate != 0;
	for (int j = 0; j < mesh_num_nodes; ++j)
		mesh.nodes.push_back(&node_pool[mesh_nodes[j]]);
	mesh.streams.resize(1);
	mesh.streams[0].type = cgltf_attribute_type_position;
	mesh.streams[0].data.resize(vertex_count);
	for (int i = 0; i < vertex_count; ++i)
		for (int k = 0; k < 4; ++k)
			mesh.streams[0].data[i].f[k] = pos_data[i * 4 + k];

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.keep_nodes = keep_nodes != 0;
	settings.mesh_merge = mesh_merge != 0;
	settings.mesh_instancing = mesh_instancing != 0;

	detachMesh(mesh, &data, nodes, settings);

	*out_num_instances = (int)mesh.instances.size();
	for (size_t j = 0; j < mesh.instances.size(); ++j)
	{
		memcpy(out_instance_transforms + j * 16, mesh.instances[j].transform, sizeof(float) * 16);
		memcpy(out_instance_colors + j * 4, mesh.instances[j].color, sizeof(float) * 4);
	}
	*out_num_nodes_remaining = (int)mesh.nodes.size();
	*out_scene = mesh.scene;
	int out_vc = (int)mesh.streams[0].data.size();
	*out_vertex_count = out_vc;
	for (int i = 0; i < out_vc; ++i)
		for (int k = 0; k < 4; ++k)
			out_pos_data[i * 4 + k] = mesh.streams[0].data[i].f[k];
}

extern "C" int gp_reindex_mesh(
    int num_streams, const int* types, const int* targets, const float* data,
    int vertices, const unsigned int* indices, int index_count, int quantize_tbn,
    unsigned int* out_indices, float* out_data, int* out_vertices)
{
	Mesh m = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	reindexMesh(m, quantize_tbn != 0);
	return emit_mesh(m, num_streams, out_indices, out_data, out_vertices);
}

extern "C" int gp_optimize_mesh(
    int num_streams, const int* types, const int* targets, const float* data,
    int vertices, const unsigned int* indices, int index_count, int compressmore,
    unsigned int* out_indices, float* out_data, int* out_vertices)
{
	Mesh m = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	optimizeMesh(m, compressmore != 0);
	return emit_mesh(m, num_streams, out_indices, out_data, out_vertices);
}

extern "C" int gp_merge_mesh_instances(
    int num_streams, const int* types, const float* data, int vertices,
    const unsigned int* indices, int index_count, int num_nodes, const float* node_matrices, int prim_type,
    float* out_data, unsigned int* out_indices, int* out_vertices)
{
	static cgltf_node node_pool[64];
	int targets[16] = {};
	Mesh mesh = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	mesh.type = (cgltf_primitive_type)prim_type;

	mesh.nodes.resize(num_nodes);
	for (int i = 0; i < num_nodes; ++i)
	{
		memset(&node_pool[i], 0, sizeof(cgltf_node));
		node_pool[i].has_matrix = true;
		memcpy(node_pool[i].matrix, node_matrices + i * 16, 16 * sizeof(float));
		mesh.nodes[i] = &node_pool[i];
	}

	mergeMeshInstances(mesh);

	int vc = (int)mesh.streams[0].data.size();
	*out_vertices = vc;
	for (int s = 0; s < num_streams; ++s)
		for (int i = 0; i < vc; ++i)
			for (int k = 0; k < 4; ++k)
				out_data[((size_t)s * vc + i) * 4 + k] = mesh.streams[s].data[i].f[k];
	for (size_t i = 0; i < mesh.indices.size(); ++i)
		out_indices[i] = mesh.indices[i];
	return (int)mesh.indices.size();
}

extern "C" void gp_merge_meshes_list(
    int num, const int* scenes, const int* materials, const int* skins, const int* node_counts, const int* vertex_counts, int keep_nodes,
    int* out_streams_empty, int* out_vertex_counts, float* out_pos)
{
	static cgltf_material material_pool[64];
	static cgltf_skin skin_pool[64];
	static cgltf_node node_pool[512];
	for (int i = 0; i < 512; ++i)
		memset(&node_pool[i], 0, sizeof(cgltf_node)); // transform-free, no parent

	std::vector<Mesh> meshes(num);
	int node_idx = 0;
	for (int m = 0; m < num; ++m)
	{
		meshes[m].type = cgltf_primitive_type_triangles;
		meshes[m].scene = scenes[m];
		meshes[m].material = materials[m] < 0 ? NULL : &material_pool[materials[m]];
		meshes[m].skin = skins[m] < 0 ? NULL : &skin_pool[skins[m]];
		meshes[m].streams.resize(1);
		meshes[m].streams[0].type = cgltf_attribute_type_position;
		int vc = vertex_counts[m];
		meshes[m].streams[0].data.resize(vc);
		for (int i = 0; i < vc; ++i)
			meshes[m].streams[0].data[i].f[0] = (float)m;
		meshes[m].nodes.resize(node_counts[m]);
		for (int k = 0; k < node_counts[m]; ++k)
			meshes[m].nodes[k] = &node_pool[node_idx++];
	}

	Settings settings = {};
	settings.keep_nodes = keep_nodes != 0;
	mergeMeshes(meshes, settings);

	size_t off = 0;
	for (int m = 0; m < num; ++m)
	{
		out_streams_empty[m] = meshes[m].streams.empty() ? 1 : 0;
		int vc = meshes[m].streams.empty() ? 0 : (int)meshes[m].streams[0].data.size();
		out_vertex_counts[m] = vc;
		for (int i = 0; i < vc; ++i)
			out_pos[off++] = meshes[m].streams[0].data[i].f[0];
	}
}

extern "C" void gp_dedup_meshes(
    int num, const int* geom_ids, const int* scenes, const int* materials, const int* skins,
    const int* node_counts, const int* node_data, const int* instance_counts,
    int* out_streams_empty, int* out_geom_dup, int* out_node_counts, int* out_nodes, int* out_instance_counts)
{
	static cgltf_material material_pool[64];
	static cgltf_skin skin_pool[64];
	// Laid out in index order so that pointer sort order equals index order,
	// matching the Rust port's Vec<usize> node sort.
	static cgltf_node node_pool[256];

	std::vector<Mesh> meshes(num);
	size_t node_off = 0;
	for (int m = 0; m < num; ++m)
	{
		meshes[m].type = cgltf_primitive_type_triangles;
		meshes[m].scene = scenes[m];
		meshes[m].material = materials[m] < 0 ? NULL : &material_pool[materials[m]];
		meshes[m].skin = skins[m] < 0 ? NULL : &skin_pool[skins[m]];

		// Geometry: a position stream whose contents depend only on geom_id, so
		// equal ids hash identically.
		int gid = geom_ids[m];
		int vc = (gid % 4) + 1;
		meshes[m].streams.resize(1);
		meshes[m].streams[0].type = cgltf_attribute_type_position;
		meshes[m].streams[0].data.resize(vc);
		for (int i = 0; i < vc; ++i)
			meshes[m].streams[0].data[i].f[0] = (float)gid;

		meshes[m].nodes.resize(node_counts[m]);
		for (int k = 0; k < node_counts[m]; ++k)
			meshes[m].nodes[k] = &node_pool[node_data[node_off + k]];
		node_off += node_counts[m];

		meshes[m].instances.resize(instance_counts[m]);
	}

	Settings settings = {};
	dedupMeshes(meshes, settings);

	size_t out_node_off = 0;
	for (int m = 0; m < num; ++m)
	{
		out_streams_empty[m] = meshes[m].streams.empty() ? 1 : 0;
		out_geom_dup[m] = meshes[m].geometry_duplicate ? 1 : 0;
		out_node_counts[m] = (int)meshes[m].nodes.size();
		for (size_t k = 0; k < meshes[m].nodes.size(); ++k)
			out_nodes[out_node_off++] = (int)(meshes[m].nodes[k] - node_pool);
		out_instance_counts[m] = (int)meshes[m].instances.size();
	}
}

extern "C" int gp_filter_streams(
    int num_streams, const int* types, const int* indices, const int* targets, int vertices, const float* data,
    int has_skin, int prim_type, unsigned int mask, int unlit, int needs_tangents, int* out_kept)
{
	static char names[64][8];
	static cgltf_skin skin;

	Mesh mesh = {};
	mesh.type = (cgltf_primitive_type)prim_type;
	mesh.skin = has_skin ? &skin : NULL;
	mesh.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		snprintf(names[s], sizeof(names[s]), "%d", s);
		mesh.streams[s].type = (cgltf_attribute_type)types[s];
		mesh.streams[s].index = indices[s];
		mesh.streams[s].target = targets[s];
		mesh.streams[s].custom_name = names[s];
		mesh.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				mesh.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}

	MaterialInfo mi;
	memset(&mi, 0, sizeof(mi));
	mi.texture_set_mask = mask;
	mi.unlit = unlit != 0;
	mi.needs_tangents = needs_tangents != 0;

	filterStreams(mesh, mi);

	int kept = (int)mesh.streams.size();
	for (int s = 0; s < kept; ++s)
		out_kept[s] = atoi(mesh.streams[s].custom_name);
	return kept;
}

extern "C" int gp_filter_empty_meshes(
    int num, const int* has_streams, const int* vertex_counts, const int* index_counts, const int* prim_types, int* out_kept)
{
	std::vector<Mesh> meshes(num);
	for (int m = 0; m < num; ++m)
	{
		meshes[m].scene = m;
		meshes[m].type = (cgltf_primitive_type)prim_types[m];
		if (has_streams[m])
		{
			meshes[m].streams.resize(1);
			meshes[m].streams[0].data.resize(vertex_counts[m]);
		}
		meshes[m].indices.resize(index_counts[m]);
	}

	filterEmptyMeshes(meshes);

	for (size_t i = 0; i < meshes.size(); ++i)
		out_kept[i] = meshes[i].scene;
	return (int)meshes.size();
}

extern "C" void gp_compute_mesh_quality(
    int num_meshes, const int* vertex_counts, const float* pos_data,
    const int* instance_counts, const float* instance_data, float* out_quality)
{
	std::vector<Mesh> meshes(num_meshes);
	size_t pos_off = 0, inst_off = 0;
	for (int m = 0; m < num_meshes; ++m)
	{
		meshes[m].type = cgltf_primitive_type_triangles;
		int vc = vertex_counts[m];
		meshes[m].streams.resize(1);
		meshes[m].streams[0].type = cgltf_attribute_type_position;
		meshes[m].streams[0].data.resize(vc);
		for (int i = 0; i < vc; ++i)
			for (int k = 0; k < 4; ++k)
				meshes[m].streams[0].data[i].f[k] = pos_data[(pos_off + i) * 4 + k];
		pos_off += vc;

		int ic = instance_counts[m];
		meshes[m].instances.resize(ic);
		for (int i = 0; i < ic; ++i)
			memcpy(meshes[m].instances[i].transform, instance_data + (inst_off + i) * 16, 16 * sizeof(float));
		inst_off += ic;
	}

	computeMeshQuality(meshes);

	for (int m = 0; m < num_meshes; ++m)
		out_quality[m] = meshes[m].quality;
}

extern "C" int gp_transform_mesh(
    int num_streams, const int* types, const float* data, int vertices,
    const unsigned int* indices, int index_count, const float* transform, int prim_type,
    float* out_data, unsigned int* out_indices)
{
	int targets[16] = {};
	Mesh mesh = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	mesh.type = (cgltf_primitive_type)prim_type;
	Mesh target = mesh;

	cgltf_node node;
	memset(&node, 0, sizeof(node));
	node.has_matrix = true;
	memcpy(node.matrix, transform, 16 * sizeof(float));

	transformMesh(target, mesh, &node);

	for (int s = 0; s < num_streams; ++s)
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				out_data[((size_t)s * vertices + i) * 4 + k] = target.streams[s].data[i].f[k];
	for (int i = 0; i < index_count; ++i)
		out_indices[i] = target.indices[i];
	return index_count;
}

extern "C" int gp_generate_tangents(
    int num_streams, const int* types, const int* set_indices, const float* data, int vertices,
    const unsigned int* indices, int index_count, int texcoord,
    int* out_types, int* out_set_indices, float* out_data, unsigned int* out_indices, int* out_vertices, int* out_streams)
{
	Mesh m = {};
	m.type = cgltf_primitive_type_triangles;
	m.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		m.streams[s].type = (cgltf_attribute_type)types[s];
		m.streams[s].index = set_indices[s];
		m.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				m.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}
	m.indices.assign(indices, indices + index_count);

	cgltf_texture texture;
	memset(&texture, 0, sizeof(texture));
	cgltf_material material;
	memset(&material, 0, sizeof(material));
	material.normal_texture.texture = &texture;
	material.normal_texture.texcoord = texcoord;
	m.material = &material;

	generateTangents(m);

	int ns = (int)m.streams.size();
	*out_streams = ns;
	int vc = (int)m.streams[0].data.size();
	*out_vertices = vc;
	for (int s = 0; s < ns; ++s)
	{
		out_types[s] = m.streams[s].type;
		out_set_indices[s] = m.streams[s].index;
		for (int i = 0; i < vc; ++i)
			for (int k = 0; k < 4; ++k)
				out_data[((size_t)s * vc + i) * 4 + k] = m.streams[s].data[i].f[k];
	}
	for (size_t i = 0; i < m.indices.size(); ++i)
		out_indices[i] = m.indices[i];
	return (int)m.indices.size();
}

extern "C" int gp_merge_meshes(
    int num_streams, const int* types,
    const float* tgt_data, int tgt_vertices, const unsigned int* tgt_indices, int tgt_index_count,
    const float* src_data, int src_vertices, const unsigned int* src_indices, int src_index_count,
    unsigned int* out_indices, float* out_data, int* out_vertices)
{
	int targets[16] = {};
	Mesh target = build_mesh(num_streams, types, targets, tgt_data, tgt_vertices, tgt_indices, tgt_index_count);
	Mesh source = build_mesh(num_streams, types, targets, src_data, src_vertices, src_indices, src_index_count);

	mergeMeshes(target, source);

	return emit_mesh(target, num_streams, out_indices, out_data, out_vertices);
}

extern "C" void gp_hash_mesh(
    int num_streams, const int* types, const int* set_indices, const int* targets, const float* data,
    int vertices, const unsigned int* indices, int index_count, unsigned long long* out_hash)
{
	Mesh m = {};
	m.type = cgltf_primitive_type_triangles;
	m.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		m.streams[s].type = (cgltf_attribute_type)types[s];
		m.streams[s].index = set_indices[s];
		m.streams[s].target = targets[s];
		m.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				m.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}
	m.indices.assign(indices, indices + index_count);

	hashMesh(m);
	out_hash[0] = m.geometry_hash[0];
	out_hash[1] = m.geometry_hash[1];
}

extern "C" int gp_filter_bones(
    int num_streams, const int* types, const int* set_indices, const float* data, int vertices,
    int* out_types, int* out_set_indices, float* out_data, int* out_streams)
{
	Mesh m = {};
	m.type = cgltf_primitive_type_triangles;
	m.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		m.streams[s].type = (cgltf_attribute_type)types[s];
		m.streams[s].index = set_indices[s];
		m.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				m.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}

	filterBones(m);

	int kept = (int)m.streams.size();
	*out_streams = kept;
	for (int s = 0; s < kept; ++s)
	{
		out_types[s] = m.streams[s].type;
		out_set_indices[s] = m.streams[s].index;
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				out_data[((size_t)s * vertices + i) * 4 + k] = m.streams[s].data[i].f[k];
	}
	return kept;
}

extern "C" int gp_process_mesh(
    int num_streams, const int* types, const int* targets, const float* data,
    int vertices, const unsigned int* indices, int index_count, int prim_type,
    float simplify_ratio, float simplify_error, const int* flags, float quality, int targets_count,
    unsigned int* out_indices, float* out_data, int* out_vertices, int* out_streams)
{
	Mesh m = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	m.type = (cgltf_primitive_type)prim_type;
	m.quality = quality;
	m.targets = targets_count;

	Settings s = {};
	s.simplify_ratio = simplify_ratio;
	s.simplify_error = simplify_error;
	s.quantize = flags[0] != 0;
	s.nrm_float = flags[1] != 0;
	s.simplify_scaled = flags[2] != 0;
	s.simplify_attributes = flags[3] != 0;
	s.simplify_aggressive = flags[4] != 0;
	s.simplify_lock_borders = flags[5] != 0;
	s.simplify_permissive = flags[6] != 0;
	s.compressmore = flags[7] != 0;

	processMesh(m, s);

	*out_streams = (int)m.streams.size();
	return emit_mesh(m, (int)m.streams.size(), out_indices, out_data, out_vertices);
}

extern "C" int gp_simplify_mesh(
    int num_streams, const int* types, const int* targets, const float* data,
    int vertices, const unsigned int* indices, int index_count,
    float threshold, float error, int attributes, int aggressive, int lock_borders, int permissive,
    unsigned int* out_indices, float* out_data, int* out_vertices)
{
	Mesh m = build_mesh(num_streams, types, targets, data, vertices, indices, index_count);
	simplifyMesh(m, threshold, error, attributes != 0, aggressive != 0, lock_borders != 0, permissive != 0);
	return emit_mesh(m, num_streams, out_indices, out_data, out_vertices);
}
