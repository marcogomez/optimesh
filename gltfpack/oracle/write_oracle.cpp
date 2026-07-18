// C-callable wrappers around gltfpack's JSON writers. Including write.cpp brings
// its file-static writers into scope; append() links from gltfpack_oracle (json.cpp)
// and readImage from material_oracle.

#include "gltfpack.h"

#include "write.cpp"

#include <string.h>
#include <vector>

// Verbatim copy of gltfpack.cpp's static finalizeBufferViews (which we cannot
// reach directly since gltfpack.cpp has main()); calls the real compress*/
// writeBufferView linked from stream_oracle/write.cpp.
static void finalizeBufferViews(std::string& json, std::vector<BufferView>& views, std::string& bin, std::string* fallback, size_t& fallback_size, const char* meshopt_ext, int attribute_level)
{
	for (size_t i = 0; i < views.size(); ++i)
	{
		BufferView& view = views[i];
		size_t bin_offset = bin.size();
		size_t fallback_offset = fallback_size;
		size_t count = view.data.size() / view.stride;

		if (view.compression == BufferView::Compression_None)
		{
			bin += view.data;
		}
		else
		{
			switch (view.compression)
			{
			case BufferView::Compression_Attribute:
				compressVertexStream(bin, view.data, count, view.stride, attribute_level);
				break;
			case BufferView::Compression_Index:
				compressIndexStream(bin, view.data, count, view.stride);
				break;
			case BufferView::Compression_IndexSequence:
				compressIndexSequence(bin, view.data, count, view.stride);
				break;
			default:;
			}
			if (fallback)
				*fallback += view.data;
			fallback_size += view.data.size();
		}

		size_t raw_offset = (view.compression != BufferView::Compression_None) ? fallback_offset : bin_offset;
		comma(json);
		writeBufferView(json, view.kind, view.filter, count, view.stride, raw_offset, view.data.size(), view.compression, bin_offset, bin.size() - bin_offset, meshopt_ext);
		view.bytes = bin.size() - bin_offset;
		bin.resize((bin.size() + 3) & ~3);
		if (fallback)
			fallback->resize((fallback->size() + 3) & ~3);
		fallback_size = (fallback_size + 3) & ~3;
	}
}

extern "C" int gp_finalize_buffer_views(
    int num_views, const int* kinds, const int* filters, const int* compressions, const int* strides, const int* data_sizes, const unsigned char* data,
    int attribute_level, const char* meshopt_ext,
    char* out_json, int* out_json_len, unsigned char* out_bin, int* out_bin_len, unsigned char* out_fallback, int* out_fallback_len, int* out_fallback_size, int* out_view_bytes)
{
	std::vector<BufferView> views(num_views);
	size_t off = 0;
	for (int v = 0; v < num_views; ++v)
	{
		views[v].kind = (BufferView::Kind)kinds[v];
		views[v].filter = (StreamFormat::Filter)filters[v];
		views[v].compression = (BufferView::Compression)compressions[v];
		views[v].stride = strides[v];
		views[v].variant = 0;
		views[v].data.assign((const char*)data + off, data_sizes[v]);
		off += data_sizes[v];
	}

	std::string json, bin, fallback;
	size_t fallback_size = 0;
	finalizeBufferViews(json, views, bin, &fallback, fallback_size, meshopt_ext, attribute_level);

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_bin, bin.data(), bin.size());
	*out_bin_len = (int)bin.size();
	memcpy(out_fallback, fallback.data(), fallback.size());
	*out_fallback_len = (int)fallback.size();
	*out_fallback_size = (int)fallback_size;
	for (int v = 0; v < num_views; ++v)
		out_view_bytes[v] = (int)views[v].bytes;
	return 0;
}

extern "C" int gp_write_accessor(int view, int offset, int type, int comp, int normalized, int count, const float* min, const float* max, int numminmax, char* out)
{
	std::string json;
	writeAccessor(json, view, offset, (cgltf_type)type, (cgltf_component_type)comp, normalized != 0, count, numminmax ? min : NULL, numminmax ? max : NULL, numminmax);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_sampler(int mag, int min, int ws, int wt, char* out)
{
	cgltf_sampler s;
	memset(&s, 0, sizeof(s));
	s.mag_filter = (cgltf_filter_type)mag;
	s.min_filter = (cgltf_filter_type)min;
	s.wrap_s = (cgltf_wrap_mode)ws;
	s.wrap_t = (cgltf_wrap_mode)wt;

	std::string json;
	writeSampler(json, s);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_camera(int type, const float* params, char* out)
{
	cgltf_camera c;
	memset(&c, 0, sizeof(c));
	c.type = (cgltf_camera_type)type;
	if (type == cgltf_camera_type_perspective)
	{
		c.data.perspective.yfov = params[0];
		c.data.perspective.znear = params[1];
		c.data.perspective.aspect_ratio = params[2];
		c.data.perspective.zfar = params[3];
	}
	else if (type == cgltf_camera_type_orthographic)
	{
		c.data.orthographic.xmag = params[0];
		c.data.orthographic.ymag = params[1];
		c.data.orthographic.znear = params[2];
		c.data.orthographic.zfar = params[3];
	}

	std::string json;
	writeCamera(json, c);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

// settings layout: [quantize, pos_float, tex_float, nrm_float, compress, compressmore,
// compresskhr, mesh_interleaved, nrm_bits, col_bits]
extern "C" int gp_write_mesh_geometry(
    int num_streams, const int* types, const int* set_indices, const int* targets, const float* data, int vertices,
    const unsigned int* indices, int index_count, int prim_type, int num_targets,
    const float* qp_offset, float qp_scale, int qp_bits, int qp_norm, const float* qt_offset, const float* qt_scale, int qt_bits, int qt_norm,
    const int* settings_flags,
    char* out_json, int* out_json_len, char* out_accessors, int* out_accessors_len, int* out_accr_offset,
    int* out_view_count, int* out_view_meta, unsigned char* out_view_data, int* out_view_sizes)
{
	Mesh mesh = {};
	mesh.type = (cgltf_primitive_type)prim_type;
	mesh.targets = num_targets;
	mesh.streams.resize(num_streams);
	for (int s = 0; s < num_streams; ++s)
	{
		mesh.streams[s].type = (cgltf_attribute_type)types[s];
		mesh.streams[s].index = set_indices[s];
		mesh.streams[s].target = targets[s];
		mesh.streams[s].data.resize(vertices);
		for (int i = 0; i < vertices; ++i)
			for (int k = 0; k < 4; ++k)
				mesh.streams[s].data[i].f[k] = data[((size_t)s * vertices + i) * 4 + k];
	}
	mesh.indices.assign(indices, indices + index_count);

	QuantizationPosition qp;
	memset(&qp, 0, sizeof(qp));
	memcpy(qp.offset, qp_offset, sizeof(float) * 3);
	qp.scale = qp_scale;
	qp.bits = qp_bits;
	qp.normalized = qp_norm != 0;

	QuantizationTexture qt;
	memset(&qt, 0, sizeof(qt));
	memcpy(qt.offset, qt_offset, sizeof(float) * 2);
	memcpy(qt.scale, qt_scale, sizeof(float) * 2);
	qt.bits = qt_bits;
	qt.normalized = qt_norm != 0;

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.quantize = settings_flags[0] != 0;
	settings.pos_float = settings_flags[1] != 0;
	settings.tex_float = settings_flags[2] != 0;
	settings.nrm_float = settings_flags[3] != 0;
	settings.compress = settings_flags[4] != 0;
	settings.compressmore = settings_flags[5] != 0;
	settings.compresskhr = settings_flags[6] != 0;
	settings.mesh_interleaved = settings_flags[7] != 0;
	settings.nrm_bits = settings_flags[8];
	settings.col_bits = settings_flags[9];

	std::string json, accessors;
	std::vector<BufferView> views;
	size_t accr_offset = 0;
	writeMeshGeometry(json, views, accessors, accr_offset, mesh, qp, qt, settings);

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_accessors, accessors.data(), accessors.size());
	*out_accessors_len = (int)accessors.size();
	*out_accr_offset = (int)accr_offset;

	*out_view_count = (int)views.size();
	size_t doff = 0;
	for (size_t v = 0; v < views.size(); ++v)
	{
		out_view_meta[v * 5 + 0] = views[v].kind;
		out_view_meta[v * 5 + 1] = views[v].filter;
		out_view_meta[v * 5 + 2] = views[v].compression;
		out_view_meta[v * 5 + 3] = (int)views[v].stride;
		out_view_meta[v * 5 + 4] = views[v].variant;
		out_view_sizes[v] = (int)views[v].data.size();
		memcpy(out_view_data + doff, views[v].data.data(), views[v].data.size());
		doff += views[v].data.size();
	}
	return 0;
}

extern "C" int gp_write_image(
    const char* json_in, int len, int image_index, int has_encoded, const char* encoded, int encoded_len,
    int info_kind, const int* texture_mode, int texture_embed, int texture_ref,
    char* out_json, int* out_json_len, int* out_view_count, int* out_view_meta, unsigned char* out_view_data, int* out_view_sizes)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	ImageInfo info;
	memset(&info, 0, sizeof(info));
	info.kind = (TextureKind)info_kind;

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	for (int k = 0; k < TextureKind__Count; ++k)
		settings.texture_mode[k] = (TextureMode)texture_mode[k];
	settings.texture_embed = texture_embed != 0;
	settings.texture_ref = texture_ref != 0;

	std::string enc(encoded, encoded_len);

	std::string json;
	std::vector<BufferView> views;
	writeImage(json, views, data->images[image_index], info, has_encoded ? &enc : NULL, image_index, NULL, NULL, settings);

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	*out_view_count = (int)views.size();
	size_t doff = 0;
	for (size_t v = 0; v < views.size(); ++v)
	{
		out_view_meta[v * 5 + 0] = views[v].kind;
		out_view_meta[v * 5 + 1] = views[v].filter;
		out_view_meta[v * 5 + 2] = views[v].compression;
		out_view_meta[v * 5 + 3] = (int)views[v].stride;
		out_view_meta[v * 5 + 4] = views[v].variant;
		out_view_sizes[v] = (int)views[v].data.size();
		memcpy(out_view_data + doff, views[v].data.data(), views[v].data.size());
		doff += views[v].data.size();
	}
	cgltf_free(data);
	return 0;
}

extern "C" int gp_write_texture(const char* json_in, int len, int texture_index, int has_info, int info_kind, const int* texture_mode, char* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	ImageInfo info;
	memset(&info, 0, sizeof(info));
	info.kind = (TextureKind)info_kind;

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	for (int k = 0; k < TextureKind__Count; ++k)
		settings.texture_mode[k] = (TextureMode)texture_mode[k];

	std::string json;
	writeTexture(json, data->textures[texture_index], has_info ? &info : NULL, data, settings);
	memcpy(out, json.data(), json.size());
	int r = (int)json.size();
	cgltf_free(data);
	return r;
}

extern "C" int gp_write_material(
    const char* json_in, int len, int mat_index, int has_qp, float qp_node_scale,
    int has_qt, const float* qt_off, const float* qt_scale, int qt_bits, int qt_norm, const int* remaps, char* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<TextureInfo> textures(data->textures_count);
	for (size_t i = 0; i < textures.size(); ++i)
	{
		memset(&textures[i], 0, sizeof(TextureInfo));
		textures[i].remap = remaps[i];
	}

	QuantizationPosition qp;
	memset(&qp, 0, sizeof(qp));
	qp.node_scale = qp_node_scale;

	QuantizationTexture qt;
	memset(&qt, 0, sizeof(qt));
	qt.offset[0] = qt_off[0];
	qt.offset[1] = qt_off[1];
	qt.scale[0] = qt_scale[0];
	qt.scale[1] = qt_scale[1];
	qt.bits = qt_bits;
	qt.normalized = qt_norm != 0;

	std::string json;
	writeMaterial(json, data, data->materials[mat_index], has_qp ? &qp : NULL, has_qt ? &qt : NULL, textures);
	memcpy(out, json.data(), json.size());
	int r = (int)json.size();
	cgltf_free(data);
	return r;
}

extern "C" int gp_write_texture_info(
    const char* json_in, int len, int selector, int has_qt, const float* qt_off, const float* qt_scale, int qt_bits, int qt_norm,
    const int* remaps, const char* scale, char* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	const cgltf_texture_view& view = selector == 0
	    ? data->materials[0].pbr_metallic_roughness.base_color_texture
	    : data->materials[0].normal_texture;

	std::vector<TextureInfo> textures(data->textures_count);
	for (size_t i = 0; i < textures.size(); ++i)
	{
		memset(&textures[i], 0, sizeof(TextureInfo));
		textures[i].remap = remaps[i];
	}

	QuantizationTexture qt;
	memset(&qt, 0, sizeof(qt));
	qt.offset[0] = qt_off[0];
	qt.offset[1] = qt_off[1];
	qt.scale[0] = qt_scale[0];
	qt.scale[1] = qt_scale[1];
	qt.bits = qt_bits;
	qt.normalized = qt_norm != 0;

	const char* sc = (scale && scale[0]) ? scale : NULL;

	std::string json;
	writeTextureInfo(json, data, view, has_qt ? &qt : NULL, textures, sc);
	memcpy(out, json.data(), json.size());
	int r = (int)json.size();
	cgltf_free(data);
	return r;
}

// settings: [anim_freq, anim_const, compress, compressmore, trn_bits, rot_bits, scl_bits]
extern "C" int gp_write_animation(
    int num_nodes, const int* keep, const int* anim_mask, const int* remap, const int* mesh_node_counts, const int* mesh_node_data,
    int frames, float start, const char* name,
    int num_tracks, const int* track_node, const int* track_path, const int* track_interp, const int* track_constant, const int* track_components,
    const int* time_counts, const float* times, const int* data_counts, const float* data,
    const int* settings_flags,
    char* out_json, int* out_json_len, char* out_accessors, int* out_acc_len, int* out_accr,
    int* out_view_count, int* out_view_meta, unsigned char* out_view_data, int* out_view_sizes)
{
	static cgltf_node node_pool[64];
	cgltf_data data_obj;
	memset(&data_obj, 0, sizeof(data_obj));
	data_obj.nodes = node_pool;
	data_obj.nodes_count = num_nodes;

	std::vector<NodeInfo> nodes(num_nodes);
	int mnoff = 0;
	for (int i = 0; i < num_nodes; ++i)
	{
		nodes[i] = NodeInfo();
		nodes[i].keep = keep[i] != 0;
		nodes[i].animated_path_mask = anim_mask[i];
		nodes[i].remap = remap[i];
		for (int k = 0; k < mesh_node_counts[i]; ++k)
			nodes[i].mesh_nodes.push_back(mesh_node_data[mnoff++]);
	}

	Animation animation = {};
	animation.frames = frames;
	animation.start = start;
	animation.name = (name && name[0]) ? (char*)name : NULL;
	animation.tracks.resize(num_tracks);
	int toff = 0, doff = 0;
	for (int t = 0; t < num_tracks; ++t)
	{
		Track& tr = animation.tracks[t];
		tr.node = &node_pool[track_node[t]];
		tr.path = (cgltf_animation_path_type)track_path[t];
		tr.interpolation = (cgltf_interpolation_type)track_interp[t];
		tr.constant = track_constant[t] != 0;
		tr.components = track_components[t];
		tr.time.assign(times + toff, times + toff + time_counts[t]);
		toff += time_counts[t];
		tr.data.resize(data_counts[t]);
		for (int i = 0; i < data_counts[t]; ++i)
			for (int k = 0; k < 4; ++k)
				tr.data[i].f[k] = data[(doff + i) * 4 + k];
		doff += data_counts[t];
	}

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.anim_freq = settings_flags[0];
	settings.anim_const = settings_flags[1] != 0;
	settings.compress = settings_flags[2] != 0;
	settings.compressmore = settings_flags[3] != 0;
	settings.trn_bits = settings_flags[4];
	settings.rot_bits = settings_flags[5];
	settings.scl_bits = settings_flags[6];

	std::string json, accessors;
	std::vector<BufferView> views;
	size_t accr_offset = 0;
	writeAnimation(json, views, accessors, accr_offset, animation, 0, &data_obj, nodes, settings);

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_accessors, accessors.data(), accessors.size());
	*out_acc_len = (int)accessors.size();
	*out_accr = (int)accr_offset;
	*out_view_count = (int)views.size();
	size_t vdoff = 0;
	for (size_t v = 0; v < views.size(); ++v)
	{
		out_view_meta[v * 5 + 0] = views[v].kind;
		out_view_meta[v * 5 + 1] = views[v].filter;
		out_view_meta[v * 5 + 2] = views[v].compression;
		out_view_meta[v * 5 + 3] = (int)views[v].stride;
		out_view_meta[v * 5 + 4] = views[v].variant;
		out_view_sizes[v] = (int)views[v].data.size();
		memcpy(out_view_data + vdoff, views[v].data.data(), views[v].data.size());
		vdoff += views[v].data.size();
	}
	return 0;
}

// settings: [quantize, pos_float, compress, compressmore, trn_bits, rot_bits, scl_bits, col_bits]
extern "C" int gp_write_instances(
    int count, const float* transforms, const float* colors, int has_color,
    const float* qp_offset, float qp_node_scale, const int* settings_flags,
    int* out_result, char* out_accessors, int* out_acc_len, int* out_view_count, int* out_view_meta, unsigned char* out_view_data, int* out_view_sizes)
{
	std::vector<Instance> instances(count);
	for (int i = 0; i < count; ++i)
	{
		memcpy(instances[i].transform, transforms + i * 16, 16 * sizeof(float));
		memcpy(instances[i].color, colors + i * 4, 4 * sizeof(float));
	}

	QuantizationPosition qp;
	memset(&qp, 0, sizeof(qp));
	memcpy(qp.offset, qp_offset, sizeof(float) * 3);
	qp.node_scale = qp_node_scale;

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.quantize = settings_flags[0] != 0;
	settings.pos_float = settings_flags[1] != 0;
	settings.compress = settings_flags[2] != 0;
	settings.compressmore = settings_flags[3] != 0;
	settings.trn_bits = settings_flags[4];
	settings.rot_bits = settings_flags[5];
	settings.scl_bits = settings_flags[6];
	settings.col_bits = settings_flags[7];

	std::vector<BufferView> views;
	std::string accessors;
	size_t accr_offset = 0;
	*out_result = (int)writeInstances(views, accessors, accr_offset, instances, qp, has_color != 0, settings);

	memcpy(out_accessors, accessors.data(), accessors.size());
	*out_acc_len = (int)accessors.size();
	*out_view_count = (int)views.size();
	size_t doff = 0;
	for (size_t v = 0; v < views.size(); ++v)
	{
		out_view_meta[v * 5 + 0] = views[v].kind;
		out_view_meta[v * 5 + 1] = views[v].filter;
		out_view_meta[v * 5 + 2] = views[v].compression;
		out_view_meta[v * 5 + 3] = (int)views[v].stride;
		out_view_meta[v * 5 + 4] = views[v].variant;
		out_view_sizes[v] = (int)views[v].data.size();
		memcpy(out_view_data + doff, views[v].data.data(), views[v].data.size());
		doff += views[v].data.size();
	}
	return (int)accr_offset;
}

extern "C" int gp_write_mesh_node_instanced(int mesh_offset, int accr_offset, int has_color, char* out)
{
	std::string json;
	writeMeshNodeInstanced(json, mesh_offset, accr_offset, has_color != 0);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_mesh_node(int mesh_offset, int has_node, const float* weights, int weights_count, int has_skin, int skin_idx, int has_qp, const float* qp_offset, float qp_node_scale, char* out)
{
	static cgltf_data data;
	static cgltf_skin skins[16];
	static cgltf_node node;
	memset(&data, 0, sizeof(data));
	data.skins = skins;
	data.skins_count = 16;
	memset(&node, 0, sizeof(node));
	node.weights = (cgltf_float*)weights;
	node.weights_count = has_node ? weights_count : 0;

	QuantizationPosition qp;
	memset(&qp, 0, sizeof(qp));
	memcpy(qp.offset, qp_offset, sizeof(float) * 3);
	qp.node_scale = qp_node_scale;

	std::string json;
	writeMeshNode(json, mesh_offset, has_node ? &node : NULL, has_skin ? &skins[skin_idx] : NULL, &data, has_qp ? &qp : NULL);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_node(
    const char* json_in, int len, int node_index,
    const int* keep, const int* remap, const int* has_mesh, const int* mesh_index, const int* mesh_skin,
    const int* mesh_node_counts, const int* mesh_node_data, char* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<NodeInfo> nodes(data->nodes_count);
	int mnoff = 0;
	for (size_t i = 0; i < nodes.size(); ++i)
	{
		nodes[i] = NodeInfo();
		nodes[i].keep = keep[i] != 0;
		nodes[i].remap = remap[i];
		nodes[i].has_mesh = has_mesh[i] != 0;
		nodes[i].mesh_index = mesh_index[i];
		nodes[i].mesh_skin = mesh_skin[i] < 0 ? NULL : &data->skins[mesh_skin[i]];
		for (int k = 0; k < mesh_node_counts[i]; ++k)
			nodes[i].mesh_nodes.push_back(mesh_node_data[mnoff++]);
	}

	std::string json;
	writeNode(json, data->nodes[node_index], nodes, data);
	memcpy(out, json.data(), json.size());
	int r = (int)json.size();
	cgltf_free(data);
	return r;
}

extern "C" int gp_write_skin(const char* json_in, int len, int skin_index, int matrix_accr, const int* remap, char* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<NodeInfo> nodes(data->nodes_count);
	for (size_t i = 0; i < nodes.size(); ++i)
	{
		nodes[i] = NodeInfo();
		nodes[i].remap = remap[i];
	}

	std::string json;
	writeSkin(json, data->skins[skin_index], matrix_accr, nodes, data);
	memcpy(out, json.data(), json.size());
	int r = (int)json.size();
	cgltf_free(data);
	return r;
}

extern "C" int gp_write_buffer_view(int kind, int filter, int count, int stride, int bin_offset, int compression, int compressed_offset, int compressed_size, const char* ext, char* out)
{
	std::string json;
	writeBufferView(json, (BufferView::Kind)kind, (StreamFormat::Filter)filter, count, stride, bin_offset, (size_t)count * stride,
	    (BufferView::Compression)compression, compressed_offset, compressed_size, ext);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_get_buffer_view_seq(int n, const int* kind, const int* filter, const int* compression, const int* stride, const int* variant, int* out_indices)
{
	std::vector<BufferView> views;
	for (int i = 0; i < n; ++i)
		out_indices[i] = (int)getBufferView(views, (BufferView::Kind)kind[i], (StreamFormat::Filter)filter[i], (BufferView::Compression)compression[i], stride[i], variant[i]);
	return (int)views.size();
}

static const char* kExtNames[4] = {"KHR_a", "EXT_b", "KHR_materials_c", "KHR_mesh_quantization"};

extern "C" int gp_write_array(const char* prefix, const char* name, const char* contents, char* out)
{
	std::string json(prefix);
	writeArray(json, name, contents);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_extensions(const char* prefix, const int* names, const int* used, const int* required, int count, char* out)
{
	std::vector<ExtensionInfo> exts(count);
	for (int i = 0; i < count; ++i)
	{
		exts[i].name = kExtNames[names[i]];
		exts[i].used = used[i] != 0;
		exts[i].required = required[i] != 0;
	}
	std::string json(prefix);
	writeExtensions(json, exts.data(), count);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_extras(const char* prefix, const char* data, char* out)
{
	cgltf_extras extras;
	memset(&extras, 0, sizeof(extras));
	extras.data = (char*)data;
	std::string json(prefix);
	writeExtras(json, extras);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_scene(const char* prefix, const char* name, const char* roots, const char* extras, int keep_extras, char* out)
{
	cgltf_scene scene;
	memset(&scene, 0, sizeof(scene));
	scene.name = (char*)name;
	scene.extras.data = (char*)extras;

	Settings settings = {};
	settings.keep_extras = keep_extras != 0;

	std::string json(prefix);
	writeScene(json, scene, std::string(roots), settings);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}

extern "C" int gp_write_light(int type, const float* color, float intensity, float range, float inner, float outer, char* out)
{
	cgltf_light l;
	memset(&l, 0, sizeof(l));
	l.type = (cgltf_light_type)type;
	memcpy(l.color, color, 3 * sizeof(float));
	l.intensity = intensity;
	l.range = range;
	l.spot_inner_cone_angle = inner;
	l.spot_outer_cone_angle = outer;

	std::string json;
	writeLight(json, l);
	memcpy(out, json.data(), json.size());
	return (int)json.size();
}
