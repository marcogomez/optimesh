// C-callable wrappers around gltfpack's stream writers, driving the real
// upstream code (which links the scalar meshoptimizer) for differential tests.

#include "gltfpack.h"

#include <cstring>
#include <string>
#include <vector>

extern "C" void gp_prepare_quantization_position(
    int num_meshes, const int* vertex_counts, const int* num_streams_per, const int* stream_targets, const float* pos_data,
    int pos_bits, int pos_normalized, int quantize, int pos_float, float* out)
{
	std::vector<Mesh> meshes(num_meshes);
	size_t off = 0;
	int soff = 0;
	for (int m = 0; m < num_meshes; ++m)
	{
		int ns = num_streams_per[m];
		int vc = vertex_counts[m];
		meshes[m].type = cgltf_primitive_type_triangles;
		meshes[m].streams.resize(ns);
		for (int s = 0; s < ns; ++s)
		{
			meshes[m].streams[s].type = cgltf_attribute_type_position;
			meshes[m].streams[s].target = stream_targets[soff++];
			meshes[m].streams[s].data.resize(vc);
			for (int i = 0; i < vc; ++i)
				for (int k = 0; k < 4; ++k)
					meshes[m].streams[s].data[i].f[k] = pos_data[off++];
		}
	}

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.pos_bits = pos_bits;
	settings.pos_normalized = pos_normalized != 0;
	settings.quantize = quantize != 0;
	settings.pos_float = pos_float != 0;

	QuantizationPosition qp = prepareQuantizationPosition(meshes, settings);
	out[0] = qp.offset[0];
	out[1] = qp.offset[1];
	out[2] = qp.offset[2];
	out[3] = qp.scale;
	out[4] = qp.node_scale;
}

extern "C" void gp_prepare_quantization_texture(
    int num_materials, int num_meshes, const int* mesh_material, const int* variant_counts, const int* variant_data,
    const int* vertex_counts, const float* uv_data, int tex_bits, int quantize, int tex_float,
    float* out_result, int* out_indices)
{
	static cgltf_material material_pool[64];
	cgltf_data data;
	memset(&data, 0, sizeof(data));
	data.materials = material_pool;
	data.materials_count = num_materials;

	std::vector<cgltf_material_mapping> variant_storage;
	std::vector<Mesh> meshes(num_meshes);
	int voff = 0, uoff = 0;
	for (int m = 0; m < num_meshes; ++m)
	{
		meshes[m].type = cgltf_primitive_type_triangles;
		meshes[m].material = mesh_material[m] < 0 ? NULL : &material_pool[mesh_material[m]];

		int vc_mat = variant_counts[m];
		for (int v = 0; v < vc_mat; ++v)
		{
			cgltf_material_mapping mm;
			memset(&mm, 0, sizeof(mm));
			mm.material = &material_pool[variant_data[voff++]];
			meshes[m].variants.push_back(mm);
		}

		int vc = vertex_counts[m];
		meshes[m].streams.resize(1);
		meshes[m].streams[0].type = cgltf_attribute_type_texcoord;
		meshes[m].streams[0].data.resize(vc);
		for (int i = 0; i < vc; ++i)
			for (int k = 0; k < 4; ++k)
				meshes[m].streams[0].data[i].f[k] = uv_data[uoff++];

		// A simple triangle list so computeBounds/computeUvArea have indices.
		for (int i = 0; i + 2 < vc; ++i)
		{
			meshes[m].indices.push_back(i);
			meshes[m].indices.push_back(i + 1);
			meshes[m].indices.push_back(i + 2);
		}
	}

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.tex_bits = tex_bits;
	settings.quantize = quantize != 0;
	settings.tex_float = tex_float != 0;

	std::vector<QuantizationTexture> result(num_materials);
	std::vector<size_t> indices(num_meshes, size_t(-1));
	prepareQuantizationTexture(&data, result, indices, meshes, settings);

	for (int i = 0; i < num_materials; ++i)
	{
		out_result[i * 4 + 0] = result[i].offset[0];
		out_result[i * 4 + 1] = result[i].offset[1];
		out_result[i * 4 + 2] = result[i].scale[0];
		out_result[i * 4 + 3] = result[i].scale[1];
	}
	for (int m = 0; m < num_meshes; ++m)
		out_indices[m] = (int)indices[m];
}

extern "C" void gp_get_position_bounds(const float* data, int count, int target, const float* qp_offset, float qp_scale, int qp_bits, int qp_norm, int quantize, int pos_float, float* out_min, float* out_max)
{
	Stream s;
	s.type = cgltf_attribute_type_position;
	s.target = target;
	s.custom_name = NULL;
	s.data.resize(count);
	for (int i = 0; i < count; ++i)
		for (int k = 0; k < 4; ++k)
			s.data[i].f[k] = data[i * 4 + k];

	QuantizationPosition qp;
	memset(&qp, 0, sizeof(qp));
	memcpy(qp.offset, qp_offset, sizeof(float) * 3);
	qp.scale = qp_scale;
	qp.bits = qp_bits;
	qp.normalized = qp_norm != 0;

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.quantize = quantize != 0;
	settings.pos_float = pos_float != 0;

	getPositionBounds(out_min, out_max, s, qp, settings);
}

extern "C" int gp_write_vertex_stream(
    int type, int index, int target, const float* data, int count,
    const float* qp_offset, float qp_scale, int qp_bits, int qp_norm,
    const float* qt_offset, const float* qt_scale, int qt_bits, int qt_norm,
    const int* flags, int filters, unsigned char* out, int* out_format)
{
	Stream s;
	s.type = (cgltf_attribute_type)type;
	s.index = index;
	s.target = target;
	s.custom_name = NULL;
	s.data.resize(count);
	for (int i = 0; i < count; ++i)
		for (int k = 0; k < 4; ++k)
			s.data[i].f[k] = data[i * 4 + k];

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
	settings.quantize = flags[0] != 0;
	settings.pos_float = flags[1] != 0;
	settings.tex_float = flags[2] != 0;
	settings.nrm_float = flags[3] != 0;
	settings.compress = flags[4] != 0;
	settings.compressmore = flags[5] != 0;
	settings.compresskhr = flags[6] != 0;
	settings.nrm_bits = flags[7];
	settings.col_bits = flags[8];

	std::string bin;
	StreamFormat f = writeVertexStream(bin, s, qp, qt, settings, filters != 0);
	memcpy(out, bin.data(), bin.size());
	out_format[0] = f.type;
	out_format[1] = f.component_type;
	out_format[2] = f.normalized;
	out_format[3] = (int)f.stride;
	out_format[4] = f.filter;
	return (int)bin.size();
}

extern "C" int gp_write_index_stream(const unsigned int* data, int count, unsigned char* out, int* out_format)
{
	std::vector<unsigned int> stream(data, data + count);
	std::string bin;
	StreamFormat f = writeIndexStream(bin, stream);
	memcpy(out, bin.data(), bin.size());
	out_format[0] = f.type;
	out_format[1] = f.component_type;
	out_format[2] = f.normalized;
	out_format[3] = (int)f.stride;
	out_format[4] = f.filter;
	return (int)bin.size();
}

extern "C" int gp_write_keyframe_stream(int type, const float* data, int count, const int* flags, int has_tangents, unsigned char* out, int* out_format)
{
	std::vector<Attr> values(count);
	for (int i = 0; i < count; ++i)
		for (int k = 0; k < 4; ++k)
			values[i].f[k] = data[i * 4 + k];

	Settings settings;
	memset(&settings, 0, sizeof(settings));
	settings.compressmore = flags[0] != 0;
	settings.rot_bits = flags[1];
	settings.trn_bits = flags[2];
	settings.scl_bits = flags[3];

	std::string bin;
	StreamFormat f = writeKeyframeStream(bin, (cgltf_animation_path_type)type, values, settings, has_tangents != 0);
	memcpy(out, bin.data(), bin.size());
	out_format[0] = f.type;
	out_format[1] = f.component_type;
	out_format[2] = f.normalized;
	out_format[3] = (int)f.stride;
	out_format[4] = f.filter;
	return (int)bin.size();
}

extern "C" int gp_compress_vertex_stream(const unsigned char* data, int count, int stride, int level, unsigned char* out)
{
	std::string in((const char*)data, (size_t)count * stride);
	std::string bin;
	compressVertexStream(bin, in, count, stride, level);
	memcpy(out, bin.data(), bin.size());
	return (int)bin.size();
}

extern "C" int gp_compress_index_stream(const unsigned char* data, int count, int stride, unsigned char* out)
{
	std::string in((const char*)data, (size_t)count * stride);
	std::string bin;
	compressIndexStream(bin, in, count, stride);
	memcpy(out, bin.data(), bin.size());
	return (int)bin.size();
}
