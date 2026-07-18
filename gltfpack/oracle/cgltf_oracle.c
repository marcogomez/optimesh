/* Compiles cgltf with its implementation and exposes wrappers (including ones
   for static helpers, reachable from this same translation unit) so the Rust
   differential tests can drive the real cgltf code. */

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

size_t gp_cgltf_num_components(int type)
{
	return cgltf_num_components((cgltf_type)type);
}

size_t gp_cgltf_component_size(int component_type)
{
	return cgltf_component_size((cgltf_component_type)component_type);
}

size_t gp_cgltf_calc_size(int type, int component_type)
{
	return cgltf_calc_size((cgltf_type)type, (cgltf_component_type)component_type);
}

int gp_cgltf_element_read_float(const unsigned char* element, int type, int component_type, int normalized, float* out, size_t out_count)
{
	return cgltf_element_read_float(element, (cgltf_type)type, (cgltf_component_type)component_type, normalized, out, out_count);
}

size_t gp_cgltf_decode_uri(char* uri)
{
	return cgltf_decode_uri(uri);
}

int gp_cgltf_load_buffer_base64(size_t size, const char* base64, void* out)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));

	void* data = NULL;
	cgltf_result result = cgltf_load_buffer_base64(&options, size, base64, &data);
	if (result != cgltf_result_success)
		return (int)result;

	memcpy(out, data, size);
	free(data);
	return 0;
}

/* Builds a non-sparse accessor over one buffer view over one buffer. */
static void gp_make_accessor(cgltf_accessor* acc, cgltf_buffer_view* view, cgltf_buffer* buffer, int ct, int type, int norm, size_t offset, size_t count, size_t stride, const unsigned char* buf, size_t buf_size)
{
	memset(buffer, 0, sizeof(*buffer));
	buffer->size = buf_size;
	buffer->data = (void*)buf;

	memset(view, 0, sizeof(*view));
	view->buffer = buffer;
	view->offset = 0;
	view->size = buf_size;

	memset(acc, 0, sizeof(*acc));
	acc->component_type = (cgltf_component_type)ct;
	acc->type = (cgltf_type)type;
	acc->normalized = norm;
	acc->offset = offset;
	acc->count = count;
	acc->stride = stride;
	acc->buffer_view = view;
}

int gp_accessor_read_float(int ct, int type, int norm, size_t offset, size_t count, size_t stride, const unsigned char* buf, size_t buf_size, size_t index, float* out, size_t out_count)
{
	cgltf_accessor acc;
	cgltf_buffer_view view;
	cgltf_buffer buffer;
	gp_make_accessor(&acc, &view, &buffer, ct, type, norm, offset, count, stride, buf, buf_size);
	return cgltf_accessor_read_float(&acc, index, out, out_count);
}

size_t gp_accessor_read_index(int ct, int type, size_t offset, size_t count, size_t stride, const unsigned char* buf, size_t buf_size, size_t index)
{
	cgltf_accessor acc;
	cgltf_buffer_view view;
	cgltf_buffer buffer;
	gp_make_accessor(&acc, &view, &buffer, ct, type, 0, offset, count, stride, buf, buf_size);
	return cgltf_accessor_read_index(&acc, index);
}

size_t gp_accessor_unpack_floats(int ct, int type, int norm, size_t offset, size_t count, size_t stride, const unsigned char* buf, size_t buf_size, float* out, size_t float_count)
{
	cgltf_accessor acc;
	cgltf_buffer_view view;
	cgltf_buffer buffer;
	gp_make_accessor(&acc, &view, &buffer, ct, type, norm, offset, count, stride, buf, buf_size);
	return cgltf_accessor_unpack_floats(&acc, out, float_count);
}

size_t gp_accessor_unpack_indices(int ct, int type, size_t offset, size_t count, size_t stride, const unsigned char* buf, size_t buf_size, void* out, size_t out_component_size, size_t index_count)
{
	cgltf_accessor acc;
	cgltf_buffer_view view;
	cgltf_buffer buffer;
	gp_make_accessor(&acc, &view, &buffer, ct, type, 0, offset, count, stride, buf, buf_size);
	return cgltf_accessor_unpack_indices(&acc, out, out_component_size, index_count);
}

void gp_node_transform_world(int n, const int* has_matrix, const float* matrices, const float* translations, const float* rotations, const float* scales, const int* parents, int index, float* out)
{
	cgltf_node* nodes = (cgltf_node*)calloc((size_t)n, sizeof(cgltf_node));
	for (int i = 0; i < n; ++i)
	{
		nodes[i].has_matrix = has_matrix[i];
		memcpy(nodes[i].matrix, matrices + i * 16, 16 * sizeof(float));
		memcpy(nodes[i].translation, translations + i * 3, 3 * sizeof(float));
		memcpy(nodes[i].rotation, rotations + i * 4, 4 * sizeof(float));
		memcpy(nodes[i].scale, scales + i * 3, 3 * sizeof(float));
		nodes[i].parent = parents[i] >= 0 ? &nodes[parents[i]] : NULL;
	}
	cgltf_node_transform_world(&nodes[index], out);
	free(nodes);
}

size_t gp_decode_string(char* s)
{
	return cgltf_decode_string(s);
}

/* Parses, loads buffers, and copies buffer[0]'s bytes out. Returns its size,
   or a negative cgltf_result on error. */
int gp_cgltf_load_buffer0(const unsigned char* data, size_t size, unsigned char* out, size_t cap)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return -(int)r;

	r = cgltf_load_buffers(&options, d, NULL);
	if (r != cgltf_result_success)
	{
		cgltf_free(d);
		return -(int)r;
	}

	int result = -1;
	if (d->buffers_count > 0 && d->buffers[0].data && d->buffers[0].size <= cap)
	{
		memcpy(out, d->buffers[0].data, d->buffers[0].size);
		result = (int)d->buffers[0].size;
	}
	cgltf_free(d);
	return result;
}

/* Parses and dumps buffer_view[0] meshopt compression fields. */
int gp_cgltf_meshopt(const unsigned char* data, size_t size, int* fields, size_t* sizes)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return (int)r;

	if (d->buffer_views_count > 0)
	{
		const cgltf_buffer_view* v = &d->buffer_views[0];
		fields[0] = v->has_meshopt_compression;
		fields[1] = v->meshopt_compression.mode;
		fields[2] = v->meshopt_compression.filter;
		fields[3] = v->meshopt_compression.is_khr;
		fields[4] = (int)cgltf_buffer_index(d, v->meshopt_compression.buffer);
		sizes[0] = v->meshopt_compression.offset;
		sizes[1] = v->meshopt_compression.size;
		sizes[2] = v->meshopt_compression.stride;
		sizes[3] = v->meshopt_compression.count;
	}
	cgltf_free(d);
	return 0;
}

/* Parses a document and dumps animation/skin/camera/light fields. */
int gp_cgltf_parse_anim(
    const unsigned char* data, size_t size,
    size_t* counts,
    size_t* anim_samplers, size_t* anim_channels, int* anim_c0, int* anim_s0,
    size_t* skin_joints, int* skin_refs,
    int* cam_type, float* cam_data,
    int* light_type, float* light_data)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return (int)r;

	counts[0] = d->animations_count;
	counts[1] = d->skins_count;
	counts[2] = d->cameras_count;
	counts[3] = d->lights_count;

	for (size_t i = 0; i < d->animations_count; ++i)
	{
		const cgltf_animation* a = &d->animations[i];
		anim_samplers[i] = a->samplers_count;
		anim_channels[i] = a->channels_count;
		if (a->channels_count > 0)
		{
			anim_c0[i * 3 + 0] = a->channels[0].sampler ? (int)cgltf_animation_sampler_index(a, a->channels[0].sampler) : -1;
			anim_c0[i * 3 + 1] = a->channels[0].target_node ? (int)cgltf_node_index(d, a->channels[0].target_node) : -1;
			anim_c0[i * 3 + 2] = a->channels[0].target_path;
		}
		if (a->samplers_count > 0)
		{
			anim_s0[i * 3 + 0] = a->samplers[0].input ? (int)cgltf_accessor_index(d, a->samplers[0].input) : -1;
			anim_s0[i * 3 + 1] = a->samplers[0].output ? (int)cgltf_accessor_index(d, a->samplers[0].output) : -1;
			anim_s0[i * 3 + 2] = a->samplers[0].interpolation;
		}
	}
	for (size_t i = 0; i < d->skins_count; ++i)
	{
		skin_joints[i] = d->skins[i].joints_count;
		skin_refs[i * 2 + 0] = d->skins[i].skeleton ? (int)cgltf_node_index(d, d->skins[i].skeleton) : -1;
		skin_refs[i * 2 + 1] = d->skins[i].inverse_bind_matrices ? (int)cgltf_accessor_index(d, d->skins[i].inverse_bind_matrices) : -1;
	}
	for (size_t i = 0; i < d->cameras_count; ++i)
	{
		cam_type[i] = d->cameras[i].type;
		if (d->cameras[i].type == cgltf_camera_type_perspective)
		{
			cam_data[i * 2 + 0] = d->cameras[i].data.perspective.yfov;
			cam_data[i * 2 + 1] = d->cameras[i].data.perspective.znear;
		}
		else if (d->cameras[i].type == cgltf_camera_type_orthographic)
		{
			cam_data[i * 2 + 0] = d->cameras[i].data.orthographic.xmag;
			cam_data[i * 2 + 1] = d->cameras[i].data.orthographic.znear;
		}
	}
	for (size_t i = 0; i < d->lights_count; ++i)
	{
		light_type[i] = d->lights[i].type;
		light_data[i * 4 + 0] = d->lights[i].color[0];
		light_data[i * 4 + 1] = d->lights[i].intensity;
		light_data[i * 4 + 2] = d->lights[i].spot_inner_cone_angle;
		light_data[i * 4 + 3] = d->lights[i].spot_outer_cone_angle;
	}

	cgltf_free(d);
	return 0;
}

/* Parses a document and dumps material/texture/sampler fields. */
int gp_cgltf_parse_materials(
    const unsigned char* data, size_t size,
    size_t* counts,
    int* mat_flags, float* mat_pbr, int* mat_alpha, float* mat_cutoff, int* mat_tex,
    int* tex_image, int* tex_sampler, int* tex_basisu,
    int* smp_filters)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return (int)r;

	counts[0] = d->materials_count;
	counts[1] = d->textures_count;
	counts[2] = d->samplers_count;
	counts[3] = d->images_count;

	for (size_t i = 0; i < d->materials_count; ++i)
	{
		const cgltf_material* m = &d->materials[i];
		mat_flags[i] =
		    (m->has_pbr_metallic_roughness ? 1 : 0) | (m->has_pbr_specular_glossiness ? 2 : 0) |
		    (m->has_clearcoat ? 4 : 0) | (m->has_transmission ? 8 : 0) | (m->has_volume ? 16 : 0) |
		    (m->has_ior ? 32 : 0) | (m->has_specular ? 64 : 0) | (m->has_sheen ? 128 : 0) |
		    (m->has_emissive_strength ? 256 : 0) | (m->unlit ? 512 : 0) | (m->double_sided ? 1024 : 0);
		for (int k = 0; k < 4; ++k)
			mat_pbr[i * 6 + k] = m->pbr_metallic_roughness.base_color_factor[k];
		mat_pbr[i * 6 + 4] = m->pbr_metallic_roughness.metallic_factor;
		mat_pbr[i * 6 + 5] = m->pbr_metallic_roughness.roughness_factor;
		mat_alpha[i] = m->alpha_mode;
		mat_cutoff[i] = m->alpha_cutoff;
		mat_tex[i * 4 + 0] = m->pbr_metallic_roughness.base_color_texture.texture ? (int)cgltf_texture_index(d, m->pbr_metallic_roughness.base_color_texture.texture) : -1;
		mat_tex[i * 4 + 1] = m->normal_texture.texture ? (int)cgltf_texture_index(d, m->normal_texture.texture) : -1;
		mat_tex[i * 4 + 2] = m->occlusion_texture.texture ? (int)cgltf_texture_index(d, m->occlusion_texture.texture) : -1;
		mat_tex[i * 4 + 3] = m->emissive_texture.texture ? (int)cgltf_texture_index(d, m->emissive_texture.texture) : -1;
	}
	for (size_t i = 0; i < d->textures_count; ++i)
	{
		const cgltf_texture* t = &d->textures[i];
		tex_image[i] = t->image ? (int)cgltf_image_index(d, t->image) : -1;
		tex_sampler[i] = t->sampler ? (int)cgltf_sampler_index(d, t->sampler) : -1;
		tex_basisu[i] = (t->has_basisu ? 1 : 0);
	}
	for (size_t i = 0; i < d->samplers_count; ++i)
	{
		smp_filters[i * 4 + 0] = d->samplers[i].mag_filter;
		smp_filters[i * 4 + 1] = d->samplers[i].min_filter;
		smp_filters[i * 4 + 2] = d->samplers[i].wrap_s;
		smp_filters[i * 4 + 3] = d->samplers[i].wrap_t;
	}

	cgltf_free(d);
	return 0;
}

/* Parses a document and dumps node/mesh/scene fields. Returns cgltf_result. */
int gp_cgltf_parse_nodes(
    const unsigned char* data, size_t size,
    size_t* counts,
    int* node_mesh, size_t* node_children, int* node_parent, int* node_flags, float* node_trs,
    size_t* mesh_prims, int* mesh_p0_type, size_t* mesh_p0_attrs, int* mesh_p0_indices, int* mesh_p0_material,
    size_t* scene_nodes)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return (int)r;

	counts[0] = d->meshes_count;
	counts[1] = d->nodes_count;
	counts[2] = d->scenes_count;

	for (size_t i = 0; i < d->nodes_count; ++i)
	{
		const cgltf_node* n = &d->nodes[i];
		node_mesh[i] = n->mesh ? (int)cgltf_mesh_index(d, n->mesh) : -1;
		node_children[i] = n->children_count;
		node_parent[i] = n->parent ? (int)cgltf_node_index(d, n->parent) : -1;
		node_flags[i] = (n->has_translation ? 1 : 0) | (n->has_rotation ? 2 : 0) | (n->has_scale ? 4 : 0) | (n->has_matrix ? 8 : 0);
		node_trs[i * 3 + 0] = n->translation[0];
		node_trs[i * 3 + 1] = n->rotation[3];
		node_trs[i * 3 + 2] = n->scale[0];
	}
	for (size_t i = 0; i < d->meshes_count; ++i)
	{
		const cgltf_mesh* m = &d->meshes[i];
		mesh_prims[i] = m->primitives_count;
		if (m->primitives_count > 0)
		{
			const cgltf_primitive* p = &m->primitives[0];
			mesh_p0_type[i] = p->type;
			mesh_p0_attrs[i] = p->attributes_count;
			mesh_p0_indices[i] = p->indices ? (int)cgltf_accessor_index(d, p->indices) : -1;
			mesh_p0_material[i] = p->material ? (int)cgltf_material_index(d, p->material) : -1;
		}
	}
	for (size_t i = 0; i < d->scenes_count; ++i)
		scene_nodes[i] = d->scenes[i].nodes_count;

	cgltf_free(d);
	return 0;
}

/* Parses a document and dumps the Stage-1 fields into caller arrays.
   Returns the cgltf_result (0 == success). */
int gp_cgltf_parse_summary(
    const unsigned char* data, size_t size,
    int* file_type, size_t* counts,
    int* acc_ct, int* acc_type, int* acc_norm, size_t* acc_offset, size_t* acc_count, size_t* acc_stride, int* acc_bv, int* acc_sparse, int* acc_minmax,
    size_t* bv_buffer, size_t* bv_offset, size_t* bv_size, size_t* bv_stride, int* bv_target,
    size_t* buf_size, int* buf_uri,
    char* version, size_t version_cap)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* d = NULL;
	cgltf_result r = cgltf_parse(&options, data, size, &d);
	if (r != cgltf_result_success)
		return (int)r;

	*file_type = d->file_type;
	counts[0] = d->accessors_count;
	counts[1] = d->buffer_views_count;
	counts[2] = d->buffers_count;
	counts[3] = d->scenes_count;

	for (size_t i = 0; i < d->accessors_count; ++i)
	{
		const cgltf_accessor* a = &d->accessors[i];
		acc_ct[i] = a->component_type;
		acc_type[i] = a->type;
		acc_norm[i] = a->normalized;
		acc_offset[i] = a->offset;
		acc_count[i] = a->count;
		acc_stride[i] = a->stride;
		acc_bv[i] = a->buffer_view ? (int)cgltf_buffer_view_index(d, a->buffer_view) : -1;
		acc_sparse[i] = a->is_sparse;
		acc_minmax[i] = (a->has_min ? 1 : 0) | (a->has_max ? 2 : 0);
	}
	for (size_t i = 0; i < d->buffer_views_count; ++i)
	{
		const cgltf_buffer_view* v = &d->buffer_views[i];
		bv_buffer[i] = cgltf_buffer_index(d, v->buffer);
		bv_offset[i] = v->offset;
		bv_size[i] = v->size;
		bv_stride[i] = v->stride;
		bv_target[i] = v->type;
	}
	for (size_t i = 0; i < d->buffers_count; ++i)
	{
		buf_size[i] = d->buffers[i].size;
		buf_uri[i] = d->buffers[i].uri ? 1 : 0;
	}

	version[0] = 0;
	if (d->asset.version)
	{
		strncpy(version, d->asset.version, version_cap - 1);
		version[version_cap - 1] = 0;
	}

	cgltf_free(d);
	return 0;
}

int gp_skip_json(const char* js, size_t len, int start)
{
	jsmn_parser parser;
	jsmn_init(&parser);
	int count = jsmn_parse(&parser, js, len, NULL, 0);
	if (count <= 0)
		return -1000;

	jsmntok_t* tokens = (jsmntok_t*)malloc(sizeof(jsmntok_t) * count);
	jsmn_init(&parser);
	int r = jsmn_parse(&parser, js, len, tokens, count);
	int result = (r >= 0 && start < r) ? cgltf_skip_json(tokens, start) : -1000;
	free(tokens);
	return result;
}

int gp_parse_json_float_array(const char* js, size_t len, int size, float* out)
{
	jsmn_parser parser;
	jsmn_init(&parser);
	int count = jsmn_parse(&parser, js, len, NULL, 0);
	if (count <= 0)
		return -1000;

	jsmntok_t* tokens = (jsmntok_t*)malloc(sizeof(jsmntok_t) * count);
	jsmn_init(&parser);
	int r = jsmn_parse(&parser, js, len, tokens, count);
	int result = (r >= 0) ? cgltf_parse_json_float_array(tokens, 0, (const uint8_t*)js, out, size) : -1000;
	free(tokens);
	return result;
}

int gp_json_to_int(const char* s, size_t len)
{
	jsmntok_t t;
	memset(&t, 0, sizeof(t));
	t.type = JSMN_PRIMITIVE;
	t.start = 0;
	t.end = (ptrdiff_t)len;
	return cgltf_json_to_int(&t, (const uint8_t*)s);
}

size_t gp_json_to_size(const char* s, size_t len)
{
	jsmntok_t t;
	memset(&t, 0, sizeof(t));
	t.type = JSMN_PRIMITIVE;
	t.start = 0;
	t.end = (ptrdiff_t)len;
	return cgltf_json_to_size(&t, (const uint8_t*)s);
}

float gp_json_to_float(const char* s, size_t len)
{
	jsmntok_t t;
	memset(&t, 0, sizeof(t));
	t.type = JSMN_PRIMITIVE;
	t.start = 0;
	t.end = (ptrdiff_t)len;
	return cgltf_json_to_float(&t, (const uint8_t*)s);
}

int gp_json_to_bool(const char* s, size_t len)
{
	jsmntok_t t;
	memset(&t, 0, sizeof(t));
	t.type = JSMN_PRIMITIVE;
	t.start = 0;
	t.end = (ptrdiff_t)len;
	return cgltf_json_to_bool(&t, (const uint8_t*)s);
}

int gp_json_strcmp(const char* json, size_t len, const char* str)
{
	jsmntok_t t;
	memset(&t, 0, sizeof(t));
	t.type = JSMN_STRING;
	t.start = 0;
	t.end = (ptrdiff_t)len;
	return cgltf_json_strcmp(&t, (const uint8_t*)json, str);
}

int gp_jsmn_tokenize(const char* js, size_t len, int* types, ptrdiff_t* starts, ptrdiff_t* ends, int* sizes, ptrdiff_t* parents, size_t cap)
{
	jsmn_parser parser;
	jsmn_init(&parser);
	int count = jsmn_parse(&parser, js, len, NULL, 0);
	if (count < 0)
		return count;

	jsmntok_t* tokens = (jsmntok_t*)malloc(sizeof(jsmntok_t) * (count > 0 ? (size_t)count : 1));
	jsmn_init(&parser);
	int result = jsmn_parse(&parser, js, len, tokens, count);

	if (result >= 0)
	{
		for (int i = 0; i < result && (size_t)i < cap; ++i)
		{
			types[i] = tokens[i].type;
			starts[i] = tokens[i].start;
			ends[i] = tokens[i].end;
			sizes[i] = tokens[i].size;
			parents[i] = tokens[i].parent;
		}
	}

	free(tokens);
	return result;
}
