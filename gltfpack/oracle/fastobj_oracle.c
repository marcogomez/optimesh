/* Exposes fast_obj's static number parsers for differential testing. Including
   fast_obj.h with FAST_OBJ_IMPLEMENTATION brings parse_float/parse_int into this
   translation unit. */
#define FAST_OBJ_IMPLEMENTATION
#include "fast_obj.h"

float gp_obj_parse_float(const char* s, int* consumed)
{
	float v;
	const char* end = parse_float(s, &v);
	*consumed = (int)(end - s);
	return v;
}

int gp_obj_parse_int(const char* s, int* consumed)
{
	int v;
	const char* end = parse_int(s, &v);
	*consumed = (int)(end - s);
	return v;
}

/* Reads an OBJ file and copies its flat geometry arrays out for comparison.
   Counts are returned as element counts (floats / u32s / triples). */
int gp_obj_read(
    const char* path,
    float* out_pos, int* pos_n, float* out_tex, int* tex_n, float* out_nrm, int* nrm_n, float* out_col, int* col_n,
    unsigned int* out_fv, int* fv_n, unsigned int* out_fm, int* fm_n,
    unsigned int* out_idx, int* idx_n,
    unsigned int* out_obj, int* obj_n, unsigned int* out_grp, int* grp_n)
{
	fastObjMesh* m = fast_obj_read(path);
	if (!m)
		return -1;

	*pos_n = (int)(m->position_count * 3);
	memcpy(out_pos, m->positions, sizeof(float) * (*pos_n));
	*tex_n = (int)(m->texcoord_count * 2);
	memcpy(out_tex, m->texcoords, sizeof(float) * (*tex_n));
	*nrm_n = (int)(m->normal_count * 3);
	memcpy(out_nrm, m->normals, sizeof(float) * (*nrm_n));
	*col_n = (int)(m->color_count * 3);
	memcpy(out_col, m->colors, sizeof(float) * (*col_n));

	*fv_n = (int)m->face_count;
	memcpy(out_fv, m->face_vertices, sizeof(unsigned int) * (*fv_n));
	*fm_n = (int)m->face_count;
	memcpy(out_fm, m->face_materials, sizeof(unsigned int) * (*fm_n));

	*idx_n = (int)m->index_count;
	for (unsigned int i = 0; i < m->index_count; ++i)
	{
		out_idx[i * 3 + 0] = m->indices[i].p;
		out_idx[i * 3 + 1] = m->indices[i].t;
		out_idx[i * 3 + 2] = m->indices[i].n;
	}

	*obj_n = (int)m->object_count;
	for (unsigned int i = 0; i < m->object_count; ++i)
	{
		out_obj[i * 3 + 0] = m->objects[i].face_count;
		out_obj[i * 3 + 1] = m->objects[i].face_offset;
		out_obj[i * 3 + 2] = m->objects[i].index_offset;
	}
	*grp_n = (int)m->group_count;
	for (unsigned int i = 0; i < m->group_count; ++i)
	{
		out_grp[i * 3 + 0] = m->groups[i].face_count;
		out_grp[i * 3 + 1] = m->groups[i].face_offset;
		out_grp[i * 3 + 2] = m->groups[i].index_offset;
	}

	fast_obj_destroy(m);
	return 0;
}

/* Appends s (or "" for NULL) plus a '\n' separator to the text buffer. */
static void gp_obj_append_text(char* out, int* len, const char* s)
{
	if (s)
	{
		size_t n = strlen(s);
		memcpy(out + *len, s, n);
		*len += (int)n;
	}
	out[(*len)++] = '\n';
}

/* Reads an OBJ file and copies its materials and textures out for comparison.
   Per material: 21 floats (Ka Kd Ks Ke Kt, Ns Ni, Tf, d) and 12 ints (illum,
   fallback, the 9 map indices, name-present). Names, texture names, and texture
   paths are newline-separated in the text buffer. */
int gp_obj_read_mtl(
    const char* path,
    float* out_mf, int* mf_n, int* out_mi, int* mi_n,
    char* out_text, int* text_n, int* tex_count)
{
	fastObjMesh* m = fast_obj_read(path);
	if (!m)
		return -1;

	*mf_n = 0;
	*mi_n = 0;
	*text_n = 0;
	for (unsigned int i = 0; i < m->material_count; ++i)
	{
		const fastObjMaterial* mtl = &m->materials[i];
		const float floats[20] = {
		    mtl->Ka[0], mtl->Ka[1], mtl->Ka[2], mtl->Kd[0], mtl->Kd[1], mtl->Kd[2],
		    mtl->Ks[0], mtl->Ks[1], mtl->Ks[2], mtl->Ke[0], mtl->Ke[1], mtl->Ke[2],
		    mtl->Kt[0], mtl->Kt[1], mtl->Kt[2], mtl->Ns, mtl->Ni,
		    mtl->Tf[0], mtl->Tf[1], mtl->Tf[2]};
		const int ints[12] = {
		    mtl->illum, mtl->fallback,
		    (int)mtl->map_Ka, (int)mtl->map_Kd, (int)mtl->map_Ks, (int)mtl->map_Ke, (int)mtl->map_Kt,
		    (int)mtl->map_Ns, (int)mtl->map_Ni, (int)mtl->map_d, (int)mtl->map_bump,
		    mtl->name != NULL};
		memcpy(out_mf + *mf_n, floats, sizeof(floats));
		*mf_n += 20;
		out_mf[(*mf_n)++] = mtl->d;
		memcpy(out_mi + *mi_n, ints, sizeof(ints));
		*mi_n += 12;
		gp_obj_append_text(out_text, text_n, mtl->name);
	}

	*tex_count = (int)m->texture_count;
	for (unsigned int i = 0; i < m->texture_count; ++i)
	{
		gp_obj_append_text(out_text, text_n, m->textures[i].name);
		gp_obj_append_text(out_text, text_n, m->textures[i].path);
	}

	fast_obj_destroy(m);
	return 0;
}
