// C-callable wrapper around gltfpack's material comparison. Including material.cpp
// brings the file-static areMaterialsEqual into scope; readImage/hasAlpha it also
// references link from image_oracle (the real image.cpp implementations).

#include "gltfpack.h"

#include "material.cpp"

#include <string.h>

extern "C" int gp_materials_equal(const char* json, int len, int i, int j, int keep_extras)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));

	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	Settings settings = {};
	settings.keep_extras = keep_extras != 0;

	int result = areMaterialsEqual(data->materials[i], data->materials[j], settings) ? 1 : 0;

	cgltf_free(data);
	return result;
}

extern "C" int gp_analyze_materials(const char* json, int len,
    int* out_utt, int* out_nt, int* out_unlit, unsigned int* out_mask,
    int* out_tex_keep, int* out_img_kind, int* out_img_nm, int* out_img_srgb,
    int* out_counts)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));

	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<MaterialInfo> materials(data->materials_count);
	std::vector<TextureInfo> textures(data->textures_count);
	std::vector<ImageInfo> images(data->images_count);
	memset(materials.data(), 0, materials.size() * sizeof(MaterialInfo));
	memset(textures.data(), 0, textures.size() * sizeof(TextureInfo));
	memset(images.data(), 0, images.size() * sizeof(ImageInfo));

	analyzeMaterials(data, materials, textures, images);

	for (size_t m = 0; m < materials.size(); ++m)
	{
		out_utt[m] = materials[m].uses_texture_transform;
		out_nt[m] = materials[m].needs_tangents;
		out_unlit[m] = materials[m].unlit;
		out_mask[m] = materials[m].texture_set_mask;
	}
	for (size_t t = 0; t < textures.size(); ++t)
		out_tex_keep[t] = textures[t].keep;
	for (size_t i = 0; i < images.size(); ++i)
	{
		out_img_kind[i] = (int)images[i].kind;
		out_img_nm[i] = images[i].normal_map;
		out_img_srgb[i] = images[i].srgb;
	}

	out_counts[0] = (int)materials.size();
	out_counts[1] = (int)textures.size();
	out_counts[2] = (int)images.size();

	cgltf_free(data);
	return 0;
}

extern "C" int gp_merge_textures(const char* json, int len, const int* keep, int* out_keep, int* out_remap)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<TextureInfo> textures(data->textures_count);
	for (size_t i = 0; i < textures.size(); ++i)
	{
		memset(&textures[i], 0, sizeof(TextureInfo));
		textures[i].keep = keep[i] != 0;
	}

	mergeTextures(data, textures);

	for (size_t i = 0; i < textures.size(); ++i)
	{
		out_keep[i] = textures[i].keep;
		out_remap[i] = textures[i].remap;
	}
	cgltf_free(data);
	return 0;
}

extern "C" int gp_optimize_materials(const char* json, int len, const int* mesh_alpha, int* out_alpha_mode, float* out_alpha_cutoff)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<MaterialInfo> materials(data->materials_count);
	for (size_t i = 0; i < materials.size(); ++i)
	{
		memset(&materials[i], 0, sizeof(MaterialInfo));
		materials[i].mesh_alpha = mesh_alpha[i] != 0;
	}
	std::vector<ImageInfo> images(data->images_count);
	for (size_t i = 0; i < images.size(); ++i)
		memset(&images[i], 0, sizeof(ImageInfo));

	optimizeMaterials(data, materials, images, NULL);

	for (size_t i = 0; i < materials.size(); ++i)
	{
		out_alpha_mode[i] = data->materials[i].alpha_mode;
		out_alpha_cutoff[i] = data->materials[i].alpha_cutoff;
	}
	cgltf_free(data);
	return 0;
}

extern "C" int gp_merge_mesh_materials(const char* json, int len, int num_meshes, const int* mesh_mats, int keep_materials, int* out_mats)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));

	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;

	std::vector<Mesh> meshes(num_meshes);
	for (int m = 0; m < num_meshes; ++m)
		if (mesh_mats[m] >= 0)
			meshes[m].material = &data->materials[mesh_mats[m]];

	Settings settings = {};
	settings.keep_materials = keep_materials != 0;
	mergeMeshMaterials(data, meshes, settings);

	for (int m = 0; m < num_meshes; ++m)
		out_mats[m] = meshes[m].material ? (int)(meshes[m].material - data->materials) : -1;

	cgltf_free(data);
	return 0;
}
