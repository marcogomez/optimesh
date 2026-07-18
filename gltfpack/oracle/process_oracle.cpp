// End-to-end oracle for gltfpack's process(): parses a glTF in memory, builds
// meshes/animations via parsegltf.cpp's parsers, then runs a verbatim copy of
// process() (gltfpack.cpp has main(), so it cannot be #included directly). The
// writers and processors it calls all link from the other oracle libraries.

#include "gltfpack.h"

#include <algorithm>
#include <unordered_map>
#include <stdint.h>
#include <string.h>
#include <string>
#include <vector>

#include "../src/meshoptimizer.h"

#include "parsegltf.cpp"

#include "parseobj.cpp"

// Stats/report helpers are static in gltfpack.cpp and only run under -v / report
// paths, which this oracle never sets; stub them so process() links.
static void printMeshStats(const std::vector<Mesh>&, const char*) {}
static void printSceneStats(const std::vector<BufferView>&, const std::vector<Mesh>&, size_t, size_t, size_t, size_t, size_t) {}
static void printAttributeStats(const std::vector<BufferView>&, BufferView::Kind, const char*) {}
static void printImageStats(const std::vector<BufferView>&, TextureKind, const char*) {}
static bool printReport(const char*, const std::vector<BufferView>&, const std::vector<Mesh>&, size_t, size_t, size_t, size_t, size_t, size_t, size_t) { return true; }

std::string getVersion()
{
	char result[32];
	snprintf(result, sizeof(result), "%d.%d", MESHOPTIMIZER_VERSION / 1000, (MESHOPTIMIZER_VERSION % 1000) / 10);
	return result;
}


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
			default:
				assert(!"Unknown compression type");
			}

			if (fallback)
				*fallback += view.data;
			fallback_size += view.data.size();
		}

		size_t raw_offset = (view.compression != BufferView::Compression_None) ? fallback_offset : bin_offset;

		comma(json);
		writeBufferView(json, view.kind, view.filter, count, view.stride, raw_offset, view.data.size(), view.compression, bin_offset, bin.size() - bin_offset, meshopt_ext);

		// record written bytes for statistics
		view.bytes = bin.size() - bin_offset;

		// align each bufferView by 4 bytes
		bin.resize((bin.size() + 3) & ~3);
		if (fallback)
			fallback->resize((fallback->size() + 3) & ~3);
		fallback_size = (fallback_size + 3) & ~3;
	}
}

static bool canTransformMesh(const Mesh& mesh)
{
	// volume thickness is specified in mesh coordinate space; to avoid modifying materials we prohibit transforming meshes with volume materials
	if (mesh.material && mesh.material->has_volume && mesh.material->volume.thickness_factor > 0.f)
		return false;

	return true;
}

static void detachMesh(Mesh& mesh, cgltf_data* data, const std::vector<NodeInfo>& nodes, const Settings& settings)
{
	// mesh is already instanced, skip
	if (!mesh.instances.empty())
		return;

	// mesh is already world space, skip
	if (mesh.nodes.empty())
		return;

	// note: when -kn is specified, we keep mesh-node attachment so that named nodes can be transformed
	if (settings.keep_nodes)
		return;

	// we keep skinned meshes or meshes with morph targets as is
	// in theory we could transform both, but in practice transforming morph target meshes is more involved,
	// and reparenting skinned meshes leads to incorrect bounding box generated in three.js
	if (mesh.skin || mesh.targets)
		return;

	bool any_animated = false;
	for (size_t j = 0; j < mesh.nodes.size(); ++j)
		any_animated |= nodes[mesh.nodes[j] - data->nodes].animated;

	// animated meshes will be anchored to the same node that they used to be in to retain the animation
	if (any_animated)
		return;

	int scene = nodes[mesh.nodes[0] - data->nodes].scene;
	bool any_other_scene = false;
	for (size_t j = 0; j < mesh.nodes.size(); ++j)
		any_other_scene |= scene != nodes[mesh.nodes[j] - data->nodes].scene;

	// we only merge instances when all nodes have a single consistent scene
	if (scene < 0 || any_other_scene)
		return;

	// we only merge multiple instances together if requested
	// this often makes the scenes faster to render by reducing the draw call count, but can result in larger files
	if (mesh.nodes.size() > 1 && !settings.mesh_merge && !settings.mesh_instancing)
		return;

	// mesh has duplicate geometry; detaching it would increase the size due to unique world-space transforms
	if (mesh.nodes.size() == 1 && mesh.geometry_duplicate && !settings.mesh_merge)
		return;

	// prefer instancing if possible, use merging otherwise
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

		assert(mesh.nodes.empty());
		mesh.scene = scene;
	}
}

static bool isExtensionSupported(const ExtensionInfo* extensions, size_t count, const char* name)
{
	for (size_t i = 0; i < count; ++i)
		if (strcmp(extensions[i].name, name) == 0)
			return true;

	return false;
}

namespace std
{
template <>
struct hash<std::pair<uint64_t, uint64_t> >
{
	size_t operator()(const std::pair<uint64_t, uint64_t>& x) const
	{
		return std::hash<uint64_t>()(x.first ^ x.second);
	}
};
} // namespace std


static size_t process(cgltf_data* data, const char* input_path, const char* output_path, const char* report_path, std::vector<Mesh>& meshes, std::vector<Animation>& animations, const Settings& settings, std::string& json, std::string& bin, std::string& fallback, size_t& fallback_size, const char* meshopt_ext)
{
	if (settings.verbose)
	{
		printf("input: %d nodes, %d meshes (%d primitives), %d materials, %d skins, %d animations, %d images\n",
		    int(data->nodes_count), int(data->meshes_count), int(meshes.size()), int(data->materials_count), int(data->skins_count), int(animations.size()), int(data->images_count));
		printMeshStats(meshes, "input");
	}

	for (size_t i = 0; i < animations.size(); ++i)
		processAnimation(animations[i], settings);

	std::vector<NodeInfo> nodes(data->nodes_count);

	markScenes(data, nodes);
	markAnimated(data, nodes, animations);

	mergeMeshMaterials(data, meshes, settings);
	if (settings.mesh_dedup)
		dedupMeshes(meshes, settings);

	for (size_t i = 0; i < meshes.size(); ++i)
		detachMesh(meshes[i], data, nodes, settings);

	// material information is required for mesh and image processing
	std::vector<MaterialInfo> materials(data->materials_count);
	std::vector<TextureInfo> textures(data->textures_count);
	std::vector<ImageInfo> images(data->images_count);

	// mark materials that need to keep blending due to mesh vertex colors
	for (size_t i = 0; i < meshes.size(); ++i)
	{
		Mesh& mesh = meshes[i];

		// skip hasAlpha check unless it's required
		if ((((mesh.material && mesh.material->alpha_mode != cgltf_alpha_mode_opaque) || mesh.variants.size()) && hasVertexAlpha(mesh)) || hasInstanceAlpha(mesh.instances))
		{
			if (mesh.material)
				materials[mesh.material - data->materials].mesh_alpha = true;

			for (size_t j = 0; j < mesh.variants.size(); ++j)
				materials[mesh.variants[j].material - data->materials].mesh_alpha = true;
		}
	}

	analyzeMaterials(data, materials, textures, images);

	mergeTextures(data, textures);

	optimizeMaterials(data, materials, images, input_path);

	// streams need to be filtered before mesh merging (or processing) to make sure we can merge meshes with redundant streams
	for (size_t i = 0; i < meshes.size(); ++i)
	{
		Mesh& mesh = meshes[i];
		MaterialInfo mi = mesh.material ? materials[mesh.material - data->materials] : MaterialInfo();

		// merge material requirements across all variants
		for (size_t j = 0; j < mesh.variants.size(); ++j)
		{
			MaterialInfo vi = materials[mesh.variants[j].material - data->materials];

			mi.needs_tangents |= vi.needs_tangents;
			mi.texture_set_mask |= vi.texture_set_mask;
			mi.unlit &= vi.unlit;
		}

		if (!settings.keep_attributes)
			filterStreams(mesh, mi);

		if (settings.mesh_tangents && (mi.needs_tangents || settings.keep_attributes))
			generateTangents(mesh);
	}

	mergeMeshes(meshes, settings);
	filterEmptyMeshes(meshes);

	markNeededNodes(data, nodes, meshes, animations, settings);
	markNeededMaterials(data, materials, meshes, settings);

	if (settings.simplify_scaled && settings.simplify_ratio < 1)
		computeMeshQuality(meshes);

	for (size_t i = 0; i < meshes.size(); ++i)
	{
		Mesh& mesh = meshes[i];
		processMesh(mesh, settings);

		if (mesh.geometry_duplicate)
			hashMesh(mesh);
	}

	filterEmptyMeshes(meshes); // some meshes may become empty after processing

	QuantizationPosition qp = prepareQuantizationPosition(meshes, settings);

	std::vector<QuantizationTexture> qt_materials(materials.size());
	std::vector<size_t> qt_meshes(meshes.size(), size_t(-1));
	prepareQuantizationTexture(data, qt_materials, qt_meshes, meshes, settings);

	QuantizationTexture qt_dummy = {};
	qt_dummy.bits = settings.tex_bits;

	std::string json_images;
	std::string json_samplers;
	std::string json_textures;
	std::string json_materials;
	std::string json_accessors;
	std::string json_meshes;
	std::string json_nodes;
	std::string json_skins;
	std::vector<std::string> json_roots(data->scenes_count);
	std::string json_animations;
	std::string json_cameras;
	std::string json_extensions;

	std::vector<BufferView> views;

	bool ext_pbr_specular_glossiness = false;
	bool ext_clearcoat = false;
	bool ext_transmission = false;
	bool ext_ior = false;
	bool ext_specular = false;
	bool ext_sheen = false;
	bool ext_volume = false;
	bool ext_emissive_strength = false;
	bool ext_iridescence = false;
	bool ext_anisotropy = false;
	bool ext_dispersion = false;
	bool ext_diffuse_transmission = false;
	bool ext_unlit = false;
	bool ext_instancing = false;
	bool ext_texture_transform = false;
	bool ext_texture_basisu = false;
	bool ext_texture_webp = false;

	size_t accr_offset = 0;
	size_t node_offset = 0;
	size_t mesh_offset = 0;
	size_t texture_offset = 0;
	size_t material_offset = 0;

	for (size_t i = 0; i < data->samplers_count; ++i)
	{
		const cgltf_sampler& sampler = data->samplers[i];

		comma(json_samplers);
		append(json_samplers, "{");
		writeSampler(json_samplers, sampler);
		append(json_samplers, "}");
	}

	std::vector<std::string> encoded_images(data->images_count);

#ifdef WITH_BASISU
	if (data->images_count && settings.texture_ktx2)
		encodeImagesBasis(encoded_images.data(), data, images, input_path, settings);
#endif

#ifdef WITH_LIBWEBP
	if (data->images_count && settings.texture_webp)
		encodeImagesWebP(encoded_images.data(), data, images, input_path, settings);
#endif

	for (size_t i = 0; i < data->images_count; ++i)
	{
		const cgltf_image& image = data->images[i];

		std::string* encoded = !encoded_images[i].empty() ? &encoded_images[i] : NULL;

		comma(json_images);
		append(json_images, "{");
		writeImage(json_images, views, image, images[i], encoded, i, input_path, output_path, settings);
		append(json_images, "}");

		if (encoded)
			*encoded = std::string(); // reclaim memory early
	}

	for (size_t i = 0; i < data->textures_count; ++i)
	{
		const cgltf_texture& texture = data->textures[i];

		if (!textures[i].keep)
			continue;

		comma(json_textures);
		append(json_textures, "{");
		writeTexture(json_textures, texture, texture.image ? &images[texture.image - data->images] : NULL, data, settings);
		append(json_textures, "}");

		assert(textures[i].remap == int(texture_offset));
		texture_offset++;
		ext_texture_basisu = ext_texture_basisu || texture.has_basisu;
		ext_texture_webp = ext_texture_webp || texture.has_webp;
	}

	for (size_t i = 0; i < data->materials_count; ++i)
	{
		MaterialInfo& mi = materials[i];

		if (!mi.keep)
			continue;

		const cgltf_material& material = data->materials[i];

		comma(json_materials);
		append(json_materials, "{");
		writeMaterial(json_materials, data, material, settings.quantize && !settings.pos_float ? &qp : NULL, settings.quantize && !settings.tex_float ? &qt_materials[i] : NULL, textures);
		if (settings.keep_extras)
			writeExtras(json_materials, material.extras);
		append(json_materials, "}");

		mi.remap = int(material_offset);
		material_offset++;

		ext_pbr_specular_glossiness = ext_pbr_specular_glossiness || material.has_pbr_specular_glossiness;
		ext_clearcoat = ext_clearcoat || material.has_clearcoat;
		ext_transmission = ext_transmission || material.has_transmission;
		ext_ior = ext_ior || material.has_ior;
		ext_specular = ext_specular || material.has_specular;
		ext_sheen = ext_sheen || material.has_sheen;
		ext_volume = ext_volume || material.has_volume;
		ext_emissive_strength = ext_emissive_strength || material.has_emissive_strength;
		ext_iridescence = ext_iridescence || material.has_iridescence;
		ext_diffuse_transmission = ext_diffuse_transmission || material.has_diffuse_transmission;
		ext_anisotropy = ext_anisotropy || material.has_anisotropy;
		ext_dispersion = ext_dispersion || material.has_dispersion;
		ext_unlit = ext_unlit || material.unlit;
		ext_texture_transform = ext_texture_transform || mi.uses_texture_transform;
	}

	std::unordered_map<std::pair<uint64_t, uint64_t>, std::pair<size_t, size_t> > primitive_cache;

	for (size_t i = 0; i < meshes.size(); ++i)
	{
		const Mesh& mesh = meshes[i];

		comma(json_meshes);
		append(json_meshes, "{\"primitives\":[");

		size_t pi = i;
		for (; pi < meshes.size(); ++pi)
		{
			const Mesh& prim = meshes[pi];

			if (prim.scene != mesh.scene || prim.skin != mesh.skin || prim.targets != mesh.targets)
				break;

			if (pi > i && (mesh.instances.size() || prim.instances.size()))
				break;

			if (!compareMeshNodes(mesh, prim))
				break;

			if (!compareMeshTargets(mesh, prim))
				break;

			const QuantizationTexture& qt = qt_meshes[pi] == size_t(-1) ? qt_dummy : qt_materials[qt_meshes[pi]];

			comma(json_meshes);

			if (prim.geometry_duplicate)
			{
				std::pair<size_t, size_t>& primitive_json = primitive_cache[std::make_pair(prim.geometry_hash[0], prim.geometry_hash[1])];

				if (primitive_json.second)
				{
					// reuse previously written accessors
					json_meshes.append(json_meshes, primitive_json.first, primitive_json.second);
				}
				else
				{
					primitive_json.first = json_meshes.size();
					writeMeshGeometry(json_meshes, views, json_accessors, accr_offset, prim, qp, qt, settings);
					primitive_json.second = json_meshes.size() - primitive_json.first;
				}
			}
			else
			{
				writeMeshGeometry(json_meshes, views, json_accessors, accr_offset, prim, qp, qt, settings);
			}

			if (prim.material)
			{
				MaterialInfo& mi = materials[prim.material - data->materials];

				assert(mi.keep);
				append(json_meshes, ",\"material\":");
				append(json_meshes, size_t(mi.remap));
			}

			if (prim.variants.size())
			{
				append(json_meshes, ",\"extensions\":{\"KHR_materials_variants\":{\"mappings\":[");

				for (size_t j = 0; j < prim.variants.size(); ++j)
				{
					const cgltf_material_mapping& variant = prim.variants[j];
					MaterialInfo& mi = materials[variant.material - data->materials];

					assert(mi.keep);
					comma(json_meshes);
					append(json_meshes, "{\"material\":");
					append(json_meshes, size_t(mi.remap));
					append(json_meshes, ",\"variants\":[");
					append(json_meshes, size_t(variant.variant));
					append(json_meshes, "]}");
				}

				append(json_meshes, "]}}");
			}

			if (settings.keep_extras)
				writeExtras(json_meshes, prim.extras);

			append(json_meshes, "}");
		}

		append(json_meshes, "]");

		if (mesh.target_weights.size())
		{
			append(json_meshes, ",\"weights\":");
			append(json_meshes, mesh.target_weights.data(), mesh.target_weights.size());
		}

		if (mesh.target_names.size())
		{
			append(json_meshes, ",\"extras\":{\"targetNames\":[");
			for (size_t j = 0; j < mesh.target_names.size(); ++j)
			{
				comma(json_meshes);
				append(json_meshes, "\"");
				append(json_meshes, mesh.target_names[j]);
				append(json_meshes, "\"");
			}
			append(json_meshes, "]}");
		}

		append(json_meshes, "}");

		if (mesh.nodes.size())
		{
			for (size_t j = 0; j < mesh.nodes.size(); ++j)
			{
				NodeInfo& ni = nodes[mesh.nodes[j] - data->nodes];
				assert(ni.keep);

				// if we don't use position quantization, prefer attaching the mesh to its node directly
				if (!ni.has_mesh && (!settings.quantize || settings.pos_float || (qp.offset[0] == 0.f && qp.offset[1] == 0.f && qp.offset[2] == 0 && qp.node_scale == 1.f)))
				{
					ni.has_mesh = true;
					ni.mesh_index = mesh_offset;
					ni.mesh_skin = mesh.skin;
				}
				else
				{
					ni.mesh_nodes.push_back(node_offset);

					writeMeshNode(json_nodes, mesh_offset, mesh.nodes[j], mesh.skin, data, settings.quantize && !settings.pos_float ? &qp : NULL);

					node_offset++;
				}
			}
		}

		if (mesh.instances.size())
		{
			assert(mesh.scene >= 0);
			comma(json_roots[mesh.scene]);
			append(json_roots[mesh.scene], node_offset);

			bool has_color = false;
			for (const Instance& instance : mesh.instances)
				has_color |= (instance.color[0] != 1.f || instance.color[1] != 1.f || instance.color[2] != 1.f || instance.color[3] != 1.f);

			size_t instance_accr = writeInstances(views, json_accessors, accr_offset, mesh.instances, qp, has_color, settings);

			assert(!mesh.skin);
			writeMeshNodeInstanced(json_nodes, mesh_offset, instance_accr, has_color);

			node_offset++;
		}

		if (mesh.nodes.empty() && mesh.instances.empty())
		{
			assert(mesh.scene >= 0);
			comma(json_roots[mesh.scene]);
			append(json_roots[mesh.scene], node_offset);

			writeMeshNode(json_nodes, mesh_offset, NULL, mesh.skin, data, settings.quantize && !settings.pos_float ? &qp : NULL);

			node_offset++;
		}

		mesh_offset++;
		ext_instancing = ext_instancing || !mesh.instances.empty();

		// skip all meshes that we've written in this iteration
		assert(pi > i);
		i = pi - 1;
	}

	remapNodes(data, nodes, node_offset);

	for (size_t i = 0; i < data->nodes_count; ++i)
	{
		NodeInfo& ni = nodes[i];

		if (!ni.keep)
			continue;

		const cgltf_node& node = data->nodes[i];

		comma(json_nodes);
		append(json_nodes, "{");
		writeNode(json_nodes, node, nodes, data);
		if (settings.keep_extras)
			writeExtras(json_nodes, node.extras);
		append(json_nodes, "}");
	}

	for (size_t i = 0; i < data->scenes_count; ++i)
	{
		for (size_t j = 0; j < data->scenes[i].nodes_count; ++j)
		{
			NodeInfo& ni = nodes[data->scenes[i].nodes[j] - data->nodes];

			if (ni.keep)
			{
				comma(json_roots[i]);
				append(json_roots[i], size_t(ni.remap));
			}
		}
	}

	for (size_t i = 0; i < data->skins_count; ++i)
	{
		const cgltf_skin& skin = data->skins[i];

		size_t matrix_accr = writeJointBindMatrices(views, json_accessors, accr_offset, skin, qp, settings);

		writeSkin(json_skins, skin, matrix_accr, nodes, data);
	}

	for (size_t i = 0; i < animations.size(); ++i)
	{
		const Animation& animation = animations[i];

		writeAnimation(json_animations, views, json_accessors, accr_offset, animation, i, data, nodes, settings);
	}

	for (size_t i = 0; i < data->cameras_count; ++i)
	{
		const cgltf_camera& camera = data->cameras[i];

		writeCamera(json_cameras, camera);
	}

	if (data->lights_count > 0)
	{
		comma(json_extensions);
		append(json_extensions, "\"KHR_lights_punctual\":{\"lights\":[");

		for (size_t i = 0; i < data->lights_count; ++i)
		{
			const cgltf_light& light = data->lights[i];

			writeLight(json_extensions, light);
		}

		append(json_extensions, "]}");
	}

	if (data->variants_count > 0)
	{
		comma(json_extensions);
		append(json_extensions, "\"KHR_materials_variants\":{\"variants\":[");

		for (size_t i = 0; i < data->variants_count; ++i)
		{
			const cgltf_material_variant& variant = data->variants[i];

			comma(json_extensions);
			append(json_extensions, "{\"name\":\"");
			append(json_extensions, variant.name);
			append(json_extensions, "\"}");
		}

		append(json_extensions, "]}");
	}

	append(json, "\"asset\":{");
	append(json, "\"version\":\"2.0\",\"generator\":\"gltfpack ");
	append(json, getVersion());
	append(json, "\"");
	writeExtras(json, data->asset.extras);
	append(json, "}");

	const ExtensionInfo extensions[] = {
	    {"KHR_mesh_quantization", settings.quantize, true},
	    {meshopt_ext, settings.compress, !settings.fallback},
	    {"KHR_texture_transform", (settings.quantize && !settings.tex_float && !json_textures.empty()) || ext_texture_transform, false},
	    {"KHR_materials_pbrSpecularGlossiness", ext_pbr_specular_glossiness, false},
	    {"KHR_materials_clearcoat", ext_clearcoat, false},
	    {"KHR_materials_transmission", ext_transmission, false},
	    {"KHR_materials_ior", ext_ior, false},
	    {"KHR_materials_specular", ext_specular, false},
	    {"KHR_materials_sheen", ext_sheen, false},
	    {"KHR_materials_volume", ext_volume, false},
	    {"KHR_materials_emissive_strength", ext_emissive_strength, false},
	    {"KHR_materials_iridescence", ext_iridescence, false},
	    {"KHR_materials_anisotropy", ext_anisotropy, false},
	    {"KHR_materials_dispersion", ext_dispersion, false},
	    {"KHR_materials_diffuse_transmission", ext_diffuse_transmission, false},
	    {"KHR_materials_unlit", ext_unlit, false},
	    {"KHR_materials_variants", data->variants_count > 0, false},
	    {"KHR_lights_punctual", data->lights_count > 0, false},
	    {"KHR_texture_basisu", (!json_textures.empty() && settings.texture_ktx2) || ext_texture_basisu, true},
	    {"EXT_texture_webp", (!json_textures.empty() && settings.texture_webp) || ext_texture_webp, true},
	    {"EXT_mesh_gpu_instancing", ext_instancing, true},
	};

	for (size_t i = 0; i < data->extensions_required_count; ++i)
	{
		const char* ext = data->extensions_required[i];

		if (!isExtensionSupported(extensions, sizeof(extensions) / sizeof(extensions[0]), ext) && strstr(ext, "_meshopt_compression") == NULL)
			fprintf(stderr, "Warning: required extension %s is not supported and will be skipped\n", ext);
	}

	writeExtensions(json, extensions, sizeof(extensions) / sizeof(extensions[0]));

	// buffers[] array to be inserted by the caller
	size_t bufferspec_pos = json.size();

	std::string json_views;
	finalizeBufferViews(json_views, views, bin, settings.fallback ? &fallback : NULL, fallback_size, meshopt_ext, settings.compresskhr ? (settings.compressmore ? 3 : 2) : 0);

	writeArray(json, "bufferViews", json_views);
	writeArray(json, "accessors", json_accessors);
	writeArray(json, "samplers", json_samplers);
	writeArray(json, "images", json_images);
	writeArray(json, "textures", json_textures);
	writeArray(json, "materials", json_materials);
	writeArray(json, "meshes", json_meshes);
	writeArray(json, "skins", json_skins);
	writeArray(json, "animations", json_animations);
	writeArray(json, "nodes", json_nodes);

	if (!json_roots.empty())
	{
		append(json, ",\"scenes\":[");

		for (size_t i = 0; i < data->scenes_count; ++i)
			writeScene(json, data->scenes[i], json_roots[i], settings);

		append(json, "]");
	}

	writeArray(json, "cameras", json_cameras);

	if (data->scene)
	{
		append(json, ",\"scene\":");
		append(json, size_t(data->scene - data->scenes));
	}

	if (!json_extensions.empty())
	{
		append(json, ",\"extensions\":{");
		append(json, json_extensions);
		append(json, "}");
	}

	if (settings.verbose)
	{
		printMeshStats(meshes, "output");
		printSceneStats(views, meshes, node_offset, mesh_offset, material_offset, json.size(), bin.size());
	}

	if (settings.verbose > 1)
	{
		printAttributeStats(views, BufferView::Kind_Vertex, "vertex");
		printAttributeStats(views, BufferView::Kind_Index, "index");
		printAttributeStats(views, BufferView::Kind_Keyframe, "keyframe");
		printAttributeStats(views, BufferView::Kind_Instance, "instance");

		printImageStats(views, TextureKind_Generic, "generic");
		printImageStats(views, TextureKind_Color, "color");
		printImageStats(views, TextureKind_Normal, "normal");
		printImageStats(views, TextureKind_Attrib, "attrib");
	}

	if (report_path)
	{
		if (!printReport(report_path, views, meshes, node_offset, mesh_offset, texture_offset, material_offset, animations.size(), json.size(), bin.size()))
		{
			fprintf(stderr, "Warning: cannot save report to %s\n", report_path);
		}
	}

	return bufferspec_pos;
}

static void fill_settings(Settings& s, const int* fi, const float* ff)
{
	memset(&s, 0, sizeof(s));
	s.pos_bits = fi[0];
	s.tex_bits = fi[1];
	s.nrm_bits = fi[2];
	s.col_bits = fi[3];
	s.pos_normalized = fi[4] != 0;
	s.pos_float = fi[5] != 0;
	s.tex_float = fi[6] != 0;
	s.nrm_float = fi[7] != 0;
	s.trn_bits = fi[8];
	s.rot_bits = fi[9];
	s.scl_bits = fi[10];
	s.anim_freq = fi[11];
	s.anim_const = fi[12] != 0;
	s.keep_nodes = fi[13] != 0;
	s.keep_materials = fi[14] != 0;
	s.keep_extras = fi[15] != 0;
	s.keep_attributes = fi[16] != 0;
	s.mesh_dedup = fi[17] != 0;
	s.mesh_merge = fi[18] != 0;
	s.mesh_instancing = fi[19] != 0;
	s.mesh_interleaved = fi[20] != 0;
	s.mesh_tangents = fi[21] != 0;
	s.simplify_aggressive = fi[22] != 0;
	s.simplify_lock_borders = fi[23] != 0;
	s.simplify_attributes = fi[24] != 0;
	s.simplify_scaled = fi[25] != 0;
	s.simplify_permissive = fi[26] != 0;
	s.texture_ktx2 = fi[27] != 0;
	s.texture_webp = fi[28] != 0;
	s.texture_embed = fi[29] != 0;
	s.texture_ref = fi[30] != 0;
	s.quantize = fi[31] != 0;
	s.compress = fi[32] != 0;
	s.compressmore = fi[33] != 0;
	s.compresskhr = fi[34] != 0;
	s.fallback = fi[35] != 0;
	s.simplify_ratio = ff[0];
	s.simplify_error = ff[1];
}

extern "C" int gp_process(
    const char* gltf_json, int len, const int* fi, const float* ff,
    char* out_json, int* out_json_len, unsigned char* out_bin, int* out_bin_len,
    unsigned char* out_fb, int* out_fb_len, int* out_fb_size, int* out_bufferspec)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, gltf_json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;
	if (cgltf_load_buffers(&options, data, NULL) != cgltf_result_success)
	{
		cgltf_free(data);
		return -2;
	}

	std::vector<Mesh> meshes;
	std::vector<std::pair<size_t, size_t> > mesh_remap;
	parseMeshesGltf(data, meshes, mesh_remap);
	parseMeshNodesGltf(data, meshes, mesh_remap);
	std::vector<Animation> animations;
	parseAnimationsGltf(data, animations);

	Settings settings;
	fill_settings(settings, fi, ff);

	std::string json, bin, fallback;
	size_t fallback_size = 0;
	size_t bufferspec = process(data, NULL, NULL, NULL, meshes, animations, settings, json, bin, fallback, fallback_size, "EXT_meshopt_compression");

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_bin, bin.data(), bin.size());
	*out_bin_len = (int)bin.size();
	memcpy(out_fb, fallback.data(), fallback.size());
	*out_fb_len = (int)fallback.size();
	*out_fb_size = (int)fallback_size;
	*out_bufferspec = (int)bufferspec;
	cgltf_free(data);
	return 0;
}

extern "C" int gp_process_obj(
    const char* obj_path, const int* fi, const float* ff,
    char* out_json, int* out_json_len, unsigned char* out_bin, int* out_bin_len, unsigned char* out_fb, int* out_fb_len, int* out_fb_size, int* out_bufferspec)
{
	std::vector<Mesh> meshes;
	const char* error = NULL;
	cgltf_data* data = parseObj(obj_path, meshes, &error);
	if (!data)
		return -1;

	std::vector<Animation> animations;
	Settings settings;
	fill_settings(settings, fi, ff);

	std::string json, bin, fallback;
	size_t fallback_size = 0;
	size_t bufferspec = process(data, NULL, NULL, NULL, meshes, animations, settings, json, bin, fallback, fallback_size, "EXT_meshopt_compression");

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_bin, bin.data(), bin.size());
	*out_bin_len = (int)bin.size();
	memcpy(out_fb, fallback.data(), fallback.size());
	*out_fb_len = (int)fallback.size();
	*out_fb_size = (int)fallback_size;
	*out_bufferspec = (int)bufferspec;
	return 0;
}

// Verbatim copy of gltfpack.cpp's static getBufferSpec.
static std::string getBufferSpec(const char* bin_path, size_t bin_size, const char* fallback_path, size_t fallback_size, bool fallback_ref, const char* meshopt_ext)
{
	std::string json;
	append(json, "\"buffers\":[");
	append(json, "{");
	if (bin_path)
	{
		append(json, "\"uri\":\"");
		append(json, bin_path);
		append(json, "\"");
	}
	comma(json);
	append(json, "\"byteLength\":");
	append(json, bin_size);
	append(json, "}");
	if (fallback_ref)
	{
		comma(json);
		append(json, "{");
		if (fallback_path)
		{
			append(json, "\"uri\":\"");
			append(json, fallback_path);
			append(json, "\"");
		}
		comma(json);
		append(json, "\"byteLength\":");
		append(json, fallback_size);
		append(json, ",\"extensions\":{");
		append(json, "\"");
		append(json, meshopt_ext);
		append(json, "\":{");
		append(json, "\"fallback\":true");
		append(json, "}}");
		append(json, "}");
	}
	append(json, "]");
	return json;
}

extern "C" int gp_gltfpack_gltf(
    const char* gltf_json, int len, const int* fi, const float* ff, const char* bin_uri, const char* fallback_uri,
    char* out_json, int* out_json_len, unsigned char* out_bin, int* out_bin_len, unsigned char* out_fb, int* out_fb_len)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, gltf_json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;
	if (cgltf_load_buffers(&options, data, NULL) != cgltf_result_success)
	{
		cgltf_free(data);
		return -2;
	}

	std::vector<Mesh> meshes;
	std::vector<std::pair<size_t, size_t> > mesh_remap;
	parseMeshesGltf(data, meshes, mesh_remap);
	parseMeshNodesGltf(data, meshes, mesh_remap);
	std::vector<Animation> animations;
	parseAnimationsGltf(data, animations);

	Settings settings;
	fill_settings(settings, fi, ff);

	const char* meshopt_ext = settings.compresskhr ? "KHR_meshopt_compression" : "EXT_meshopt_compression";

	std::string json, bin, fallback;
	json += '{';
	size_t fallback_size = 0;
	size_t bufferspec_pos = process(data, NULL, NULL, NULL, meshes, animations, settings, json, bin, fallback, fallback_size, meshopt_ext);
	json += '}';
	cgltf_free(data);

	std::string bufferspec = getBufferSpec(bin_uri, bin.size(), settings.fallback ? fallback_uri : NULL, fallback_size, settings.compress, meshopt_ext);
	json.insert(bufferspec_pos, "," + bufferspec);

	memcpy(out_json, json.data(), json.size());
	*out_json_len = (int)json.size();
	memcpy(out_bin, bin.data(), bin.size());
	*out_bin_len = (int)bin.size();
	memcpy(out_fb, fallback.data(), fallback.size());
	*out_fb_len = (int)fallback.size();
	return 0;
}

extern "C" int gp_gltfpack_glb(const char* gltf_json, int len, const int* fi, const float* ff, const char* fallback_uri, unsigned char* out, int* out_len)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, gltf_json, (cgltf_size)len, &data) != cgltf_result_success)
		return -1;
	if (cgltf_load_buffers(&options, data, NULL) != cgltf_result_success)
	{
		cgltf_free(data);
		return -2;
	}

	std::vector<Mesh> meshes;
	std::vector<std::pair<size_t, size_t> > mesh_remap;
	parseMeshesGltf(data, meshes, mesh_remap);
	parseMeshNodesGltf(data, meshes, mesh_remap);
	std::vector<Animation> animations;
	parseAnimationsGltf(data, animations);

	Settings settings;
	fill_settings(settings, fi, ff);
	settings.texture_embed = true; // GLB always embeds

	const char* meshopt_ext = settings.compresskhr ? "KHR_meshopt_compression" : "EXT_meshopt_compression";

	std::string json, bin, fallback;
	json += '{';
	size_t fallback_size = 0;
	size_t bufferspec_pos = process(data, NULL, NULL, NULL, meshes, animations, settings, json, bin, fallback, fallback_size, meshopt_ext);
	json += '}';
	cgltf_free(data);

	std::string bufferspec = getBufferSpec(NULL, bin.size(), settings.fallback ? fallback_uri : NULL, fallback_size, settings.compress, meshopt_ext);
	json.insert(bufferspec_pos, "," + bufferspec);

	while (json.size() % 4)
		json.push_back(' ');
	while (bin.size() % 4)
		bin.push_back('\0');

	size_t size = 12 + 8 + json.size() + 8 + bin.size();
	unsigned char* p = out;
	uint32_t hdr;
	hdr = 0x46546C67;
	memcpy(p, &hdr, 4);
	p += 4;
	hdr = 2;
	memcpy(p, &hdr, 4);
	p += 4;
	hdr = (uint32_t)size;
	memcpy(p, &hdr, 4);
	p += 4;
	hdr = (uint32_t)json.size();
	memcpy(p, &hdr, 4);
	p += 4;
	hdr = 0x4E4F534A;
	memcpy(p, &hdr, 4);
	p += 4;
	memcpy(p, json.data(), json.size());
	p += json.size();
	hdr = (uint32_t)bin.size();
	memcpy(p, &hdr, 4);
	p += 4;
	hdr = 0x004E4942;
	memcpy(p, &hdr, 4);
	p += 4;
	memcpy(p, bin.data(), bin.size());
	p += bin.size();
	*out_len = (int)(p - out);
	return 0;
}
