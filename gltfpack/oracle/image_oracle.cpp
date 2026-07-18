// C-callable wrappers around gltfpack's image inspection. Including image.cpp
// brings its helpers into scope; getExtension/readFile/getFullPath link from
// gltfpack_oracle and cgltf_* from cgltf_oracle.

#include "gltfpack.h"

#include "image.cpp"

#include <string.h>

extern "C" int gp_has_alpha(const char* data, int len, const char* mime)
{
	return hasAlpha(std::string(data, len), mime) ? 1 : 0;
}

extern "C" int gp_get_dimensions(const char* data, int len, const char* mime, int* w, int* h)
{
	int width = 0, height = 0;
	bool ok = getDimensions(std::string(data, len), mime, width, height);
	*w = width;
	*h = height;
	return ok ? 1 : 0;
}

extern "C" void gp_adjust_dimensions(int w, int h, float scale, int limit, int pow2, int* ow, int* oh)
{
	int width = w, height = h;
	adjustDimensions(width, height, scale, limit, pow2 != 0);
	*ow = width;
	*oh = height;
}

extern "C" int gp_mime_extension(const char* mime, char* out)
{
	const char* ext = mimeExtension(mime);
	strcpy(out, ext);
	return (int)strlen(ext);
}

extern "C" int gp_read_image(const char* json_in, int len, int image_index, const char* input_path, unsigned char* out_data, int* out_data_len, char* out_mime)
{
	cgltf_options options;
	memset(&options, 0, sizeof(options));
	cgltf_data* data = NULL;
	if (cgltf_parse(&options, json_in, (cgltf_size)len, &data) != cgltf_result_success)
		return -2;

	std::string img_data, mime;
	bool ok = readImage(data->images[image_index], (input_path && input_path[0]) ? input_path : NULL, img_data, mime);
	if (ok)
	{
		memcpy(out_data, img_data.data(), img_data.size());
		*out_data_len = (int)img_data.size();
		strcpy(out_mime, mime.c_str());
	}
	cgltf_free(data);
	return ok ? 1 : 0;
}
