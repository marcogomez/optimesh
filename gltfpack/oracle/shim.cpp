// C-callable wrappers around the vendored gltfpack functions, so the Rust
// differential tests can drive the real upstream code.

#include "gltfpack.h"

#include <cstring>
#include <string>

extern "C" size_t gp_oracle_append_float(float v, char* out)
{
	std::string s;
	append(s, v);
	memcpy(out, s.data(), s.size());
	return s.size();
}

extern "C" size_t gp_oracle_append_json(const char* data, char* out)
{
	std::string s;
	appendJson(s, data);
	memcpy(out, s.data(), s.size());
	return s.size();
}

extern "C" size_t gp_oracle_full_path(const char* path, const char* base, char* out)
{
	std::string s = getFullPath(path, base);
	memcpy(out, s.data(), s.size());
	return s.size();
}

extern "C" size_t gp_oracle_file_name(const char* path, char* out)
{
	std::string s = getFileName(path);
	memcpy(out, s.data(), s.size());
	return s.size();
}

extern "C" size_t gp_oracle_extension(const char* path, char* out)
{
	std::string s = getExtension(path);
	memcpy(out, s.data(), s.size());
	return s.size();
}
