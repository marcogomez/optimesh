// Test-only oracle shim. meshopt_quantizeUnorm and meshopt_quantizeSnorm are
// header-inline in the upstream library, so they have no external symbol to
// link against. These thin wrappers give the differential tests a C symbol to
// call. Not part of the shipped library.
#include "meshoptimizer.h"

extern "C" int meshopt_oracle_quantizeUnorm(float v, int n)
{
	return meshopt_quantizeUnorm(v, n);
}

extern "C" int meshopt_oracle_quantizeSnorm(float v, int n)
{
	return meshopt_quantizeSnorm(v, n);
}
