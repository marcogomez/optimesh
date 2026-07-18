/* Exposes the vendored sdefl compressor for differential testing. The sdefl
   state struct is large (~1 MB), so a single static instance is reused; that
   is equivalent to a fresh zero-initialized struct per call because sdeflate
   resets the bit accumulator and sdefl_flush leaves freq/seq cleared. */
#define SDEFL_IMPLEMENTATION
#include "sdefl.h"

static struct sdefl state;

int tools_sdefl_bound(int len)
{
	return sdefl_bound(len);
}

int tools_sdeflate(void* out, const void* in, int n, int lvl)
{
	return sdeflate(&state, out, in, n, lvl);
}

int tools_zsdeflate(void* out, const void* in, int n, int lvl)
{
	return zsdeflate(&state, out, in, n, lvl);
}
