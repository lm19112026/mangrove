#include <metal_stdlib>
using namespace metal;

// The recorded 0c8b… tile kernel (night/hand), stub body: the real
// arguments and bindings, a trivial integer body, until the converter's
// AIR is transcribed statement for statement (M3). tests/hand.rs compares
// it against the converter's .metallib on the recorded input, and a
// mismatch is what the stub is expected to show until then.
//
// The ABI is the converter's: buffer(0) the resource descriptor heap
// (24-byte entries: a device pointer, two metadata words, a byte size),
// buffer(1) the sampler descriptor heap (unused by this program),
// buffer(2) the root signature's top-level argument buffer — the 32-byte
// constant block (its word 4 is the descriptor-heap base the kernel
// indexes with (w + 96) >> 5, (w + 32) >> 5 and w >> 5) and then the SRV,
// SRV and UAV references the root signature puts at 32, 40 and 48.

struct Tlab {
    uint words[8]; // the root signature's 32-byte constant block
    device uint *srv0; // TLAB@32: the format words (SRV, space 1)
    device uint *srv1; // TLAB@40: SRV, space 2
    device uint *uav0; // TLAB@48: UAV, space 2
};

struct ResDesc {
    device uint *ptr; // the descriptor's buffer
    uint meta0;
    uint meta1;
    ulong size; // bytes; the kernel gates its loads on size > 19
};

kernel void tile_0c8b(device const ResDesc *res [[buffer(0)]],
                      device const uint *smp [[buffer(1)]],
                      constant Tlab &tlab [[buffer(2)]],
                      uint3 tpg [[thread_position_in_grid]],
                      uint3 tptg [[thread_position_in_threadgroup]]) {
    // The grid is whole threadgroups, so this is the threadgroup's index.
    uint3 tgid = tpg - tptg;
    uint w = tlab.words[4];
    uint i = tptg.y * 16u + tptg.x;
    uint fmt = tlab.srv0[w >> 5];
    tlab.uav0[i] = w ^ (fmt + tgid.x * 777u + tgid.y * 31u);
}