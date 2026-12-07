#include <metal_stdlib>
using namespace metal;

// The recorded 6ac9… lighting kernel (night/hand), stub body: a [32, 1]
// threadgroup, the unrolled transcription (8 loop regions, 2834 fma, 56
// texture samples) to come in M5. Its root signature also has the
// static-sampler table at TLAB@56, which this stub does not read yet. See
// `tile0c8b.metal` for the ABI.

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

kernel void light_6ac9(device const ResDesc *res [[buffer(0)]],
                       device const uint *smp [[buffer(1)]],
                       constant Tlab &tlab [[buffer(2)]],
                       uint3 tpg [[thread_position_in_grid]],
                       uint3 tptg [[thread_position_in_threadgroup]]) {
    // The grid is whole threadgroups, so this is the threadgroup's index.
    uint3 tgid = tpg - tptg;
    uint w = tlab.words[4];
    uint i = tptg.x;
    uint fmt = tlab.srv0[w >> 5];
    tlab.uav0[i] = w ^ (fmt + tgid.x * 777u + tgid.y * 31u);
}