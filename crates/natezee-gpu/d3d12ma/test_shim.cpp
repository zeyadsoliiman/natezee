// Test support for `natezee_gpu::texheap`'s tests, which run with no device: heaps built on the
// allocator's virtual blocks (the same metadata as a real heap's). Compiled only with the crate's
// `test-shim` feature, which the crate's own dev-dependency turns on for its tests; no build of
// the layer holds this file.

#include "D3D12MemAlloc.h"

#include <vector>

// For the tests of `natezee_gpu::texheap`, with no device: a virtual block (the allocator's same
// metadata as a heap's) cut into `pieces` pieces of `piece` bytes of which every other one is given
// back. Half of it is free, and no free range is larger than one piece: a heap as a long session
// leaves it.
extern "C" D3D12MA::VirtualBlock* natezee_d3d12ma_test_heap(UINT32 pieces, UINT64 piece) {
    D3D12MA::VIRTUAL_BLOCK_DESC desc = {};
    desc.Size = pieces * piece;
    D3D12MA::VirtualBlock* heap = nullptr;
    if (FAILED(D3D12MA::CreateVirtualBlock(&desc, &heap))) return nullptr;
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = piece;
    one.Alignment = piece;
    std::vector<D3D12MA::VirtualAllocation> taken(pieces);
    for (UINT32 i = 0; i < pieces; ++i) heap->Allocate(&one, &taken[i], nullptr);
    for (UINT32 i = 0; i < pieces; i += 2) heap->FreeAllocation(taken[i]);
    return heap;
}

// Asks the test's heap `rounds` times for `bytes` on `align` and gives each piece back; how many
// of the requests it refused.
extern "C" UINT32 natezee_d3d12ma_test_ask(D3D12MA::VirtualBlock* heap, UINT64 bytes, UINT64 align, UINT32 rounds) {
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = bytes;
    one.Alignment = align;
    UINT32 refused = 0;
    for (UINT32 i = 0; i < rounds; ++i) {
        D3D12MA::VirtualAllocation taken = {};
        if (FAILED(heap->Allocate(&one, &taken, nullptr))) ++refused;
        else heap->FreeAllocation(taken);
    }
    return refused;
}

// A virtual block filled end to end with `count` pieces of `sizes` bytes, in that order, of which
// those with their bit set in `holes` are given back: a heap with free ranges of chosen sizes at
// chosen offsets and no free end.
extern "C" D3D12MA::VirtualBlock* natezee_d3d12ma_test_heap_of(const UINT64* sizes, UINT32 count, UINT32 holes) {
    D3D12MA::VIRTUAL_BLOCK_DESC desc = {};
    for (UINT32 i = 0; i < count; ++i) desc.Size += sizes[i];
    D3D12MA::VirtualBlock* heap = nullptr;
    if (FAILED(D3D12MA::CreateVirtualBlock(&desc, &heap))) return nullptr;
    std::vector<D3D12MA::VirtualAllocation> taken(count);
    for (UINT32 i = 0; i < count; ++i) {
        D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
        one.Size = sizes[i];
        one.Alignment = 1;
        heap->Allocate(&one, &taken[i], nullptr);
    }
    for (UINT32 i = 0; i < count; ++i) {
        if (holes >> i & 1) heap->FreeAllocation(taken[i]);
    }
    return heap;
}

// Asks the test's heap once for `bytes` on `align` with the allocator's strategy `flags` and gives
// the piece back: the offset it was placed at, or `UINT64_MAX` if the heap refused.
extern "C" UINT64 natezee_d3d12ma_test_place(D3D12MA::VirtualBlock* heap, UINT64 bytes, UINT64 align, UINT32 flags) {
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = bytes;
    one.Alignment = align;
    one.Flags = (D3D12MA::VIRTUAL_ALLOCATION_FLAGS)flags;
    D3D12MA::VirtualAllocation taken = {};
    UINT64 offset = UINT64_MAX;
    if (FAILED(heap->Allocate(&one, &taken, &offset))) return UINT64_MAX;
    heap->FreeAllocation(taken);
    return offset;
}

extern "C" void natezee_d3d12ma_test_heap_free(D3D12MA::VirtualBlock* heap) {
    heap->Clear();
    heap->Release();
}
