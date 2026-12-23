#include "kernel_operator.h"

using namespace AscendC;

template<HardEvent Event>
__aicore__ inline void sync_pipe() {
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// Input token layout is [2 heads, 256 FP16 channels].
// Output page layout is [32 channel blocks, 64 tokens, 16 channels].
extern "C" __global__ __aicore__ void qsa_pack_kv64(
    GM_ADDR keys, GM_ADDR values, GM_ADDR indices, GM_ADDR packed_keys,
    GM_ADDR packed_values, GM_ADDR config) {
    constexpr int page_size = 64;
    constexpr int heads_dim = 512;
    constexpr int align_elements = 16;
    constexpr int page_elements = page_size * heads_dim;

    GlobalTensor<half> input_k, input_v, output_k, output_v;
    GlobalTensor<int32_t> selected, page_count;
    input_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keys));
    input_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values));
    output_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(packed_keys));
    output_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(packed_values));
    selected.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    page_count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(config));

    LocalTensor<half> key_page(TPosition::VECCALC, 0, page_elements);
    LocalTensor<half> value_page(TPosition::VECCALC, page_elements * sizeof(half), page_elements);
    LocalTensor<int32_t> ids(TPosition::VECCALC, 2 * page_elements * sizeof(half), page_size);
    LocalTensor<int32_t> cfg(TPosition::VECCALC, 2 * page_elements * sizeof(half) + page_size * sizeof(int32_t), 8);
    DataCopy(cfg, page_count, 8);
    sync_pipe<HardEvent::MTE2_S>();
    const int pages = cfg.GetValue(0);

    const DataCopyParams gather_to_nz{heads_dim / align_elements, 1, 0, page_size - 1};
    for (int page = GetBlockIdx(); page < pages; page += GetBlockNum()) {
        DataCopy(ids, selected[page * page_size], page_size);
        sync_pipe<HardEvent::MTE2_S>();
        for (int token = 0; token < page_size; ++token) {
            const int src = ids.GetValue(token) * heads_dim;
            const int dst = token * align_elements;
            DataCopy(key_page[dst], input_k[src], gather_to_nz);
            DataCopy(value_page[dst], input_v[src], gather_to_nz);
        }
        sync_pipe<HardEvent::MTE2_MTE3>();
        DataCopy(output_k[page * page_elements], key_page, page_elements);
        DataCopy(output_v[page * page_elements], value_page, page_elements);
        sync_pipe<HardEvent::MTE3_MTE2>();
    }
}
