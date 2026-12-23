#include "kernel_operator.h"
using namespace AscendC;

template<HardEvent E> __aicore__ inline void syncPipe() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vec() { PipeBarrier<PIPE_V>(); }

// Two tokens, four independent groups per token. Split the output by
// 512-column tiles. All four gate lanes for one tile live in the same UB.
extern "C" __global__ __aicore__ void hc_gate(GM_ADDR x, GM_ADDR gate, GM_ADDR out) {
    constexpr int W=512, N=4*W;
#ifdef HC_BATCH
    // Eight cores, 64 pairs of rows. Reuse the same 32 KiB UB region.
    for (int pair=0; pair<64; ++pair) {
        int tile=GetBlockIdx()+pair*8;
#else
    int tile=GetBlockIdx();
#endif
    int first=(tile/4)*8192+(tile%4)*W;
    GlobalTensor<half> X,G,Y;
    X.SetGlobalBuffer((__gm__ half*)x+first);
    G.SetGlobalBuffer((__gm__ half*)gate+first);
    Y.SetGlobalBuffer((__gm__ half*)out+tile*W);
    LocalTensor<half> h(TPosition::VECCALC, 0, 4*N*2);
    auto f=h.ReinterpretCast<float>();
    auto v=f[N], a=f[2*N], b=f[3*N];
    for(int i=0;i<4;i++) {
        DataCopy(h[i*W],G[i*2048],W);
        DataCopy(h[N+i*W],X[i*2048],W);
    }
    syncPipe<HardEvent::MTE2_V>();
    Cast(v,h,RoundMode::CAST_NONE,N);
    Cast(a,h[N],RoundMode::CAST_NONE,N);
    Duplicate(b,1.0f,N);
    vec();
    Muls(v,v,-1.0f,N); vec();
    Exp(v,v,N); vec();
    Adds(v,v,1.0f,N); vec();
    Div(v,b,v,N); vec();
    Mul(a,a,v,N); vec();
    Add(a,a,a[W],W); vec();
    Add(a,a,a[2*W],W); vec();
    Add(a,a,a[3*W],W); vec();
    Muls(a,a,0.25f,W); vec();
    Cast(h,a,RoundMode::CAST_NONE,W);
    syncPipe<HardEvent::V_MTE3>();
    DataCopy(Y,h,W);
#ifdef HC_BATCH
    // Do not let the following MTE2 overwrite pending output DMA.
    PipeBarrier<PIPE_ALL>();
    }
#endif
}
