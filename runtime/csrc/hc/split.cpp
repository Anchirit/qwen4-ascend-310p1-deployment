#include "kernel_operator.h"
using namespace AscendC;

template<HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vec() { PipeBarrier<PIPE_V>(); }

// Two small kernels around the original NPU mean / epsilon / rsqrt.
// The dependency across launches is a tensor, never a host readback.
#ifdef HC_AFFINE
extern "C" __global__ __aicore__ void hc_affine(GM_ADDR residual, GM_ADDR weight,
                                               GM_ADDR inv, GM_ADDR output) {
#else
extern "C" __global__ __aicore__ void hc_square(GM_ADDR residual, GM_ADDR block,
                           GM_ADDR scales, GM_ADDR output, GM_ADDR squares) {
#endif
    constexpr int N=2048;
#ifdef HC_BATCH
    // Eight cores, 64 pairs of rows. Reuse the same 32 KiB UB region.
    for (int pair=0; pair<64; ++pair) {
        int lane=GetBlockIdx()+pair*8;
#else
    int lane=GetBlockIdx();
#endif
    GlobalTensor<half> R,B,Y;
    GlobalTensor<float> S;
    R.SetGlobalBuffer((__gm__ half*)residual+lane*N);
    Y.SetGlobalBuffer((__gm__ half*)output+lane*N);
#ifdef HC_AFFINE
    B.SetGlobalBuffer((__gm__ half*)weight+(lane%4)*N);
    S.SetGlobalBuffer((__gm__ float*)inv);
#else
    B.SetGlobalBuffer((__gm__ half*)block+(lane/4)*N);
    S.SetGlobalBuffer((__gm__ float*)scales);
    GlobalTensor<float> Q;
    Q.SetGlobalBuffer((__gm__ float*)squares+lane*N);
#endif
    LocalTensor<half> h(TPosition::VECCALC,0,8*N);
    auto f=h.ReinterpretCast<float>();
    auto x=f[N], temp=f[2*N], s=f[3*N];
    DataCopy(s,S[(lane/8)*8],8);
    DataCopy(h,R,N);
    DataCopy(h[N],B,N);
    fence<HardEvent::MTE2_S>();
    float scale=s.GetValue(lane%8);
    fence<HardEvent::MTE2_V>();
    Cast(x,h,RoundMode::CAST_NONE,N);
    Cast(temp,h[N],RoundMode::CAST_NONE,N);
    vec();
#ifdef HC_AFFINE
    Muls(x,x,scale,N);
    Adds(temp,temp,1.0f,N);
    vec();
    Mul(x,x,temp,N); vec();
    Cast(h,x,RoundMode::CAST_NONE,N);
#else
    Muls(temp,temp,scale,N); vec();
    Add(x,x,temp,N); vec();
    Cast(h,x,RoundMode::CAST_NONE,N); vec();
    Cast(x,h,RoundMode::CAST_NONE,N); vec();
    Mul(temp,x,x,N);
#endif
    fence<HardEvent::V_MTE3>();
    DataCopy(Y,h,N);
#ifndef HC_AFFINE
    DataCopy(Q,temp,N);
#endif
#ifdef HC_BATCH
    // Do not let the following MTE2 overwrite pending output DMA.
    PipeBarrier<PIPE_ALL>();
    }
#endif
}
