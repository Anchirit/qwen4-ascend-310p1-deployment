#include "kernel_operator.h"
using namespace AscendC;

// 310P3 dav-m200: paired DMA slots, one Vector workspace, FP32 gate arithmetic.
template<HardEvent E> __aicore__ inline void edge80(){
    SetFlag<E>(EVENT_ID2);
    WaitFlag<E>(EVENT_ID2);
}
__aicore__ inline void v80(){PipeBarrier<PIPE_V>();}

__aicore__ inline void gate80(GM_ADDR inp,GM_ADDR other,GM_ADDR output,int n){
    constexpr int W=2048,N=4*W;
    GlobalTensor<half> X,G,Y;
    X.SetGlobalBuffer((__gm__ half*)inp);
    G.SetGlobalBuffer((__gm__ half*)other);
    Y.SetGlobalBuffer((__gm__ half*)output);
    LocalTensor<half> raw(TPosition::VECCALC,256,4*N);
    LocalTensor<half> dst(TPosition::VECCALC,65792,2*W);
    LocalTensor<float> a(TPosition::VECCALC,73984,N);
    LocalTensor<float> v(TPosition::VECCALC,106752,N);
    LocalTensor<float> ones(TPosition::VECCALC,139520,N);
    Duplicate(ones,1.f,N);
    for(int i=0;i<n/8;i++){
        int row=8*i+GetBlockIdx();
        auto ev=(i&1)?EVENT_ID1:EVENT_ID0;
        auto src=raw[(i&1)*2*N];
        auto y=dst[(i&1)*W];
        if(i>=2)WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(src,G[row*N],N);
        DataCopy(src[N],X[row*N],N);
        edge80<HardEvent::MTE2_V>();
        Cast(v,src,RoundMode::CAST_NONE,N);
        Cast(a,src[N],RoundMode::CAST_NONE,N);
        if(i+2<n/8)SetFlag<HardEvent::V_MTE2>(ev);
        v80();
        Muls(v,v,-1.f,N); v80();
        Exp(v,v,N); v80();
        Adds(v,v,1.f,N); v80();
        Div(v,ones,v,N); v80();
        Mul(a,a,v,N); v80();
        Add(a,a,a[W],W); v80();
        Add(a,a,a[2*W],W); v80();
        Add(a,a,a[3*W],W); v80();
        Muls(a,a,.25f,W); v80();
        if(i>=2)WaitFlag<HardEvent::MTE3_V>(ev);
        Cast(y,a,RoundMode::CAST_NONE,W);
        edge80<HardEvent::V_MTE3>();
        DataCopy(Y[row*W],y,W);
        if(i+2<n/8)SetFlag<HardEvent::MTE3_V>(ev);
        v80();
    }
}

// A core always owns the same HC stream. Keep gamma+1 resident for all rows.
// Do not replace torch mean / eps / rsqrt: these have their own rounding.
template<bool Affine>
__aicore__ inline void norm80(GM_ADDR inp,GM_ADDR other,GM_ADDR scale,GM_ADDR output,GM_ADDR squares,int n){
    constexpr int W=2048;
    GlobalTensor<half> X,B,Y;
    GlobalTensor<float> S,Q;
    X.SetGlobalBuffer((__gm__ half*)inp);
    B.SetGlobalBuffer((__gm__ half*)other);
    S.SetGlobalBuffer((__gm__ float*)scale);
    Y.SetGlobalBuffer((__gm__ half*)output);
    Q.SetGlobalBuffer((__gm__ float*)squares);
    LocalTensor<float> s(TPosition::VECCALC,256,16384);
    LocalTensor<half> raw(TPosition::VECCALC,65792,4*W);
    LocalTensor<half> dst(TPosition::VECCALC,82176,2*W);
    LocalTensor<float> q(TPosition::VECCALC,90368,2*W);
    LocalTensor<float> a(TPosition::VECCALC,106752,W);
    LocalTensor<float> b(TPosition::VECCALC,114944,W);
    DataCopy(s,S,4*n);
    edge80<HardEvent::MTE2_S>();
    if constexpr(Affine){
        DataCopy(raw[W],B[(GetBlockIdx()%4)*W],W);
        edge80<HardEvent::MTE2_V>();
        Cast(b,raw[W],RoundMode::CAST_NONE,W); v80();
        Adds(b,b,1.f,W); v80();
    }
    for(int i=0;i<n/2;i++){
        int lane=8*i+GetBlockIdx();
        float z=s.GetValue(lane);
        auto ev=(i&1)?EVENT_ID1:EVENT_ID0;
        auto src=raw[(i&1)*2*W];
        auto y=dst[(i&1)*W];
        auto t=q[(i&1)*W];
        if(i>=2)WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(src,X[lane*W],W);
        if constexpr(!Affine)DataCopy(src[W],B[(lane/4)*W],W);
        edge80<HardEvent::MTE2_V>();
        Cast(a,src,RoundMode::CAST_NONE,W);
        if constexpr(!Affine)Cast(b,src[W],RoundMode::CAST_NONE,W);
        if(i+2<n/2)SetFlag<HardEvent::V_MTE2>(ev);
        v80();
        if constexpr(Affine){
            Muls(a,a,z,W); v80();
            Mul(a,a,b,W); v80();
        }else{
            Muls(b,b,z,W); v80();
            Add(a,a,b,W); v80();
        }
        if(i>=2)WaitFlag<HardEvent::MTE3_V>(ev);
        Cast(y,a,RoundMode::CAST_NONE,W);
        if constexpr(!Affine){
            v80(); Cast(a,y,RoundMode::CAST_NONE,W); v80();
            Mul(t,a,a,W);
        }
        edge80<HardEvent::V_MTE3>();
        DataCopy(Y[lane*W],y,W);
        if constexpr(!Affine)DataCopy(Q[lane*W],t,W);
        if(i+2<n/2)SetFlag<HardEvent::MTE3_V>(ev);
        v80();
    }
}

extern "C" __global__ __aicore__ void row80(GM_ADDR x,GM_ADDR b,GM_ADDR s,GM_ADDR control,GM_ADDR y,GM_ADDR q){
    GlobalTensor<int32_t> I;
    I.SetGlobalBuffer((__gm__ int32_t*)control);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    DataCopy(info,I,8);
    edge80<HardEvent::MTE2_S>();
    int n=info.GetValue(0),mode=info.GetValue(1);
    if(n<8 || n>4096 || n%8!=0 || GetBlockIdx()>=8)return;
    if(mode==0)gate80(x,b,y,n);
    if(mode==1)norm80<false>(x,b,s,y,q,n);
    if(mode==2)norm80<true>(x,b,s,y,q,n);
    PipeBarrier<PIPE_ALL>();
}
