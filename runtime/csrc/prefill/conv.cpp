#include "kernel_operator.h"
using namespace AscendC;

// dav-m200. Each of eight cores owns two channel stripes. No shared writes.
// GM X = [n+9,8192], W = [4,8192] FP32, Y = [n,8192]. No state writes.
template<HardEvent E> __aicore__ inline void sync66(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void v66(){PipeBarrier<PIPE_V>();}

extern "C" __global__ __aicore__ void conv66(GM_ADDR seq, GM_ADDR weights, GM_ADDR control, GM_ADDR out){
    constexpr int C=8192, S=512, B=8, N=B*S;
    GlobalTensor<half> X,Y;
    GlobalTensor<float> W;
    GlobalTensor<int32_t> I;
    X.SetGlobalBuffer((__gm__ half*)seq);
    W.SetGlobalBuffer((__gm__ float*)weights);
    I.SetGlobalBuffer((__gm__ int32_t*)control);
    Y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    LocalTensor<float> raw(TPosition::VECCALC,256,4*S);
    LocalTensor<float> w(TPosition::VECCALC,8448,4*N);
    LocalTensor<half> x(TPosition::VECCALC,73984,(B+9)*S);
    LocalTensor<float> p(TPosition::VECCALC,91392,4*N);
    LocalTensor<half> y(TPosition::VECCALC,156928,N);
    DataCopy(info,I,8);
    sync66<HardEvent::MTE2_S>();
    int n=info.GetValue(0);
    int order=info.GetValue(1);
    if(n<=0 || n>4096 || n%B!=0 || order<0 || order>2)return;
    for(int col=GetBlockIdx()*S;col<C;col+=8*S){
        DataCopy(raw,W[col],DataCopyParams{4,S/8,(C-S)/8,0});
        sync66<HardEvent::MTE2_V>();
        for(int t=0;t<4;t++){
            for(int z=0;z<S;z+=64){
                Adds(w[t*N+z],raw[t*S+z],0.f,64,B,UnaryRepeatParams{1,1,S/8,0});
            }
        }
        v66();
        for(int row=0;row<n;row+=B){
            DataCopy(x,X[row*C+col],DataCopyParams{B+9,S/16,(C-S)/16,0});
            sync66<HardEvent::MTE2_V>();
            for(int t=0;t<4;t++){
                Cast(p[t*N],x[t*3*S],RoundMode::CAST_NONE,N);
            }
            v66();
            Mul(p,p,w,4*N);
            v66();
            if(order==0){
                Add(p,p,p[N],N); v66();
                Add(p,p,p[2*N],N); v66();
                Add(p,p,p[3*N],N);
            }else if(order==1){
                Add(p,p,p[N],N);
                Add(p[2*N],p[2*N],p[3*N],N); v66();
                Add(p,p,p[2*N],N);
            }else{
                Add(p,p,p[2*N],2*N); v66();
                Add(p,p,p[N],N);
            }
            v66();
            Cast(y,p,RoundMode::CAST_NONE,N);
            sync66<HardEvent::V_MTE3>();
            DataCopy(Y[row*C+col],y,DataCopyParams{B,S/16,0,(C-S)/16});
            PipeBarrier<PIPE_ALL>();
        }
    }
}
