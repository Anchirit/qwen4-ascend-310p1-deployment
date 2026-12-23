#include "kernel_operator.h"
using namespace AscendC;

// 310P3 (dav-m200). Strictly lower FP32 input, 64 x 64.
// The caller still adds I. Each coupled core owns complete matrices.
template<HardEvent E> __aicore__ inline void fence54(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vec54(){ PipeBarrier<PIPE_V>(); }

extern "C" __global__ __aicore__ void wy54(GM_ADDR input, GM_ADDR ctrl, GM_ADDR output){
    GlobalTensor<float> X,Y;
    GlobalTensor<int32_t> C;
    X.SetGlobalBuffer((__gm__ float*)input);
    Y.SetGlobalBuffer((__gm__ float*)output);
    C.SetGlobalBuffer((__gm__ int32_t*)ctrl);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    // Four independent matrices per core. Stripe products by row to share
    // each serial FP32 accumulation instruction across all four matrices.
    constexpr int B=4;
    LocalTensor<float> mat(TPosition::VECCALC,256,4096*B);
    LocalTensor<float> copies(TPosition::VECCALC,65792,512);
    LocalTensor<float> scalars(TPosition::VECCALC,67840,512);
    LocalTensor<float> prod(TPosition::VECCALC,69888,4096*B);
    DataCopy(info,C,8);
    fence54<HardEvent::MTE2_S>();
    int count=info.GetValue(0);
    for(int block=GetBlockIdx()*B;block<count;block+=8*B){
        DataCopy(mat,X[block*4096],4096*B);
        fence54<HardEvent::MTE2_V>();
        for(int i=1;i<64;i++){
            for(int b=0;b<B;b++){
                auto row=mat[b*4096+i*64];
                Adds(copies,row,0.0f,64,8,UnaryRepeatParams{1,1,8,0});
                vec54();
                v4dtrans((__ubuf__ uint32_t*)scalars.GetPhyAddr(),
                         (__ubuf__ uint32_t*)copies.GetPhyAddr(),64,8,false);
                vec54();
                Mul(prod[b*64],mat[b*4096],scalars,64,(uint8_t)i,BinaryRepeatParams{1,1,0,8*B,8,1});
                vec54();
            }
            int lanes=i<=8 || i>32 ? 1 : (i<=16 ? 4 : 2);
            int stop=i/lanes*lanes;
            for(int j=lanes;j<stop;j+=lanes){
                Add(prod,prod,prod[j*64*B],lanes*64*B);
                vec54();
            }
            for(int j=1;j<lanes;j++){
                Add(prod,prod,prod[j*64*B],64*B);
                vec54();
            }
            for(int j=stop;j<i;j++){
                Add(prod,prod,prod[j*64*B],64*B);
                vec54();
            }
            for(int b=0;b<B;b++){
                auto row=mat[b*4096+i*64];
                Add(row,row,prod[b*64],64);
            }
            vec54();
        }
        fence54<HardEvent::V_MTE3>();
        DataCopy(Y[block*4096],mat,4096*B);
        PipeBarrier<PIPE_ALL>();
    }
}
