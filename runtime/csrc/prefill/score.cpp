#include "kernel_operator.h"
using namespace AscendC;
template<HardEvent E> __aicore__ inline void fence83(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vec83(){PipeBarrier<PIPE_V>();}

// Convert 64 coefficients to 64 groups of eight FP32 lanes for repeat broadcast.
__aicore__ inline void broadcast83(LocalTensor<float> row,LocalTensor<float> copy,LocalTensor<float> dst){
    Adds(copy,row,0.f,64,8,UnaryRepeatParams{1,1,8,0}); vec83();
    v4dtrans((__ubuf__ uint32_t*)dst.GetPhyAddr(),
             (__ubuf__ uint32_t*)copy.GetPhyAddr(),64,8,false);
    vec83();
}

// K [8,T,128], beta [16,T], g prefix [16,T], mask [64,64] = 1 below diagonal.
// Outputs S [16,T/64,64,64] FP32, D [16,T,128] FP16.
extern "C" __global__ __aicore__ void score83(GM_ADDR keys,GM_ADDR beta,GM_ADDR prefix,
                                  GM_ADDR mask,GM_ADDR ctrl,GM_ADDR scores,GM_ADDR rhs){
    GlobalTensor<half> K,B,D;
    GlobalTensor<float> G,T,S;
    GlobalTensor<int32_t> C;
    K.SetGlobalBuffer((__gm__ half*)keys);
    B.SetGlobalBuffer((__gm__ half*)beta);
    G.SetGlobalBuffer((__gm__ float*)prefix);
    T.SetGlobalBuffer((__gm__ float*)mask);
    C.SetGlobalBuffer((__gm__ int32_t*)ctrl);
    S.SetGlobalBuffer((__gm__ float*)scores);
    D.SetGlobalBuffer((__gm__ half*)rhs);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    LocalTensor<half> bet(TPosition::VECCALC,256,64);
    LocalTensor<float> bf(TPosition::VECCALC,512,64);
    LocalTensor<float> g(TPosition::VECCALC,768,64);
    LocalTensor<float> ex(TPosition::VECCALC,1024,64);
    LocalTensor<float> copy(TPosition::VECCALC,1280,512);
    LocalTensor<float> vals(TPosition::VECCALC,3328,512);
    LocalTensor<half> k(TPosition::VECCALC,5376,8192);
    LocalTensor<half> halfkb(TPosition::VECCALC,21760,8192);
    LocalTensor<float> kb(TPosition::VECCALC,38144,8192);
    LocalTensor<half> d(TPosition::VECCALC,70912,8192);
    LocalTensor<float> tri(TPosition::VECCALC,87296,4096);
    LocalTensor<float> decay(TPosition::VECCALC,103680,4096);
    LocalTensor<float> acc(TPosition::VECCALC,120064,4096);
    LocalTensor<float> score(TPosition::VECCALC,136448,4096);
    LocalTensor<half> al(TPosition::A1,0,8192);
    LocalTensor<half> bl(TPosition::B1,32768,8192);
    LocalTensor<half> a(TPosition::A2,0,8192);
    LocalTensor<half> b(TPosition::B2,0,8192);
    LocalTensor<float> c(TPosition::CO1,0,4096);
    DataCopy(info,C,8);
    fence83<HardEvent::MTE2_S>();
    int chunks=info.GetValue(0),limit=info.GetValue(1);
    if(chunks<1 || chunks>64 || limit<1 || limit>16*chunks)return;
    DataCopy(tri,T,4096);
    fence83<HardEvent::MTE2_V>();
    for(int job=GetBlockIdx();job<limit;job+=8){
        int ki=(job/(2*chunks))*chunks+job%chunks;
        DataCopy(k,K[ki*8192],8192);
        DataCopy(bet,B[job*64],64);
        DataCopy(g,G[job*64],64);
        fence83<HardEvent::MTE2_V>();
        Cast(bf,bet,RoundMode::CAST_NONE,64);
        Cast(kb,k,RoundMode::CAST_NONE,8192);
        Exp(ex,g,64); vec83();
        broadcast83(bf,copy,vals);
        for(int j=0;j<128;j+=64)
            Mul(kb[j],kb[j],vals,64,64,BinaryRepeatParams{1,1,0,16,16,1});
        vec83();
        Cast(halfkb,kb,RoundMode::CAST_NONE,8192);
        fence83<HardEvent::V_MTE3>();
        // ND to NZ in eight strided bursts for each operand.
        for(int j=0;j<8;j++){
            DataCopy(al[j*1024],halfkb[j*16],DataCopyParams{64,1,7,0});
            DataCopy(bl[j*1024],k[j*16],DataCopyParams{64,1,7,0});
        }
        fence83<HardEvent::MTE3_MTE1>();
        LoadData2DParams ld;
        ld.startIndex=0; ld.repeatTimes=8; ld.srcStride=4; ld.dstGap=0; ld.ifTranspose=false;
        for(int j=0;j<4;j++)LoadData(a[j*2048],al[j*256],ld);
        ld.repeatTimes=32; ld.srcStride=1;
        LoadData(b,bl,ld);
        fence83<HardEvent::MTE1_M>();
        MmadParams mm;
        mm.m=64; mm.n=64; mm.k=128; mm.cmatrixInitVal=true;
        Mmad(c,a,b,mm);
        // W uses the unrounded FP32 product. Only the Cube's left input is half.
        broadcast83(ex,copy,vals);
        for(int j=0;j<128;j+=64)
            Mul(kb[j],kb[j],vals,64,64,BinaryRepeatParams{1,1,0,16,16,1});
        vec83();
        Cast(d,kb,RoundMode::CAST_NONE,8192);
        broadcast83(g,copy,vals);
        Sub(decay,vals,g,64,64,BinaryRepeatParams{1,0,1,8,1,0}); vec83();
        Mul(decay,decay,tri,4096); vec83();
        Exp(decay,decay,4096); vec83();
        Mul(decay,decay,tri,4096); vec83();
        fence83<HardEvent::M_V>();
        DataCopyEnhancedParams enh;
        enh.blockMode=BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(acc,c,DataCopyParams{1,16,0,0},enh); vec83();
        for(int j=0;j<4;j++)
            Adds(score[j*16],acc[j*1024],0.f,16,64,UnaryRepeatParams{1,1,8,2});
        vec83();
        Mul(score,score,decay,4096); vec83();
        Muls(score,score,-1.f,4096); vec83();
        Adds(score,score,0.f,4096);
        fence83<HardEvent::V_MTE3>();
        DataCopy(S[job*4096],score,4096);
        DataCopy(D[job*8192],d,8192);
        PipeBarrier<PIPE_ALL>();
    }
}
