#include "kernel_operator.h"
using namespace AscendC;
constexpr IsResetLoad3dConfig cfg={true,true};
template<HardEvent E> __aicore__ inline void sync49(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
template<bool trans> __aicore__ inline void load49(LocalTensor<half> dst,LocalTensor<half> src,int m,int k){
    LoadData3DParamsV2<half> p;
    p.l1H=m/16; p.l1W=16; p.channelSize=k;
    p.padList[0]=0; p.padList[1]=0; p.padList[2]=0; p.padList[3]=255;
    p.mExtension=m; p.kExtension=k; p.mStartPt=0; p.kStartPt=0;
    p.filterW=p.filterH=p.strideW=p.strideH=p.dilationFilterW=p.dilationFilterH=1;
    p.filterSizeW=p.filterSizeH=false;
    p.enTranspose=trans; p.fMatrixCtrl=0;
    LoadData<half,cfg>(dst,src,p);
}
// P [32,8,2064], V [groups,16,4,16], IDs [32,520], Y [32,8,256].
// Slots 2048..2050 come from one group, with zero probability on masked lanes.
extern "C" __global__ __aicore__ void pv49(GM_ADDR pp,GM_ADDR vv,GM_ADDR ii,GM_ADDR yy){
    GlobalTensor<half> P,V,Y;
    GlobalTensor<int32_t> I;
    P.SetGlobalBuffer((__gm__ half*)pp); V.SetGlobalBuffer((__gm__ half*)vv);
    I.SetGlobalBuffer((__gm__ int32_t*)ii); Y.SetGlobalBuffer((__gm__ half*)yy);
    LocalTensor<int32_t> ids(TPosition::VECCALC,0,520);
    LocalTensor<half> tile(TPosition::VECCALC,4096,32768);
    LocalTensor<float> acc(TPosition::VECCALC,73728,4096);
    LocalTensor<half> result(TPosition::VECCALC,90112,4096);
    LocalTensor<half> pl(TPosition::A1,0,2064*16);
    LocalTensor<half> vl(TPosition::B1,131072,32768);
    LocalTensor<half> a(TPosition::A2,0,2048);
    LocalTensor<half> b(TPosition::B2,0,32768);
    LocalTensor<float> c(TPosition::CO1,0,4096);
    for(int row=GetBlockIdx();row<32;row+=8){
        DataCopy(ids,I[row*520],520);
        sync49<HardEvent::MTE2_S>();
        for(int h=0;h<8;h++){
            DataCopy(pl[h*16],P[(row*8+h)*2064],DataCopyParams{129,1,0,15});
        }
        for(int t=0;t<17;t++){
            int width=t==16?16:128;
            DataCopyParams layout{16,4,0,(uint16_t)(width-4)};
            for(int g=0;g<width/4;g++){
                int id=ids.GetValue(t*32+g);
                DataCopy(tile[g*64],V[id*1024],layout);
            }
            sync49<HardEvent::MTE2_MTE3>();
            DataCopy(vl,tile,width*256);
            sync49<HardEvent::MTE3_MTE1>();
            load49<false>(a,pl[t*2048],16,width);
            load49<true>(b,vl,width,256);
            sync49<HardEvent::MTE1_M>();
            MmadParams mm;
            mm.m=16; mm.n=256; mm.k=width; mm.cmatrixInitVal=t==0;
            Mmad(c,a,b,mm);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyEnhancedParams e;
        e.blockMode=BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(acc,c,DataCopyParams{16,1,0,0},e);
        PipeBarrier<PIPE_V>();
        Cast(result,acc,RoundMode::CAST_NONE,4096);
        sync49<HardEvent::V_MTE3>();
        for(int h=0;h<8;h++)
            DataCopy(Y[(row*8+h)*256],result[h*16],DataCopyParams{16,1,15,0});
        PipeBarrier<PIPE_ALL>();
    }
}
