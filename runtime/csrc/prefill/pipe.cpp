#include "kernel_operator.h"
using namespace AscendC;
constexpr IsResetLoad3dConfig cfg={true,true};
template<HardEvent E> __aicore__ inline void sync53(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
template<bool trans> __aicore__ inline void load53(LocalTensor<half> dst,LocalTensor<half> src,int m,int k){
    LoadData3DParamsV2<half> p;
    p.l1H=m/16; p.l1W=16; p.channelSize=k;
    p.padList[0]=0; p.padList[1]=0; p.padList[2]=0; p.padList[3]=255;
    p.mExtension=m; p.kExtension=k; p.mStartPt=0; p.kStartPt=0;
    p.filterW=p.filterH=p.strideW=p.strideH=p.dilationFilterW=p.dilationFilterH=1;
    p.filterSizeW=p.filterSizeH=false;
    p.enTranspose=trans; p.fMatrixCtrl=0;
    LoadData<half,cfg>(dst,src,p);
}
// 310P3 only. Both kernels share the same two 64 KiB UB and L1 slots.
// ctrl [PV=1 or QK=0, rows per core (1 sim/4 device), ...].
extern "C" __global__ __aicore__ void pipe53(GM_ADDR xx,GM_ADDR kv,GM_ADDR ii,GM_ADDR ctrl,GM_ADDR yy){
    GlobalTensor<half> X,KV,Y;
    GlobalTensor<int32_t> I,Ctl;
    X.SetGlobalBuffer((__gm__ half*)xx); KV.SetGlobalBuffer((__gm__ half*)kv);
    I.SetGlobalBuffer((__gm__ int32_t*)ii); Ctl.SetGlobalBuffer((__gm__ int32_t*)ctrl);
    Y.SetGlobalBuffer((__gm__ half*)yy);
    LocalTensor<int32_t> ids(TPosition::VECCALC,0,520);
    LocalTensor<int32_t> config(TPosition::VECCALC,2112,8);
    LocalTensor<half> tile(TPosition::VECCALC,4096,65536);
    LocalTensor<float> acc(TPosition::VECCALC,135168,4096);
    LocalTensor<half> out(TPosition::VECCALC,151552,2064*16);
    LocalTensor<half> xl(TPosition::A1,0,2064*16);
    LocalTensor<half> kl(TPosition::B1,131072,65536);
    LocalTensor<half> a(TPosition::A2,0,4096);
    LocalTensor<half> b(TPosition::B2,0,32768);
    LocalTensor<float> c(TPosition::CO1,0,4096);
    DataCopy(config,Ctl,8);
    sync53<HardEvent::MTE2_S>();
    bool pv=config.GetValue(0)==1;
    int jobs=config.GetValue(1);
    for(int j=0;j<jobs;j++){
        int row=GetBlockIdx()+j*8;
        DataCopy(ids,I[row*520],520);
        sync53<HardEvent::MTE2_S>();
        int d=pv?2064:256;
        for(int h=0;h<8;h++)
            DataCopy(xl[h*16],X[(row*8+h)*d],DataCopyParams{(uint16_t)(d/16),1,0,15});
        sync53<HardEvent::MTE2_MTE1>();
        if(!pv)load53<false>(a,xl,16,256);
        DataCopyEnhancedParams e;
        e.blockMode=BlockMode::BLOCK_MODE_MATRIX;
        for(int t=0;t<17;t++){
            int width=t==16?16:128;
            int slot=(t&1)*32768;
            auto ev=(t&1)?EVENT_ID1:EVENT_ID0;
            DataCopyParams layout{16,4,0,(uint16_t)(width-4)};
            if(t>=2)WaitFlag<HardEvent::MTE3_MTE2>(ev);
            for(int g=0;g<width/4;g++){
                int id=ids.GetValue(t*32+g);
                DataCopy(tile[slot+g*64],KV[id*1024],layout);
            }
            sync53<HardEvent::MTE2_MTE3>();
            if(t>=2)WaitFlag<HardEvent::MTE1_MTE3>(ev);
            DataCopy(kl[slot],tile[slot],width*256);
            if(t<15)SetFlag<HardEvent::MTE3_MTE2>(ev);
            sync53<HardEvent::MTE3_MTE1>();
            if(t)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if(pv){
                load53<false>(a,xl[t*2048],16,width);
                load53<true>(b,kl[slot],width,256);
            }else{
                LoadData2DParams ld;
                ld.startIndex=0;ld.repeatTimes=width;ld.srcStride=1;ld.dstGap=0;ld.ifTranspose=false;
                LoadData(b,kl[slot],ld);
            }
            if(t<15)SetFlag<HardEvent::MTE1_MTE3>(ev);
            sync53<HardEvent::MTE1_M>();
            if(!pv && t)WaitFlag<HardEvent::V_M>(EVENT_ID0);
            MmadParams mm;
            mm.m=16;mm.n=pv?256:width;mm.k=pv?width:256;mm.cmatrixInitVal=!pv||t==0;
            Mmad(c,a,b,mm);
            if(t<16)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if(!pv){
                sync53<HardEvent::M_V>();
                DataCopy(acc,c,DataCopyParams{(uint16_t)(width/16),1,0,0},e);
                PipeBarrier<PIPE_V>();
                if(t<16)SetFlag<HardEvent::V_M>(EVENT_ID0);
                Cast(out[t*2048],acc,RoundMode::CAST_NONE,width*16);
                PipeBarrier<PIPE_V>();
            }
        }
        if(pv){
            sync53<HardEvent::M_V>();
            DataCopy(acc,c,DataCopyParams{16,1,0,0},e);
            PipeBarrier<PIPE_V>();
            Cast(out,acc,RoundMode::CAST_NONE,4096);
        }
        sync53<HardEvent::V_MTE3>();
        int w=pv?256:2064;
        for(int h=0;h<8;h++)DataCopy(Y[(row*8+h)*w],out[h*16],DataCopyParams{(uint16_t)(w/16),1,15,0});
        PipeBarrier<PIPE_ALL>();
    }
}
