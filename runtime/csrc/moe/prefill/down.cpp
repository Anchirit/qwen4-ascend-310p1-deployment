// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// Modified for 310P TP2 prefill. CANN Open Software License Agreement Version 2.0, see LICENSE.
// 310P3 TP2, 256 experts, W8A8 down [M,256] x NZ [256,2048,256].
// The unmodified CANN helpers consume a private, constant tiling record.
#include "kernel_operator.h"
struct QuantMatmulDequantTilingData {
    uint32_t coreNum=8,MCoreNum=8,NCoreNum=1,M=32768,K=256,N=2048,E=256;
    uint32_t Mb=64,Nb=256,Kb=128,fracN=128,fracK=8,weightBlockN1=0;
    uint32_t perCoreIters=0,remainderIters=0,nBlockSize=1,ubKMask=0,flags=5;
    uint32_t originKAligned32=256,kPasses=2,wChunkKPasses=2,phaseXChunk=256;
};
#include "quant_grouped_matmul_dequant_kernel.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void down98(GM_ADDR x,GM_ADDR w,GM_ADDR scales,GM_ADDR groups,GM_ADDR y) {
    TPipe pipe;
    QuantMatmulDequantTilingData t;
    QuantGroupedMatmulDequant<true,false,false,false,false,false> down;
    down.Init(x,w,scales,groups,nullptr,nullptr,nullptr,nullptr,y,nullptr,&t,&pipe);
    down.Process();
}
