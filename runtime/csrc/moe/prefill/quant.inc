// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// Modified for 310P TP2 prefill. CANN Open Software License Agreement Version 2.0, see LICENSE.
    // P100. TP2 gate/up only. Keep 16 complete quantized rows in UB and
    // issue one ZZ tile at a time. No per-row readback from GM.
    constexpr uint32_t K = 2048;
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
    auto arena=ubArena_.Get<uint8_t>();
    auto raw=arena[73728].template ReinterpretCast<half>();
    auto absRow=arena[90112].template ReinterpretCast<half>();
    auto work=arena[106496].template ReinterpretCast<float>();
    auto q=arena[139264].template ReinterpretCast<int32_t>();
    auto pack=arena[172032].template ReinterpretCast<int8_t>();
    auto mx=arena[204800].template ReinterpretCast<half>();
    auto reduce=arena[205056].template ReinterpretCast<half>();
    // Per-token max and reciprocal stay FP32 with the same scalar evaluation.
    for (uint32_t base=0;base<mCount;base+=16) {
        const uint32_t nr=(mCount-base<16)?(mCount-base):16;
        for (uint32_t r=0;r<nr;r+=4) {
            const uint32_t n=nr-r<4?nr-r:4;
            const uint32_t len=n*K;
            DataCopy(raw,xGm_[(mStart+base+r)*K],len);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Abs(absRow,raw,len);
            Cast<float,half>(work,raw,RoundMode::CAST_NONE,len);
            PipeBarrier<PIPE_V>();
            for (uint32_t j=0;j<n;j++) {
                ReduceMax<half>(mx,absRow[j*K],reduce,K,false);
                PipeBarrier<PIPE_V>();
                float high=static_cast<float>(mx.GetValue(0));
                const float pts=high*FLOAT_RECIP_127;
                pertokenLT_.SetValue(base+r+j,pts);
                float scale=pts>DQ_MAX_EPS?1.0f/pts:0.0f;
                Muls<float>(work[j*K],work[j*K],scale,K);
                PipeBarrier<PIPE_V>();
            }
            Cast<int32_t,float>(q,work,RoundMode::CAST_RINT,len);
            SetDeqScale(static_cast<half>(1.f));
            PipeBarrier<PIPE_V>();
            Cast<half,int32_t>(absRow,q,RoundMode::CAST_ROUND,len);
            PipeBarrier<PIPE_V>();
            Cast<int8_t,half>(pack[r*K],absRow,RoundMode::CAST_TRUNC,len);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (nr<16) {
            auto padding=arena[172032].template ReinterpretCast<half>();
            for (uint32_t off=nr*K/2;off<16*K/2;off+=128)
                Duplicate<half>(padding[off],static_cast<half>(0),128);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        ScatterZZToL1(xL1_[base*K],pack,16,0,K,16*K,16);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
