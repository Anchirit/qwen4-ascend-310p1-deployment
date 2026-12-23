// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// Modified for 310P TP2 prefill. CANN Open Software License Agreement Version 2.0, see LICENSE.
    // P98. Group eight 16-column NZ fragments per vector repeat. Each repeat
    // advances to the next row, chan stride in NZ is mAligned 32-byte blocks.
    for (uint32_t col = 0; col < 256; col += 128) {
        Muls<half>(scatterDst[col], dequantScratchLT_[col*mAligned],
                   static_cast<half>(1.0f), 128, static_cast<uint8_t>(mCount),
                   UnaryRepeatParams{1, static_cast<uint8_t>(mAligned), 16, 1});
    }
    PipeBarrier<PIPE_V>();
    // Write the same fp32 row factors to 8 lanes each. Scratch starts at
    // 128 KiB, beyond the first 104704 B of the fixed M64 N256 UB layout.
    LocalTensor<float> copies = ubArena_.Get<uint8_t>()[131072].ReinterpretCast<float>();
    LocalTensor<float> repeated = ubArena_.Get<uint8_t>()[133120].ReinterpretCast<float>();
    Adds(copies, pertokenLT_, 0.0f, 64, 8, UnaryRepeatParams{1,1,8,0});
    PipeBarrier<PIPE_V>();
    v4dtrans((__ubuf__ uint32_t*)repeated.GetPhyAddr(),
             (__ubuf__ uint32_t*)copies.GetPhyAddr(),64,8,false);
    PipeBarrier<PIPE_V>();
    // 32*256 FP32 elements fit the dead 64*256 FP16 NZ scratch.
    LocalTensor<float> wide = dequantScratchLT_.template ReinterpretCast<float>();
    for (uint32_t r = 0; r < mCount; r += 32) {
        const uint32_t count = mCount-r < 32 ? mCount-r : 32;
        Cast<float,half>(wide, scatterDst[r*256], RoundMode::CAST_NONE, count*256);
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 0; c < 256; c += 64) {
            Mul(wide[c],wide[c],repeated[r*8],64,static_cast<uint8_t>(count),
                BinaryRepeatParams{1,1,0,32,32,1});
        }
        PipeBarrier<PIPE_V>();
        Cast<half,float>(finalOut[r*256],wide,RoundMode::CAST_NONE,count*256);
        PipeBarrier<PIPE_V>();
    }
