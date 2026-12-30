.macro raw x,y,lo,mid,hi
    vpsrlq zmm8, \x, 52
    vpsrlq zmm9, \y, 52
    vpmadd52luq \lo, \x, \y
    vpmadd52huq \mid, \x, \y
    vpmadd52luq \mid, \x, zmm9
    vpmadd52luq \mid, zmm8, \y
    vpmadd52huq \hi, \x, zmm9
    vpmadd52huq \hi, zmm8, \y
    vpmadd52luq \hi, zmm8, zmm9
.endm
.macro reduce z
    vpsrlq zmm8, zmm11, 12
    vpsllq zmm11, zmm11, 52
    vpmadd52luq zmm10, zmm8, zmm6
    vpaddq \z, zmm11, zmm10
    vpcmpnltuq k1, \z, zmm10
    vpsubq \z {{k1}}, \z, zmm6
.endm
.macro linear z
    vpsllq \z {{k2}}, \z, 1
    vpshufd zmm9, \z, 0x4e
    vpaddq \z, \z, zmm9
    vpaddq zmm9, zmm9, zmm9
    vpaddq \z, \z, zmm9
.endm
.macro point w,lo,mid,hi
    vpxord zmm10, zmm10, zmm10
    vpxord zmm11, zmm11, zmm11
    vpxord zmm12, zmm12, zmm12
    vpsrlq zmm8, \w, 52
    vpmadd52luq zmm10, \w, \w
    vpmadd52luq zmm11, \w, zmm8
    vpmadd52huq zmm12, \w, zmm8
    vpaddq zmm11, zmm11, zmm11
    vpaddq zmm12, zmm12, zmm12
    vpmadd52huq zmm11, \w, \w
    vpmadd52luq zmm12, zmm8, zmm8
    vpmadd52luq zmm10, zmm12, zmm13
    vpmadd52huq zmm11, zmm12, zmm13
    linear zmm10
    linear zmm11
    vpaddq zmm10, zmm10, zmm14
    reduce zmm15
    vpcmpnltuq k1,zmm15,zmm7
    vpsubq zmm15 {{k1}},zmm15,zmm6
    vmovdqa64 zmm10, zmm6
    vpxord zmm11, zmm11, zmm11
    vpxord zmm12, zmm12, zmm12
    raw \w,zmm15,zmm10,zmm11,zmm12
    vpmadd52luq zmm10, zmm12, zmm13
    vpmadd52huq zmm11, zmm12, zmm13
    reduce zmm15
    vpshufd zmm28, zmm15, 0x4e
    raw zmm15,zmm4,\lo,\mid,\hi
    raw zmm28,zmm5,\lo,\mid,\hi
.endm
vpbroadcastq zmm6, {offset}
vpsllq zmm13, zmm6, 40
vpxord zmm7,zmm7,zmm7
vpsubq zmm7,zmm7,zmm6
vpternlogd zmm14,zmm14,zmm14,0xff
vpaddq zmm14, zmm14, zmm6
kmovw k2,{odd:e}
knotw k3,k2
.irp i,16,17,18,19,20,21,22,23,24,25,26,27
    vpxord zmm\i, zmm\i, zmm\i
.endr
.p2align 5
2:
    vmovdqu64 zmm1,[{z}]
    vmovdqu64 zmm2,[{z}+64]
    vshufi64x2 zmm0,zmm1,zmm2,0x88
    vshufi64x2 zmm1,zmm1,zmm2,0xdd
    vmovdqu64 zmm4,[{h}]
    vpunpckhqdq zmm5,zmm4,zmm4
    vpsubq zmm8,zmm7,zmm5
    vpcmpltuq k1,zmm5,zmm8
    vpsubq zmm9,zmm5,zmm8
    vpaddq zmm9 {{k1}},zmm5,zmm5
    vmovdqa64 zmm5 {{k3}}, zmm9
    vpunpcklqdq zmm4,zmm4,zmm4
    vpcmpltuq k1, zmm1, zmm0
    vpsubq zmm2,zmm1,zmm0
    vpsubq zmm2 {{k1}}, zmm2,zmm6
    vpsubq zmm3,zmm7,zmm2
    point zmm0,zmm16,zmm17,zmm18
    point zmm1,zmm19,zmm20,zmm21
    vpcmpltuq k1,zmm1,zmm3
    vpsubq zmm0,zmm1,zmm3
    vpaddq zmm0 {{k1}},zmm1,zmm2
    point zmm0,zmm22,zmm23,zmm24
    vpcmpltuq k1,zmm0,zmm3
    vpsubq zmm1,zmm0,zmm3
    vpaddq zmm1 {{k1}},zmm0,zmm2
    point zmm1,zmm25,zmm26,zmm27
    add {z},128
    add {h},64
    dec {n}
    jnz 2b
.irp i,16,17,18,19,20,21,22,23,24,25,26,27
    vmovdqu64 [{out} + (\i - 16) * 64], zmm\i
.endr
.purgem raw
.purgem reduce
.purgem linear
.purgem point
