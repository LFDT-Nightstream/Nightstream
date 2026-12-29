    vbroadcasti32x4 zmm8, [{factors}]
.if !{base}
    vbroadcasti32x4 zmm9, [{factors} + 16]
.endif
    vbroadcasti32x4 zmm10, [{factors} + 32]
.if !{base}
    vbroadcasti32x4 zmm11, [{factors} + 48]
.endif
    vpsrlq zmm12, zmm8, 52
    vpsrlq zmm14, zmm10, 52
.if !{base}
    vpsrlq zmm13, zmm9, 52
    vpsrlq zmm15, zmm11, 52
.endif
    vpbroadcastq zmm16, {offset}
    vpternlogd zmm17, zmm17, zmm17, 0xff
    vpsrlq zmm17, zmm17, 32
.if {pairs}
    vpternlogd zmm19, zmm19, zmm19, 0xff
    vpsrlq zmm19, zmm19, 12
.endif
.p2align 5
2:
    vmovdqu64 zmm1, [{input}]
.if {pairs}
.if {base}
    vpxord zmm3, zmm3, zmm3
    vpunpcklqdq zmm18, zmm1, zmm3
    vpunpckhqdq zmm1, zmm1, zmm3
.else
    vmovdqu64 zmm2, [{input} + 64]
    vshufi64x2 zmm18, zmm1, zmm2, 0x88
    vshufi64x2 zmm1, zmm1, zmm2, 0xdd
.endif
    vpcmpltuq k1, zmm1, zmm18
    vpsubq zmm1, zmm1, zmm18
    vpsubq zmm1 {{k1}}, zmm1, zmm16
.if {base}
    vpshufd zmm1, zmm1, 0x44
.endif
    vpandq zmm4, zmm18, zmm19
    vpsrlq zmm5, zmm18, 52
    vpaddq zmm4, zmm4, zmm16
.else
    vmovdqa64 zmm4, zmm16
    vpxord zmm5, zmm5, zmm5
.endif
    vpxord zmm6, zmm6, zmm6
    vpandq zmm0, zmm1, zmm17
    vpsrlq zmm1, zmm1, 32
.if !{base}
    vpshufd zmm2, zmm0, 0x4e
    vpshufd zmm3, zmm1, 0x4e
.endif
    vpmadd52huq zmm5, zmm0, zmm8
    vpmadd52luq zmm4, zmm0, zmm8
    vpmadd52luq zmm6, zmm0, zmm12
.if !{base}
    vpmadd52huq zmm5, zmm2, zmm9
    vpmadd52luq zmm4, zmm2, zmm9
    vpmadd52luq zmm6, zmm2, zmm13
.endif
    vpmadd52huq zmm5, zmm1, zmm10
    vpmadd52luq zmm4, zmm1, zmm10
    vpmadd52luq zmm6, zmm1, zmm14
.if !{base}
    vpmadd52huq zmm5, zmm3, zmm11
    vpmadd52luq zmm4, zmm3, zmm11
    vpmadd52luq zmm6, zmm3, zmm15
.endif
    vpaddq zmm5, zmm5, zmm6
    vpsrlq zmm6, zmm5, 12
    vpsllq zmm5, zmm5, 52
    vpmadd52luq zmm4, zmm6, zmm16
    vpaddq zmm0, zmm4, zmm5
    vpcmpnltuq k1, zmm0, zmm4
    vpsubq zmm0 {{k1}}, zmm0, zmm16
    vmovdqu64 [{output}], zmm0
.if {pairs} && !{base}
    add {input}, 128
.else
    add {input}, 64
.endif
    add {output}, 64
    dec {count}
    jnz 2b
