vpxord zmm0, zmm0, zmm0
vpxord zmm1, zmm1, zmm1
vpxord zmm2, zmm2, zmm2
vpxord zmm3, zmm3, zmm3
vpxord zmm4, zmm4, zmm4
vpxord zmm5, zmm5, zmm5
vpxord zmm6, zmm6, zmm6
.p2align 5
2:
    vmovdqu64 zmm7, [{a}]
.if {extension}
    vbroadcasti64x4 zmm8, [{b}]
    vpermpd zmm8, zmm11, zmm8
.else
    vmovdqu64 zmm8, [{b}]
.endif
    vpsrlq zmm9, zmm7, 52
    vpsrlq zmm10, zmm8, 52
    vpmadd52luq zmm0, zmm7, zmm8
    vpmadd52huq zmm1, zmm7, zmm8
    vpmadd52luq zmm2, zmm7, zmm10
    vpmadd52luq zmm3, zmm9, zmm8
    vpmadd52huq zmm4, zmm7, zmm10
    vpmadd52huq zmm5, zmm9, zmm8
    vpmadd52luq zmm6, zmm9, zmm10
    add {a}, 64
.if {extension}
    add {b}, 32
.else
    add {b}, 64
.endif
    dec {count}
    jnz 2b
vpaddq zmm1, zmm1, zmm2
vpaddq zmm4, zmm4, zmm5
vpaddq zmm1, zmm1, zmm3
vpaddq zmm4, zmm4, zmm6
