.macro pgl_coordinate base, factor_re, factor_im, bind
    umulh x12, x9, \factor_re
    mul x11, x9, \factor_re
    umulh x14, x10, \factor_im
    mul x13, x10, \factor_im
    .if \bind
        adds x11, x11, \base
        cinc x12, x12, cs
    .endif
    adds x11, x11, x13
    adcs x12, x12, x14
    csel x13, x6, xzr, cs
    add x12, x12, x13
    umulh x14, x12, x6
    mul x13, x12, x6
    adds \base, x11, x13
    cinc x14, x14, cs
.endm

.macro pgl_affine dst, low, high, bind
    .if \bind
        ldp x7, x8, [x0, #\low]
        ldp x9, x10, [x0, #\high]
        subs x9, x9, x7
        sub x11, x9, #59
        csel x9, x11, x9, lo
        subs x10, x10, x8
        sub x11, x10, #59
        csel x10, x11, x10, lo
    .else
        ldp x9, x10, [x0, #\low]
    .endif
    pgl_coordinate x7, x2, x4, \bind
    fmov s2, w14
    pgl_coordinate x8, x3, x2, \bind
    fmov d1, x7
    mov v1.d[1], x8
    mov v2.s[1], w14
    mov v3.16b, v1.16b
    umlal v1.2d, v2.2s, v5.2s
    add v4.2d, v1.2d, v0.2d
    cmhi \dst\().2d, v3.2d, v4.2d
    bsl \dst\().16b, v4.16b, v1.16b
.endm
