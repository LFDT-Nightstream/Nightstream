.macro pgl_difference dst, high, low
    cmhi v1.2d, \low\().2d, \high\().2d
    sub \dst\().2d, \high\().2d, \low\().2d
    and v1.16b, v1.16b, v0.16b
    sub \dst\().2d, \dst\().2d, v1.2d
.endm

.macro pgl_accumulate a, b, lo, hi, wraps
    umulh x13, \a, \b
    mul x12, \a, \b
    adds \lo, \lo, x12
    adcs \hi, \hi, x13
    cinc \wraps, \wraps, cs
.endm

.macro pgl_product left, right, r0, r1, r2, i0, i1, i2
    mov x7, \left\().d[0]
    mov x8, \left\().d[1]
    mov x9, \right\().d[0]
    mov x10, \right\().d[1]
    lsl x11, x10, #1
    add x12, x11, #59
    cmp x12, x10
    csel x11, x12, x11, lo
    pgl_accumulate x7, x9, \r0, \r1, \r2
    pgl_accumulate x7, x10, \i0, \i1, \i2
    pgl_accumulate x8, x11, \r0, \r1, \r2
    pgl_accumulate x8, x9, \i0, \i1, \i2
.endm

    mov x5, x0
    mov x6, #59
    dup v0.2d, x6
    movi v5.2s, #59
    mov x15, xzr
    mov x16, xzr
    mov x17, xzr
    mov x20, xzr
    mov x21, xzr
    mov x22, xzr
    mov x23, xzr
    mov x24, xzr
    mov x25, xzr
    mov x26, xzr
    mov x27, xzr
    mov x28, xzr
.p2align 4
2:
    pgl_affine v16, 0, 32, 1
    pgl_affine v17, 16, 48, 1
    pgl_affine v18, 64, 96, 1
    pgl_affine v19, 80, 112, 1
    add x0, x0, #128
    stp q16, q17, [x5], #32
    stp q18, q19, [x5], #32
    pgl_difference v20, v18, v16
    pgl_difference v21, v19, v17
    pgl_product v16, v17, x15, x16, x17, x20, x21, x22
    pgl_product v20, v21, x23, x24, x25, x26, x27, x28
    subs x1, x1, #1
    b.ne 2b

.purgem pgl_coordinate
.purgem pgl_affine
.purgem pgl_difference
.purgem pgl_accumulate
.purgem pgl_product
