.macro pgl_accumulate lo, mid, hi
    add \lo, rax
    adc \mid, rdx
    adc \hi, 0
.endm
    xor {r0:e}, {r0:e}
    xor {r1:e}, {r1:e}
    xor {r2:e}, {r2:e}
    xor {i0:e}, {i0:e}
    xor {i1:e}, {i1:e}
    xor {i2:e}, {i2:e}
.p2align 5
2:
    mov rax, [{a}]
    mul qword ptr [{b}]
    pgl_accumulate {r0}, {r1}, {r2}
    mov rax, [{a}]
    mul qword ptr [{b}+8]
    pgl_accumulate {i0}, {i1}, {i2}
    mov rax, [{a}+8]
    mul qword ptr [{b}+8]
    pgl_accumulate {r0}, {r1}, {r2}
    pgl_accumulate {r0}, {r1}, {r2}
    mov rax, [{a}+8]
    mul qword ptr [{b}]
    pgl_accumulate {i0}, {i1}, {i2}
    add {a}, 16
    add {b}, 16
    dec {n}
    jnz 2b
.purgem pgl_accumulate
