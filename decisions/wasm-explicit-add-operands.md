# Frame-relative operands for WASM i32.add

## Status

Proposed. Experimental implementation; the operand encoding is subject to change.

## Problem

Separate local and constant instructions move values through operand-stack RAM
before an add. A direct operand form can remove these moves, but must not add
another physical memory slot to every trace row.

## SuperNeo

SuperNeo v1.2 does not fix an application instruction encoding. The application
must bind its state transition and memory accesses to the selected program.

## Decision

Separate operand routing from the arithmetic relation. Share the descriptor,
address constraints, and memory routes across registered binary i32 operations.
Register i32.add, i32.and, i32.or, and i32.xor; keep their computation relations
unchanged. These operations are commutative and cannot trap. The ordinary form
uses the stack. The current experiment uses a PC-bound 10/12/10-bit operand
descriptor and header mode bits; these field widths are not a stable encoding.
Locals and stack slots share frame-relative addresses. Source B can instead be
a signed 12-bit immediate. The descriptor also binds a stack delta independent
of memory-access counts. The implementation is in
[binary_routing.rs](../crates/neo-wasm/src/binary_routing.rs), with checks in
[wasm_explicit_add.rs](../crates/neo-wasm/tests/wasm_explicit_add.rs).

Use separate logical RAM routes for ordinary and explicit forms. Their gates
are constrained to be disjoint, so each form can use a different assignment of
the same eight physical slots. Preserve both limb accesses and the order of
reads and dependent writes. Unsupported descriptor ranges retain the ordinary
instruction form.

The program ROM is authoritative for the lowered instruction. The opt-in
`WasmProgramArtifacts::lower_explicit_binaries` pass tracks symbolic operand sources
and local versions within straight-line, non-trapping regions. It absorbs local
reads only when their versions remain unchanged, inlines signed 12-bit constants,
and can absorb an adjacent local.set. Other inputs remain stack operands.
Source selection can exchange the operands because the registered operations are commutative.
Control-flow entries, calls, and potentially trapping instructions bound regions.

Select removals before assigning explicit offsets. Final stack layouts omit the
removed values; ROM PCs and trace snapshots use the same plan. Normalization
checks each original region before it emits rows with the final stack layout.
The default parser retains the ordinary form. This choice does not assert a
formal refinement from WASM to the explicit-address instruction form.
