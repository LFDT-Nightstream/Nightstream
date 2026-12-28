# DR-054. Derive the pad and quadratic corrections for every Whiteout create salt

**Proposed on 2026-12-28. Experimental Lean result.** This extends [DR-053](DR-053-whiteout-stages.md) for one direct Starstream create. The proofs are private tests. The v1 definitions, Rust code and wire format are unchanged.

## Decision

Retain the actual draw until after comparing the real Sigma experiment with its simulator. A pad image can have multiple preimages. Picking one salt per image would silently change which witness enters the real transport loop.

[reachable](../../formal/tests/Whiteout/SaltReach.lean#L49) proves [Equations](../../formal/tests/Whiteout/SaltKernel.lean#L36) on every [OnPath](../../formal/tests/Whiteout/SaltReach.lean#L34) execution. For each setup tape, prefix tape, array of 22,784 salt digits, suffix tape, and prior output, let \(u,e\) denote the visible and hidden parts of the joint image. Write \(w\) for the assembled witness, \(s\) for its native vector and \(r\) for the same vector with just the new salt set to zero. Then

* The last 20 native matrix rows encode \(u\), and the blinded linear term is \(e\).
* For every vector \(v\), \(Q((0,s-r),v)=Q(v,(0,s-r))=0\).
* For every outcome \(o\), the revealed mixed term equals \(e+\operatorname{correction}(r,o)\). On success the substitution holds at the **same response** \(z\), so the mask changes from \(z-cs\) to \(z-cr\).

These identities require neither honest residual equations nor setup randomness. They quantify over the typed layout and transitions below. They do not show that the remaining inputs are public.

## Relating a draw to the two projections

1. [unpack](../../formal/tests/Whiteout/SaltBytes.lean#L16) reads byte \(128j+\lfloor i/2\rfloor\) for digit \(i\) of column \(j\), low nibble first. [pack_unpack](../../formal/tests/Whiteout/SaltBytes.lean#L26) and [unpack_pack](../../formal/tests/Whiteout/SaltBytes.lean#L38) prove the inverse laws. [uniform](../../formal/tests/Whiteout/SaltBytes.lean#L53) moves the average over all 11,392-byte arrays to the average over salt digits.
2. [Head](../../formal/tests/Whiteout/SaltDigits.lean#L23) bounds the first 976,256 signed digits by four, requires the next 6,784 to be zero, and bounds the following 327,936 by eight. [Message](../../formal/tests/Whiteout/SaltDigits.lean#L29) supplies 792 regular slots, 24 packed operands and 63 nonconstant mask coefficients. [component](../../formal/tests/Whiteout/SaltDigits.lean#L36) and [flat](../../formal/tests/Whiteout/SaltDigits.lean#L45) leave the unused positions zero. [squared_length](../../formal/tests/Whiteout/SaltSize.lean#L35) bounds the squared norm by 39,866,368, using the sparse operand and mask columns. [small](../../formal/tests/Whiteout/SaltSize.lean#L76) supplies the transport bound. [packed](../../formal/tests/Whiteout/SaltUnit.lean#L31) identifies the native vector.
3. [loaded](../../formal/tests/Whiteout/SaltUnit.lean#L48) identifies the installed setup with the earlier concrete one for a loaded table. [row_cf](../../formal/tests/Whiteout/SaltRow.lean#L33) reassembles the degree-256 negacyclic product from four native lanes. [atMessage](../../formal/tests/Whiteout/SaltDigits.lean#L103) and [atSalt](../../formal/tests/Whiteout/SaltDigits.lean#L91) identify the 299 message columns and the 89 centered salt columns beginning at witness column 5,420.
4. [column](../../formal/tests/Whiteout/SaltKey.lean#L27) selects columns \(388i+299+j\) for the five visible rows. The two extra rows begin at 1,940 and 2,029 in the same stream. [image](../../formal/tests/Whiteout/SaltKey.lean#L39) adds the deterministic message contribution only to the visible coordinates. [shown](../../formal/tests/Whiteout/SaltKey.lean#L110), [at_pad](../../formal/tests/Whiteout/SaltVisible.lean#L70) and [public_rows](../../formal/tests/Whiteout/SaltUnit.lean#L67) recover all 1,280 visible words. [hidden](../../formal/tests/Whiteout/SaltKey.lean#L98), [stride](../../formal/tests/Whiteout/SaltBlind.lean#L20) and [blind_value](../../formal/tests/Whiteout/SaltBlind.lean#L56) recover both extension coordinates from positions \(4j\) for \(0\le j<64\). [pad](../../formal/tests/Whiteout/SaltUnit.lean#L56) connects this equality to the actual witness.

## Why the correction is independent of the new salt

[middle](../../formal/tests/Whiteout/SaltDigits.lean#L43) places the digit eight everywhere in the tail, which represents signed zero. [same](../../formal/tests/Whiteout/SaltDigits.lean#L80) gives agreement strictly below lane 21,680. [rows_eq](../../formal/tests/Whiteout/SaltRadical.lean#L123) proves invariance of the native rows when either argument changes only above that cut, including the packed mask and the compiled product rows. [aggregate_eq](../../formal/tests/Whiteout/SaltRadical.lean#L147) lifts this through every row weight. [radical](../../formal/tests/Whiteout/SaltRadical.lean#L155) proves vanishing on **both sides** against arbitrary vectors. Equality of the squares alone would not imply this property. [fixed](../../formal/tests/Whiteout/SaltUnit.lean#L76) and [equations](../../formal/tests/Whiteout/SaltKernel.lean#L41) apply the result to the accepted response and all failure outcomes using the polarization argument in DR-053.

## Reachability and the simulator

[Recipe](../../formal/tests/Whiteout/SaltSchedule.lean#L35) allows the first four rounds to choose the message adaptively. [layout](../../formal/tests/Whiteout/SaltSchedule.lean#L42) fixes the actual pad key and shift. Its update takes only the visible part of the image, along with the existing state and setup. [keeps](../../formal/tests/Whiteout/SaltSchedule.lean#L56) and [retained](../../formal/tests/Whiteout/SaltSchedule.lean#L80) prove that the six later outer rounds and the residual draw preserve the original message. [Application](../../formal/tests/Whiteout/SaltReach.lean#L19) allows the nonsalt witness to depend on that message, the history, the visible image and the prior output. [refAt](../../formal/tests/Whiteout/SaltReach.lean#L30) has no new salt or hidden pad argument. This restricts the input paths. Conditioning on a public image can still correlate the variables.

[observed](../../formal/tests/Whiteout/SaltCreate.lean#L27) averages [runAt](../../formal/tests/Whiteout/SaltCreate.lean#L22) with the raw draw retained. [actual_aligned](../../formal/tests/Whiteout/SaltReach.lean#L59) supplies the earlier transport interface. Separately, [from_source](../../formal/tests/Whiteout/SaltSchedule.lean#L89) and [live](../../formal/tests/Whiteout/SaltImage.lean#L47) fill the older image-indexed interface with a representative on supported images. The real comparison never selects a representative.

[Admissible](../../formal/tests/Whiteout/SaltReach.lean#L55) requires [Base](../../formal/tests/Whiteout/SaltUnit.lean#L93) for each reachable history and every prior output. Its four fields require alignment, decoding of the reference vector, agreement on the first 320 residual rows, and the public quadratic value on that reference. [early](../../formal/tests/Whiteout/SaltMatrix.lean#L26), [matrix](../../formal/tests/Whiteout/SaltMatrix.lean#L72), [decoded](../../formal/tests/Whiteout/SaltRadical.lean#L165) and [square](../../formal/tests/Whiteout/SaltUnit.lean#L83) transfer these facts to [honest](../../formal/tests/Whiteout/SaltUnit.lean#L100). No hypothesis asks for the new pad image, a vanishing quadratic difference, or the mixed-term identity.

For a bounded test and a common shared random function with prior and observer query bounds \(q,b\), [transport](../../formal/tests/Whiteout/SaltCreate.lean#L36) compares the actual draw with the intermediate game for any setup distribution under the above honesty requirements. It costs at most the first two terms below. [create](../../formal/tests/Whiteout/SaltCreate.lean#L61) additionally assumes uniform setup key marginals for each of the ten outer draws, the residual and the joint pad key. It obtains the earlier simulator bound for 32 attempts with up to 256 probes each,

\[
\frac{8192(q+b+8192)+32b}{2^{256}} + 2^{-144} + 2^{-317}.
\]

The marginal condition averages over setup. Loading one fixed deterministic table does not establish it. To derive application privacy one must also show the two executions have a common simulated observation. In particular, the auxiliary history cannot transmit the private message to a public reader.

## Implementation evidence and limits

Two instrumented Starstream `authorized_amount.create()` calls used the experimental adapter with Akita `5658dae2`. Each check reconstructed the salt bytes, compared visible and hidden rows using schoolbook products, and checked the two compression stages, 30 product pairs, the mixed term at fixed response and the full accepted ring identity. The second run also checked the three [Head](../../formal/tests/Whiteout/SaltDigits.lean#L23) ranges, signed widening and the squared norm. Fresh ledger processes verified transactions of 93,650 and 93,646 bytes. Each run rejected 14 altered envelopes and three altered circuit or source inputs.

These checks reuse the compiled forms and public stream. A universal refinement from captured Rust executions to [Application](../../formal/tests/Whiteout/SaltReach.lean#L19) and [Base](../../formal/tests/Whiteout/SaltUnit.lean#L93), the random generator and scheduler laws, the concrete hash instantiation, and a common simulator through the final opening and packet are still separate tasks.
