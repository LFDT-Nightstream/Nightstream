# DR-052. Bound finite-word sampling and shared oracle searches in Whiteout

**Proposed on 2026-12-28. Experimental Lean result.** This extends [DR-051](DR-051-whiteout-joint-laws.md) for one direct Starstream create. The changes live in the test library. The v1 API, proof format, trusted imports and Rust implementation stay unchanged.

## Decision

Use the same trial coins to build the first message and compute the response. Preserve one oracle across work probes, rejected attempts and final observation. Keep the lift in an internal integer representation until the response cap is checked. A starting coefficient can be ±60, outside the range of a signed four-bit digit. In particular, the earlier packed response type alone does not describe the internal state.

[reference](../../formal/tests/Whiteout/CoinCreate.lean#L42) specializes [create](../../formal/tests/Whiteout/CoinSystem.lean#L87) to the fixed sampler. It compares the expected value of a test in [0,1] on [score](../../formal/tests/Whiteout/CoinSystem.lean#L74) to its expectation under the public [simulator](../../formal/tests/Whiteout/CoinSystem.lean#L29). The single-run upper bound is

\[
\frac{8192(q+b+8192)+32b}{2^{256}} + 2^{-144} + 2^{-317}.
\]

Here \(q\) bounds prior oracle queries and \(b\) bounds the observer's queries. These are query counts, independent of the field modulus. The three terms cover a shared Sigma oracle, finite reference sampling and the setup-averaged salt images. Search exhaustion and the visible attempt count are retained on both sides. The fallback reserve is accounted for separately below.

The theorem assumes the three setup marginal hypotheses of DR-051, a common starting game, a [Public](../../formal/tests/Whiteout/CoinKernel.lean#L16) continuation, and an [Instance](../../formal/tests/Whiteout/CoinCreate.lean#L25) for each history and pad value. The public continuation fixes the cap, a nonnegative normalized target per ticket, at most 64 stages, a bounded prior computation, an address reconstruction and a bounded readout. Its dependence on the hidden pad goes through the translated response. The [ideal](../../formal/tests/Whiteout/CoinSystem.lean#L36) proof uses the uniform hidden summand only after the masked history. A different public continuation for each private execution would not establish privacy. [both](../../formal/tests/Whiteout/CoinLedger.lean#L15) requires a common simulator expectation to compare two sides.

## Sampling

The arithmetic below is for σ = 25,256, 64 lift coordinates, 1,410,304 payload coordinates and 32 attempts. Inputs are independent uniform words unless a check explicitly shares a word.

| Checked statement | Hypotheses and interpretation |
|---|---|
| [start_full](../../formal/tests/Whiteout/CoinTail.lean#L123) | A single 192-bit word scans 30 integer thresholds. Each bounded test differs from the normalized Gaussian on multiples of four by at most 2⁻¹⁸¹, including both infinite tails. |
| [proposal_full](../../formal/tests/Whiteout/CoinProposal.lean#L390) and [normalization](../../formal/tests/Whiteout/CoinCoset.lean#L142) | One reverse scan over all 100 survival entries approximates the half Gaussian of width 31/5 within 101 × 2⁻¹⁹³. The signed proposal uses two branches and 4,096 cosets. |
| [accuracy](../../formal/tests/Whiteout/CoinExp.lean#L80) and [proposal_accuracy](../../formal/tests/Whiteout/CoinExponent.lean#L167) | On every nonnegative Q192 input, the packed exponential differs from the real exponential by at most 2⁻¹⁹⁰. The proof checks the reduction, both Q256 tables, the degree-17 recurrence, truncation and cutoff. Exponent formation and the exact zero branch give the proposal probability bound 2⁻¹⁸⁹. |
| [quarter](../../formal/tests/Whiteout/CoinVector.lean#L72) and [coordinate](../../formal/tests/Whiteout/CoinVector.lean#L81) | Reference acceptance is at least 1/4. The normalized draw has test error at most 936 × 2⁻¹⁹³ against the full integer Gaussian. [limit](../../formal/tests/Whiteout/CoinPayload.lean#L98) justifies normalization for repeated fresh proposals with positive acceptance. |
| [joint](../../formal/tests/Whiteout/CoinVector.lean#L95) and [starting](../../formal/tests/Whiteout/CoinVector.lean#L111) | Independent products cost at most 2⁻¹⁵⁵ + 2⁻¹⁷⁵ per attempt. The placement into a transport state must realize the prescribed initial density on tests that are constant outside a finite set. |
| [extended](../../formal/tests/Whiteout/CoinCoefficients.lean#L17) and [nearest](../../formal/tests/Whiteout/CoinPeak.lean#L170) | For σ² ≤ h ≤ 2σ² and absolute n below 2⁶⁷, eight rounded Newton steps and integer correction give a nearest peak. [centerAt](../../formal/tests/Whiteout/CoinCoefficients.lean#L14) uses exact mathematical rounding outside this range to define the countable ideal comparison. |
| [seed_error](../../formal/tests/Whiteout/CoinSeed.lean#L61), [full_form](../../formal/tests/Whiteout/CoinRayTail.lean#L420) and [side_form](../../formal/tests/Whiteout/CoinRayTail.lean#L438) | Clipped and shifted seeds have error at most 2⁻¹⁸⁹. Two rays of 21 updates give each full class sum. A directed ray gives each partial sum. These identities require the indicated center, direction, curvature and linear coefficient relations. |
| [coins](../../formal/tests/Whiteout/CoinRows.lean#L83) and [certified](../../formal/tests/Whiteout/CoinScale.lean#L63) | The two scaled cuts have errors at most 2⁻¹⁶¹ before word comparison, given an exact transport plan and integer [LineInputs](../../formal/tests/Whiteout/CoinCoefficients.lean#L34) for each line. [cut_error](../../formal/tests/Whiteout/CoinDummy.lean#L278) proves the separate dummy cut within 2⁻¹⁹³. |
| [exact_word](../../formal/tests/Whiteout/CoinGate.lean#L30) and [budget](../../formal/tests/Whiteout/CoinBudget.lean#L29) | Movement and survival use one shared word. Their joint cutoff is the smaller of the two. An independent word tests the dummy gate. The comparison includes rejection and costs at most 2⁻¹⁴⁴ through 64 stages and 32 attempts, with the cap and counted outcomes retained. |

The 2⁻¹⁴⁴ bound uses the conservative expression
\(32(2^{-155}+2^{-175}+64(3\cdot 2^{-161}+2\cdot 2^{-192}))\).
A [Data](../../formal/tests/Whiteout/CoinRows.lean#L75) value must still connect the initial placement and each integer line to a valid stage in the same exact plan. The abstract state may contain both full integer vectors. The theorem does not construct the complete plan from a Rust execution.

## Bounded fallback storage

[threshold_error](../../formal/tests/Whiteout/CoinFast.lean#L712) proves a 14-unit bound for the fast Q64 threshold. [exact_batch](../../formal/tests/Whiteout/CoinReserve.lean#L41) proves equality of the joint Boolean decisions given fixed exponents and high words with at most four ambiguous lanes. The proof uses the rank of each selected lane and marginalizes unused independent low words. [fifth](../../formal/tests/Whiteout/CoinBand.lean#L136) bounds overflow by 2⁻²³¹ for a batch of at most 16,384 independent high words.

[expected_trials](../../formal/tests/Whiteout/CoinProgress.lean#L223) and [first_limit](../../formal/tests/Whiteout/CoinProgress.lean#L295) use the reference process up to the first overflow. The [Batch](../../formal/tests/Whiteout/CoinProgress.lean#L16) model requires per-lane conditional acceptance at least 1/4 and a pathwise decrease by the number of accepted lanes. [create_budget](../../formal/tests/Whiteout/CoinProgress.lean#L239) then bounds first overflow by 2⁻²⁰³ for 32 × 1,410,304 coordinates. [with_fallback](../../formal/tests/Whiteout/CoinLedger.lean#L23) adds this term when the batch projection realizes the reference score, terminal states are stable and both projections agree before overflow. Those conditions still need a concrete scheduler refinement. [precision](../../formal/tests/Whiteout/CoinLedger.lean#L35) checks that twice the finite-sampling and reserve bounds is below 2⁻¹⁴⁰.

## One shared oracle

[resampling](../../formal/tests/Whiteout/CoinOracle.lean#L99) exchanges a fresh reply with a selected table entry and charges a prior visit. It retains the entire table. [first_good](../../formal/tests/Whiteout/CoinAddress.lean#L35) specializes the 256-probe search to the nonce-bearing typed prefix and charges the prior and subsequent observers. [retries](../../formal/tests/Whiteout/CoinRepeat.lean#L384) permits adaptive work between searches and leaves each passing reply installed.

[counted](../../formal/tests/Whiteout/CoinForget.lean#L301) further removes writes for rejected responses. The tape is fresh per attempt. The address depends on the tape, prefix state, attempt index and nonce. The final address must agree on every accepted path. An unsuccessful response leaves only the count and original state. Erasing its reply costs up to \(b/2^{256}\) per attempt. [shared](../../formal/tests/Whiteout/CoinShared.lean#L29) and [kernel](../../formal/tests/Whiteout/CoinKernel.lean#L84) let the bounded observer query after success, fatal failure or exhaustion. They use the [Run](../../formal/tests/Whiteout/CoinKernel.lean#L34) interface, which requires the deterministic response on the shared tape to realize the modeled finite law for each ticket.

[run](../../formal/tests/Whiteout/CoinCreate.lean#L35) discharges this sampling obligation using [realize](../../formal/tests/Whiteout/CoinTape.lean#L112). It draws one pair of integer vectors and 64 independent pairs of Q192 words before the search. The first-message builder can see the starting pair, attempt index, prior state and nonce. It cannot see the later transport words or oracle reply. [tape_mean](../../formal/tests/Whiteout/CoinTape.lean#L64) proves that using only the needed prefix, with rejection absorbing, has the same conditional law as drawing at each step. A tape that runs out of words before the requested number of stages returns failure. The caller must still show that the accepted response reconstructs the address built from that same starting pair.

[all_three](../../formal/tests/Whiteout/CoinLedger.lean#L39) separately proves the full-table replacement estimate for 24,579 private strings, including a run salt and 32 × 256 nonce slots per run. For injective addressing in each state, at most \(d\) auxiliary queries per step and \(q + 24579d \le Q\), the one-direction charge is \((24579 Q+24579^2)/2^{256}\). This is a different experiment from keeping only the final accepted write. It does not instantiate a three-run retry wrapper.

## Implementation boundary

The [Whiteout paper](https://eprint.iacr.org/2026/3534) motivates the H2 and H3 transitions. The pinned Akita source is revision `5658dae258a29b1d407a54559b15ae7ae068dc04`. Independent constant comparison covers 209 entries from eight tables and the Q64 logarithm. Lean checks arithmetic on the transcribed integers. A source comparison cannot establish compiled execution equivalence.

The remaining obligations are the concrete 64-stage state and target, reachable arithmetic and byte layouts, scheduler and Rust randomness correspondence, reconstruction of the first message from the accepted response and binding to the actual public execution. The reported bounds presume the uniform setup, independent coins and ideal shared oracle. Concrete generator expansion, hash instantiation, query accounting for the entire packet and privacy of the full wrapper remain separate. This decision makes no claim about production timing, memory, soundness or completeness.
