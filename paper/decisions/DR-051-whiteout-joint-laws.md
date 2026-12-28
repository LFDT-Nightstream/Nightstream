# DR-051. Bound the joint salt images and selected Whiteout response

**Proposed on 2026-12-28. Experimental Lean result.** One direct Starstream create at cut 2, in a uniform setup and fresh-reply game. The public API, v1 specification, serialized packet and Rust implementation stay unchanged.

## Decision

Charge the image error once per fresh salt, retaining the setup and state together. Draw the pad after the four root copies. Give the masked rounds the public part of that draw. Keep its two extension coordinates private through the selection of one response. Use a single programmed reply at the reconstructed address in both experiments.

[combined](../../formal/tests/Whiteout/LawCombined.lean#L37) bounds the difference of the two experiments on every test taking values in [0,1] by 2⁻³¹⁷. The experiment on the left uses fresh uniform salts, fresh oracle replies, exact transport and an additive shift of the retained row. The one on the right uses uniform images, a public target and a fresh uniform mixed coefficient. The two sides share the initial state, state updates, address builder, base oracle and publication procedure. The simulator removes the private transport plan and the cross term. It makes no claim about other private data that a caller might pass to these shared functions.

## Commitment geometry

[unit_coordinate](../../formal/tests/Whiteout/LawSalt.lean#L34) uses the v1 short-unit theorem for a power-of-two ring of dimension at least four and balanced alphabets of at most eight bits. Two different salt vectors differ by a unit in at least one ring position. [collision](../../formal/tests/Whiteout/LawSalt.lean#L103) then gives exact pair collision probability 1/|Y| for uniform full matrices and a surjective additive projection. [leftover](../../formal/tests/Whiteout/LawHash.lean#L140) bounds the mean conditional mass deficit by half the square root of the output-to-source cardinality ratio. Both source and key are sampled uniformly and independently in that experiment.

| Image | Copies | Ring dimension | Matrix rows × salt columns | Salt bits | Base-field outputs | Per-copy upper bound |
|---|---:|---:|---:|---:|---:|---:|
| [outerBound](../../formal/tests/Whiteout/LawGeometry.lean#L86) | 10 | 128 | 1 × 23 | 8,832 | 128 | 2⁻³²¹ |
| [residualBound](../../formal/tests/Whiteout/LawGeometry.lean#L92) | 1 | 256 | 5 × 81 | 82,944 | 1,280 | 2⁻⁵¹³ |
| [padBound](../../formal/tests/Whiteout/LawGeometry.lean#L98) | 1 | 256 | 7 × 89 | 91,136 | 1,408 | 2⁻⁵¹³ |

[padPositions](../../formal/tests/Whiteout/LawGeometry.lean#L68) retains five complete rows and every fourth coefficient of each of the last two. [splitPad](../../formal/tests/Whiteout/LawPad.lean#L29) identifies the result with 1,280 public coordinates and one extension-ring element. Charging the last two rows separately as though they had fresh salts would ignore their dependence.

[imageStep](../../formal/tests/Whiteout/LawSchedule.lean#L51) samples its salt afresh and exposes only the shifted image to the next state. The shift may depend on history and setup. [Marginal](../../formal/tests/Whiteout/LawSchedule.lean#L60) requires each selected matrix to be uniform, with no independence requirement across uses. [create](../../formal/tests/Whiteout/LawCreate.lean#L48) sums the charges. [ordered](../../formal/tests/Whiteout/LawOrdered.lean#L63) applies this accounting to the full sequence and includes the setup in the output. [history](../../formal/tests/Whiteout/LawOrdered.lean#L18) passes only the public part of the pad to its update, with zeros in place of the hidden row. The six remaining outer draws and residual follow. [continueWith](../../formal/tests/Whiteout/LawOrdered.lean#L29) retains the original row for the response.

## Accepted responses

[law](../../formal/tests/Whiteout/LawNonce.lean#L61) gives the full first-success expectation with independent uniform nonces and 24-byte replies. For each search the fatal probability is 2⁻²⁵⁶ by [exhaustion](../../formal/tests/Whiteout/LawNonce.lean#L82). Conditional on a passing work bit, the nonce, ignored bits and label have their uniform product law. Further acceptance filters can change that label law.

[Plan](../../formal/tests/Whiteout/LawTransport.lean#L18) requires every stage to satisfy its transport identity and the last density to equal the specified public target. The target is nonnegative and sums to one for each label. [accepted](../../formal/tests/Whiteout/LawTransport.lean#L118) gives each accepted atom the prior ticket mass times the inverse envelope factor raised to the step count, times the target mass, times the cap indicator. [failed](../../formal/tests/Whiteout/LawTransport.lean#L132) accounts for fatal outcomes and the retry remainder. [trial_eq_ideal](../../formal/tests/Whiteout/LawTransport.lean#L93) establishes equality before conditioning. This preserves successful outputs and the probability of reaching them, including label-dependent cap mass.

[capped](../../formal/tests/Whiteout/LawJoint.lean#L28) intersects the supplied finite set of lift and signed response pairs with the concrete lift check. [selectReal](../../formal/tests/Whiteout/LawJoint.lean#L60) and [selectIdeal](../../formal/tests/Whiteout/LawJoint.lean#L56) use 32 attempts and record the count. [mixed](../../formal/tests/Whiteout/LawPad.lean#L63) identifies the native mixed term when the blind image equals the retained row and the response equation holds. [separation](../../formal/tests/Whiteout/LawPad.lean#L34) moves a uniform additive mask past a draw independent of that mask. In [combined](../../formal/tests/Whiteout/LawCombined.lean#L37) this is legal after the transport replacement, since the target and selection law discard the dependence on the retained row. A single shift can then depend on the whole selected result and the preceding history.

[checked](../../formal/tests/Whiteout/LawJoint.lean#L31) proves the local work, label and lift guard for a retained pair at the programmed address. [programmed](../../formal/tests/Whiteout/LawNonce.lean#L25) preserves all other replies. The address builder is an input to the theorem. An address update in a fresh-oracle game does not prove the actual sponge produces that response.

## Remaining obligations

1. Relate the fresh uniform matrix marginals to the actual setup. The adapter's deterministic expansion at the pinned seed does not supply this distribution. A setup-averaged theorem alone cannot give a bound for that fixed seed.
2. Instantiate the state updates, cap, transport stages, cross term and renderer with the native implementation. Show the retained row is the blind image and no other private path reaches the shared functions. Carry the quadratic mask and masked wires from [DR-050](DR-050-whiteout-packet-privacy.md) through this instantiation.
3. Prove the shared random-oracle coupling, including previous queries, collisions and repeated or guessed keys, and relate the modeled address to the native transcript. Bound finite-precision sampling, fold overflow, and all fatal paths. Compose the resulting one-run law with the wrapper and release policy before claiming packet privacy.

The source comparison uses [Whiteout, Theorem 5.6 and hybrids H2–H9](https://eprint.iacr.org/2026/3534), Akita revision `5658dae258a29b1d407a54559b15ae7ae068dc04`, the cut-2 dense profile, `akita-zk-common/src/pad_commit/setup.rs` and `akita-zk-prover/src/sigma/prover/nonce.rs`. No external theorem package was added.
