# DR-041. Bind a bounded nonce to a v2 folding challenge

This record fixes the field-word encoding for the two v2 sampler profiles in Lean and the cross-language vectors.
The v1 transcript and sampler stay unchanged.

For each ring challenge, take five canonical seed words from the transcript in squeeze order.
The prover supplies one nonce word with value below 2^b.
Use DR-008's `Duplex.tag` with domain `ProtogaLattice/v2/sampler/bounded_nonce` and the single parameter word 2.
The operation counts in `boundedNoncePattern` carry no labels, so both operation frames use the empty byte string as their label.
Encode an absorb of six elements followed by a squeeze of five field elements (kind 3, count 5).
The resulting `boundedNonceTag` is (13763274471182895413, 3355443435112844970).

Starting at that tag, `boundedNonceDraw` absorbs the five seed words followed by the nonce in one operation.
Decode the five output words with DR-023's `challengeOfDraw`.
For each of the 32 upper half-plane roots, require the squared Q15 magnitude to be at most (32768T − 91)².
The prover may supply any nonce satisfying both checks.
The vectors pick the smallest one for reproducibility.

The default profile `v2SamplerT27B8` uses T = 27 and b = 8.
The second profile `v2SamplerT21B9` uses T = 21 and b = 9.
Under the input dependency and row hypotheses of `fprime_challenge_bind_sound`, the decoded challenge has exact Euclidean operator norm at most T.
The threshold must fit 25 ternary digits and the nonce range must fit the field.
The lane transition theorems `v2SamplerT27B8_transition` and `v2SamplerT21B9_transition` use the F′ specification, the v1 sponge, a positive fold depth, the stated iteration limit and a valid application step.
They bound the four challenges replayed with the supplied advice.

The failure bounds in `uniform_t27_nonce8_honest_failure_lt` and `uniform_t26_nonce11_honest_failure_lt` count uniform independent five-word draws.
They cover (27, 8) and (26, 11) respectively.
No such bound is claimed here for (21, 9) or for the deterministic Poseidon2 permutation.
The adaptive bound in `bounded_nonce_grinding_adaptive_le` assumes a random oracle, a query budget and a bound on the size of each transcript's bad set.
