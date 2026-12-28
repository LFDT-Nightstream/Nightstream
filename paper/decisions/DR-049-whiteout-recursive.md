# DR-049. Extract the weighted Whiteout opening from Akita’s recursive verifier

**Proposed on 2026-12-28. Experimental Lean result.** This amends [DR-048](DR-048-whiteout-reliability.md) for direct Starstream create at cut 2. It leaves v1, the public API, Rust and the packet encoding unchanged.

## Decision

Fix the two public commitments, the points, the scalar claims and the shared opening before replaying the weighted fold. Recover a certified table for each commitment. Establish that two such recoveries agree before using two weighted equations to recover the individual claims. Keep a separate condition for the older interface that commits the decoded field elements again.

The verifier here is [accepts](../../formal/whiteout296/WVerifier.lean#L105). It checks one packing link, three trace links, the terminal link and the terminal equations. [suffix](../../formal/whiteout296/WVerifier.lean#L161) constructs the checkpoint from these checks using [chain_suffix](../../formal/whiteout296/WChain.lean#L64). The proof uses the pinned SuperNeo #296 equations at `68b0b0d553297d83f1b6fbdd4216a032ce5f9e89`. The earlier schedule for a different number of groups and trace levels cannot be substituted for this one.

## What follows from acceptance

For a fixed claim, [extraction](../../formal/whiteout296/WExtract.lean#L58) applies to a finite wire type, an oracle prover making at most \(Q\) queries and a positive retry budget \(b\). It requires [Checks](../../formal/whiteout296/WVerifier.lean#L128). These include distinct block coordinates, unit differences, sparse challenge families, operator bounds, the coordinate count and the terminal stage position. Field slots must satisfy the library’s decoding law. The proof supplies the dimension, radix, no-wrap and row-capacity checks.

* Each output certifies acceptance. A certificate proves [Weighted](../../formal/whiteout296/WExtract.lean#L42) for its two decoded tables. The alternative is a binding event for a particular level or the terminal.
* Over the random oracle table and the extractor tape, the probability of acceptance with no output is at most \((Q+1)\epsilon + (Q+1)118/b\). Here \(\epsilon\) is [stageError](../../formal/whiteout296/WVerifier.lean#L119), the sum of the level and terminal errors. The 118 retry loops and the tree recurrence of 277,228,224 come from the block counts. Neither number measures verifier or prover runtime. No concrete value of \(\epsilon\) is claimed.
* [obtain_opening](../../formal/whiteout296/WExtract.lean#L108) proves existence of an actual output when acceptance probability exceeds this bound. [weighted](../../formal/whiteout296/WRows.lean#L35) converts the two partial-plane equations to the low-bit-first multilinear evaluations used by Whiteout. The points can differ. The group order is z, aux. The serialized payload vector stores aux first.

## Binding and replay

[registered](../../formal/whiteout296/WQuery.lean#L69) constructs the claim from the prepared query. [roundtrip](../../formal/whiteout296/WQuery.lean#L30) identifies each 32-word commitment with its ring payload. [shared_read](../../formal/whiteout296/WQuery.lean#L43) shows that successful computation of the actual weights reads the shared commitment. [direct](../../formal/whiteout296/WQuery.lean#L154) uses that same commitment throughout the replay family.

[binding](../../formal/whiteout296/WExtract.lean#L161) proves equality of the two decoded tables across replays for equal keys and public rows, except for [PairBad](../../formal/whiteout296/WBinding.lean#L39). The two certified openings can have different weights. The reduction uses the group-specific inner bounds 32,505,732 and 63,364. [two_evaluations](../../formal/whiteout296/WExtract.lean#L170) then solves the two scalar equations when the determinant is nonzero. It needs no reference table or canonical encoding.

The replay hypothesis in [direct](../../formal/whiteout296/WQuery.lean#L154) is [dense](../../formal/whiteout296/WQuery.lean#L92) applied to [enough](../../formal/whiteout296/WQuery.lean#L123). Hold the query fixed. Among all six-word tapes for the row sampler, the fraction yielding weights for which suffix acceptance exceeds the extraction bound must be strictly greater than \(1/|E|\), with \(|E|=q^2\). Rejected draws count in the denominator. [replay_pair](../../formal/whiteout296/WQuery.lean#L129) uses the existing sampler bound to select two independent weights from that set. Even a zero original row is allowed. The result is a recursive binding event, two produced openings with a root binding event, or two produced openings of equal tables satisfying both evaluations. This is a conditional existence theorem for extractor outputs. The replay family can depend on the weights. One accepted byte string does not establish the density hypothesis or identify a single prover for the replays.

## Quantitative result for two fixed weights

[pair_bound](../../formal/whiteout296/WSampling.lean#L143) fixes two suffix experiments with linearly independent weights for one query and one registered key. For independent oracle tables and extractor tapes, the probability that both suffix verifiers accept and [accounts](../../formal/whiteout296/WSampling.lean#L93) fails is bounded by the sum of the two single-experiment losses above. The conclusion concerns the outputs on those very samples. It allows a recursive binding event or a pair of returned certificates giving either a root binding event or identical decoded tables satisfying the two individual evaluations. It does not require a density or reference-table hypothesis.

For one suffix experiment, [work](../../formal/whiteout296/WSampling.lean#L70) bounds the expected number of calls to its prover by \(K+(Q+1)(K-1)\), where \(K=277228224\). This counts calls for a fixed weight, with no charge for finding two suitable weights. Converting the existence result to an efficient joint reduction still requires control of the replay probabilities, query budgets and the cost of selecting the two experiments. An assumption about efficient algorithms cannot exclude the mere existence of a binding event.

## Canonical commitments

[no_full_field](../../formal/whiteout296/WBinding.lean#L88) rules out the full-field digit hypothesis for both groups. [recommit](../../formal/whiteout296/WBinding.lean#L159) compares the extracted opening with a bounded reference that commits to those same rows. It needs [Fits](../../formal/whiteout296/WBinding.lean#L95) and excludes [ReferenceBad](../../formal/whiteout296/WBinding.lean#L42). A sufficient condition in [fits_of_cells](../../formal/whiteout296/WBinding.lean#L105) is zero padding from cell \(2^{21}\) onward, centered z cells in \([-524800,523775]\) and centered aux cells in \([-4,3]\). [relation](../../formal/whiteout296/WBridge.lean#L117) uses the actual two balanced radix-1024 digits.

[reader](../../formal/whiteout296/WQuery.lean#L188) requires the prepared packet query, its successful row draw, a successful PCS verification, the setup and replay conditions above, and a reference function of the payloads meeting those bounds and commitment equalities. It reports a level, pair or reference binding event, or it proves both [Reached](../../formal/tests/Whiteout/BoundAdaptive.lean#L76) and [Reliable](../../formal/tests/Whiteout/BindingPCS.lean#L356) for [recovered](../../formal/whiteout296/WExtract.lean#L200). This reader keeps the verification function and installs a reference-based extractor. The public verifier alone does not supply that reference. The proof does not establish reliability of an arbitrary extractor.

## Correspondence and remaining work

The schedule reference is `adapter/src/support/joint-19-21-21.json` with SHA-256 `b2a98f6b830e301e2b64e4c81ce90861ce0f7fbeaeaffa3da8bcae9db1dcbd91`, using Akita `5658dae258a29b1d407a54559b15ae7ae068dc04`. [extents](../../formal/whiteout296/WLevels.lean#L93) and [rows](../../formal/whiteout296/WLevels.lean#L99) check the arithmetic of the Lean schedule. The root ends at 2,738,880 cells and rounds up to a multiple of 1,024. The final trace uses a raw payload. The two direct squared bounds are 1,709,782,253 and 3,285,939,594. The terminal checks the decoded squared bound 2,613,109,367.

| Sender | Blocks | Matrix rows before scalar | Output cells with alignment |
|---|---:|---:|---:|
| Root | 32 + 8 | 16 | 2,739,200 |
| Packing | 42 | 13 | 766,976 |
| Trace 2 | 12 | 11 | 255,488 |
| Trace 3 | 8 | 18 | 144,896 |
| Trace 4 | 5 | 13 | 97,216 |

The Rust layout comparison is static. Production use still needs a proof that the native keys, bases, reader, decoded challenges, recursive messages and terminal state implement the typed inputs for the same packet. It also needs a Fiat–Shamir argument for replay coverage and an accounting of the binding events for the actual setup. The reader requires a bounded reference or an interface accepting certified openings directly. This decision grants no change to that interface and no privacy or deployment guarantee.

## Reproduce

Run the [recursive check](../../formal/scripts/whiteout/check_recursive.py) with a local Git checkout containing the pinned SuperNeo commit.

```sh
python3 formal/scripts/whiteout/check_recursive.py ../SuperNeo-deprecated
```

The check builds the Whiteout prerequisite through Lake, exports the pinned source into a temporary directory, compiles the recursive imports with warnings as errors and runs [the audit](../../formal/whiteout296/WAudit.lean). The audit checks private ownership, replays the new declarations against the named imports and audits the selected theorem axioms. This separate check is required in addition to the ordinary Lake build.
