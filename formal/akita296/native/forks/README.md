# Accepted W24 field-challenge forks

The fixture uses the registered W24 opening parameters and evaluation point. The witness has one nonzero digit, at index zero. Its evaluation is the product of one minus each point coordinate. Both trials reuse the original witness, commitment, evaluation and session. Each trial changes the first little-endian field coordinate of a 32-byte squeeze by flipping bit zero. The prover regenerates the proof for that answer.

| Challenge | Physical call index, starting at zero | Pinned Rust verdict | Lean verdict | Squeeze responses compared |
| --- | ---: | --- | --- | ---: |
| Root | 57 | Accept | Accept | 987 |
| Recursive suffix | 1228 | Accept | Accept | 987 |

Run `bash check.sh NEW_OUTPUT_DIRECTORY` with `SPONGEFISH_CRATE` set to the published spongefish-0.8.0.crate archive and `SUPERNEO_FORMAL` set to the built SuperNeo project from the W24 check. Run the W24 formal check first to compile the PGL replay imports.

The harness builds in a disposable checkout. Its Spongefish wrapper matches the complete recorded prefix, changes one response, and delegates subsequent calls to Keccak. The verifier uses the pinned Akita source. Lean builds one answer table from both transcripts and checks every shared query for conflicting replies. It changes only the selected history and requested length. It runs `verifyProof` on the baseline and regenerated proof under their respective tables with identical public inputs, then records both traces. The same harness runs the projected group reader and field-draw interpreter on each accepted opening and compares the serialized duplex trace under the capture-derived oracle byte for byte with the native capture. The comparison checks the statements, the first changed answer, every call through the last squeeze and the terminal framing. Both regenerated proofs are also rejected with ordinary Keccak. These examples exercise two accepted continuations. The theorem for arbitrary transcripts still requires a refinement of the native root and recursive checks.

A physical query uses the prior absorbed bytes, prior squeeze lengths, and the current requested length. SuperNeo groups consecutive squeezes under one transcript address. `answerOf_groupAnswers` proves that a byte answer of the requested length is recovered exactly at its corresponding group and sub-key. The test invokes `replaceAnswer`. Lean proves that the grouped oracle returns its replacement at the selected query and preserves the entire table at every other group (`replaceAnswer_atGroup` and `replaceAnswer_otherGroup`). [Oracle representation](../../Fresh24NativeOracle.lean)

## Proof reads on a rejected folding challenge

Akita’s extraction stages resample folding challenges. Earlier answers stay consistent with the shared prefix. The checkpoint theorem bounds the probability of acceptance without extraction. It places no requirement on how far a verifier parses a rejected proof. [Lemma 10.14, p. 75](https://eprint.iacr.org/2026/1983.pdf#page=75) · [Theorem 10.17, p. 78](https://eprint.iacr.org/2026/1983.pdf#page=78) · [Akita instantiation, pp. 101–102](https://eprint.iacr.org/2026/1983.pdf#page=101)

The following trials keep one valid 74,087-byte W24 proof and its statement fixed. Each replaces the answer for fold group zero at the specified level with the corresponding answer from a second accepted W24 opening. Lean checks that both answers decode successfully to different sparse folding challenges and that the named group receives the replacement. These are different sites from the sum-check challenges at events 57 and 1228 above.

| Folding challenge | Physical event index | Native reader bytes | Lean decoder bytes | Lean fold replay bytes | Rust / Lean verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Root, level 0 | 10 | 3,980 | 74,087 | 3,980 | Reject / reject |
| First recursive fold, level 1 | 317 | 7,800 | 74,087 | 7,800 | Reject / reject |

The native harness records each successful advance of Spongefish’s proof reader and compares its sponge events with the logical Lean replay through rejection. The Lean decoder parses every message first. Replay then uses the decoded messages up to its failed equation, `fused.end` at operations 235 and 468, respectively. Removing the final byte preserves the native read lengths, sponge events and rejection in each trial. Lean instead returns a malformed terminal message at operation 1576, offset 51,928, before algebraic replay. For a shaped public statement and a generated script, `malformedBeforeFork` proves that a decoding failure gives the same malformed outcome for every replacement oracle. [Lean proof](../../Fresh24NativeOracle.lean) · Wire decoder: SuperNeo's `formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Replay/Wire.lean`, lines 101 to 132, at `68b0b0d`

The pinned implementations therefore reach different total reader positions on these inputs. The soundness obligation still concerns the logical messages, queries and checks on accepted native continuations. The two matching logical prefixes above do not establish that implication for arbitrary challenges.

To reproduce, run the fork harness above, then pass its output directory and a new directory to the cursor checker. It copies the harness into the new directory and instruments that copy. Use the same `SUPERNEO_FORMAL` and release target cache.

```sh
python3 formal/akita296/native/forks/cursors/check.py /tmp/w24-forks /tmp/w24-cursors
```
