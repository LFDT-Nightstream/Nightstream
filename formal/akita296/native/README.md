# W24 native verifier control flow

Charon 0.1.329 translated Akita’s `verify_on_state` closure at `d50f700`. The snapshot contains function 372’s structured body from that translation. Akita publishes the source under Apache-2.0 or MIT. [Pinned Rust verifier](https://github.com/LayerZero-Labs/akita/blob/d50f700fb1a292395a717cef0e6f437c7ce2cdb1/crates/akita-verifier/src/fold/verify.rs#L100)

The projection keeps both sides of switches, loop back-edges, breaks, continues and normal returns. It records the selected direct calls and the origin of the return value. It skips unrelated assignments, storage and drops. The generator checks the input digest and supplies reachable states for each node. Lean checks closure of those sets under every modeled transition and proves the result by induction over paths.

`return_paths` classifies the return value as an explicit error, a call to `FromResidual`, or the result of grinding completion preceded by the required calls. `finish_order` gives the two allowed call sequences when the first two origins are excluded. This result covers the outer control flow. The projector and Charon supply the graph. The theorem leaves callee behavior, transcript bytes, query values and unwinding outside its scope. [Reachability theorem](../Fresh24NativeControl.lean) · [Checked graph](../Fresh24NativeOrder.lean)

Reproduce the checked graph from the repository root. The generator also accepts the complete pinned LLBC snapshot in place of the extracted body.

```sh
python3 formal/akita296/native/project_control.py formal/akita296/native/verify_on_state.json.xz /tmp/Fresh24NativeOrder.lean
cmp /tmp/Fresh24NativeOrder.lean formal/akita296/Fresh24NativeOrder.lean
```

## Replaying a changed field challenge

- [Draw widths](../Fresh24NativeWidths.lean) covers the widths of the registered W24 calls. Reproduce the 64-bit native width comparison with `bash width/check.sh` from this directory.
- [Suffix state](suffix/README.md) covers the six fields passed from a successful fold into the next iteration. [W24 fork tests](forks/README.md) exercise an accepted root fork and an accepted suffix fork on the same public statement.

The full native theorem also needs to relate the proof reader, branch decisions, and each fold’s output to the Lean replay at every reachable transcript. Shared field inputs and a successful fold result are hypotheses of the local results.

For a fixed concrete state and request length, Keccak returns a single answer. [changedSqueeze](../Fresh24NativeOracle.lean) identifies where a programmed response and the ordinary squeeze diverge even though both record the same request. An all-oracle refinement must interpret the native squeeze under each corresponding oracle.

[Field decoding](../Fresh24NativePool.lean) proves agreement for any byte array at each registered W24 field draw, including wrong lengths and exhaustion after rejected words. The native check projects the two scan loops, candidate comparisons and coordinate stores of Jolt’s optimized AArch64 decoder. Its hypotheses include normal allocation and the projection’s interpretation of LLVM loads, stores and cursor updates. Rebuild that projection with `bash pool/check.sh` from this directory.

[Terminal digest queries](terminal-queries/README.md) covers the ordered E and T queries on successful paths through the pinned last-block recovery function and the conditions under which their inputs agree with Lean.

[Field and extension messages](wire-atoms/README.md) checks the values, reader offsets and absorbed bytes for the two modeled group entry points.

## From projected reads and draws to sealed replay

For a well-shaped W24 statement and its registered script, Lean proves a forward implication. If the reader consumes the whole opening and the draw interpreter completes on those messages from the sealed channel state, the byte verifier accepts the same proof. Lean also proves equality of every decoded message (value, offset and size) and the ordered list of duplex squeeze addresses. An address contains the entire history before the squeeze and its requested byte count. The final split payload absorption leaves all earlier query addresses intact. [accepted_replay](wire-atoms/AcceptedReplay.lean) · [readStream_decode](wire-atoms/ReadStream.lean) · [squeeze_addresses_eq](../Fresh24NativeDrawRun.lean)

The reader runs the Lean models of the pinned field and extension group calls on one cursor. The draw interpreter uses the native request widths, field-pool decoder and final payload framing. The two interpreters take their operation order from the registered Lean script. Other reads, duplex transitions, fold checks and terminal decisions use replay definitions. To apply the implication to an arbitrary Rust acceptance, the root and suffix callees must still supply that schedule, their actual reads and branch states, and the corresponding oracle behavior through finalization. The two terminal digest queries have a separate conditional proof. [Control-flow proof](../Fresh24NativeControl.lean) · [Terminal digest queries](terminal-queries/README.md)
