# DR-037. Reconstruct W24 challenge addresses from proof bytes

This experiment applies to the [Small direct proof](DR-034-direct-fresh-compression.md)
under independent full-prefix challenges. The deployed wire format is unchanged.

## Why the verifier needs two inputs

The final Akita blocks are represented by digests. The ideal extractor
needs the last state block at page 474 and the last partial block at
page 567. The sealed verifier can reconstruct them once it has checked
the final response. Using that reconstruction to issue the two earlier
queries would make their addresses depend on later answers.

## Experiment

A [packet](../../formal/akita296/W24Envelope.lean) identifies a registered
statement. It contains the CompactV2 kind-17 proof followed by the exact
544-byte partial input and 4,128-byte state input in that order.
[The parser](../../formal/akita296/W24TerminalPair.lean) splits the fixed
suffix and checks its length. The kind-17 decoder still requires complete
consumption of the body. The verifier checks both preimages byte for byte
against the inputs recovered from the final response.

The [first pass](../../formal/akita296/W24ReplayPrefix.lean) reads 75
application replies. The [second pass](../../formal/akita296/W24ReplayPass.lean)
reads 493 opening replies. For each successful run,
[the next address](../../formal/akita296/W24ReplayNext.lean) agrees with
the completed transcript for every choice of still unread answers.
A prover can choose its statement adaptively. The registry, schedule,
session function and setup are fixed before the run.

## Security boundary

[The conditional theorem](../../formal/akita296/W24EnvelopeSecurity.lean)
bounds the probability of accepting the original packet without recovering
an opening and the three execution witnesses. It uses the [fixed-setup
assumptions and prices](../../TRUST.md#w24-direct-assignment-compression),
including verifier work in the stopped reductions. The numerical bound
is 189/2¹⁸. The theorem uses the [Akita extraction argument](https://eprint.iacr.asia/2026/1983.pdf#page=100)
in an independent challenge model.

[The original Small proof](../../formal/akita296/W24ShortSecurity.lean)
can also be analyzed without the trailer. It uses a separate random
digest oracle and charges at most 2⁻²⁰⁰ for collisions and guesses
when the extractor looks up the two inputs. DR-037 avoids this extra
assumption by supplying the inputs directly. Both experiments still
need a reduction for the deployed challenge function and an accounting
of implementation costs.
