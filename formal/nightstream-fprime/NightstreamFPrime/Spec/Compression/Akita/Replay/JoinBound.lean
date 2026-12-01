import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinGiven

/-! The public input with an ideal sponge for the join (Akita revision `d50f700`;
`Replay/Keccak.lean`, `Duplex.ideal`).

- `Public.withSponge pub sponge` is the public input with the sponge `sponge` before the channel.
  With `Duplex.ideal = some answer`, `verifyProof (pub.withSponge sponge)` is the verifier of the
  code with each squeeze replaced by the answer of `answer` for the events before it.
- `carries` and `agrees` are hypotheses, not theorems: Lean does not construct, for an adversary
  with access to an ideal sponge, the prover and the sponge of each table. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

/-- The public input with the sponge `sponge` before the channel absorbs the session. -/
def Public.withSponge (pub : Public) (sponge : Duplex) : Public := { pub with sponge }

end NightstreamFPrime.Spec.Compression.Akita.Replay
