import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita

/-- The public input with the sponge `sponge` before the channel absorbs the session. -/
def Public.withSponge (pub : Public) (sponge : Duplex) : Public := { pub with sponge }

end NightstreamFPrime.Spec.Compression.Akita.Replay
