import ProtogaLattice.Compression.Akita.Replay.JoinStage
import ProtogaLattice.Compression.Akita.Replay.Statement

set_option autoImplicit false

namespace ProtogaLattice.Compression.Akita.Replay

open scoped BigOperators
open ProtogaLattice.Compression.Akita

/-- The public input with the sponge `sponge` before the channel absorbs the session. -/
def Public.withSponge (pub : Public) (sponge : Duplex) : Public := { pub with sponge }

end ProtogaLattice.Compression.Akita.Replay
