# DR-040. Open a DR-038 boundary without sending RAM

**Implemented on 2026-12-14.** [DR-041](DR-041-ordered-executions.md)
uses this boundary inside every ordered step. The standalone transition
has been retired.

Starstream checks a coroutine's final application state against its trace
root. Its verifier does not need a dump of the machine's scratch memory.
DR-038 hashes RAM and application state together. Accepting that digest
alone would let a sender supply a different application state alongside
a valid proof.

For a native execution, use the same DR-038 step, routing network, word
checks and ROM registration. Change the boundary at both ends of every
step. Write H for the four-word Poseidon2 digest in [the joint memory
specification](../../SPEC.md#joint-memory-in-a-v1-lane-dr-038).

1. Compute M = H(0x50474c52414d05, RAM) over all RAM words in address order.
2. Compute B = H(0x50474c52414d06, geometry || ROM digest || M || application state).
   The five geometry words and the ROM digest use DR-038's order and encoding.

The circuit computes both hashes from the same RAM cells the memory check
uses. The verifier computes the initial B from its trusted program, initial
RAM and application state. For the terminal B it uses the claimed M and
application state. Verify the lane against both boundaries and its step
count before using the application state. The caller still checks the
transaction rules across the lanes of the joint proof.

The two domains separate the inner and outer hashes from each other and
from DR-038's public fixture and DR-039's history. A proof for one circuit
cannot be selected as a fallback for another. The committed encoding adds
no memory scan or close step.

The digest is deterministic. Anyone can test guesses for RAM. The proof
system is not zero-knowledge. This change removes the explicit RAM opening
and makes no confidentiality claim. The [counter vectors](../../vectors/joint_committed.json)
exercise committed RAM at every boundary. [Committed.sound](../../formal/ProtogaLattice/Proofs/Nebula/Circuit/JointCommittedLane.lean)
supplies the per-execution guarantee under the
[bounded starting memory, ROM, geometry and packing hypotheses](../../TRUST.md#committed-memory-in-ordered-lanes).
