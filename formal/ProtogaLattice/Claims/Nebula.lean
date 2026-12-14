import ProtogaLattice.Claims.Nebula.Memory
import ProtogaLattice.Claims.Nebula.EventBinding
import ProtogaLattice.Claims.Nebula.BadSlots

/-!
# Nebula memory checking

[Nebula](https://eprint.iacr.org/2024/1605) checks read-write memory across steps.
DR-037 specifies PGL's whole-run memory check, and DR-029, unit S3, its binding to catalog events.
DR-033, item 2, specifies the independent fingerprint copies used in the memory round.
-/
