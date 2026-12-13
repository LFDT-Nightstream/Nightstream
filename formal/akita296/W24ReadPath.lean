import W24FieldReadoutPath

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

def ReadPath (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) : ℕ → List Move → Prop
  | _, [] => True
  | k, .recv _ :: path => ReadPath E pub proof messages k path
  | k, @Move.draw C x :: path =>
    readValue E pub proof messages k C = some x ∧ ReadPath E pub proof messages (k+1) path

end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
