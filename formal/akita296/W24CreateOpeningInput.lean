import W24ReplayPages

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal

def openingInput {raw : ByteArray} (schedule : Factored.Small.Ideal.Schedule)
    (a : Factored.Argument raw (fun _ => 4) (fun _ => 7)) (d : DirectBytes.Draws)
    (session : Fin 4 → Exec.Memory.F) : Public where
  layout := layout24 schedule.zMax schedule.rice
  plan := schedule.plan
  session := sessionBytes session
  descriptor := schedule.descriptor
  groups := #[openingGroup a.witness.payload (List.ofFn d.main) a.value]
  slot := offloadSlot
  setupRows := verifierRows
  seed := Replay.Setup.sampleSeed
  root := schedule.root

theorem openingInput_eq_publicFor {Id : Type} {cfg : Protocol Id}
    (x : Raw.Input cfg) (d : DirectBytes.Draws) (y : W24Link.Coupling.Y)
    {raw : ByteArray} (a : Factored.Argument raw (fun _ => 4) (fun _ => 7))
    (session : Fin 4 → Exec.Memory.F)
    (commitment : a.witness.payload = x.body.witness.payload)
    (scalar : a.value = x.body.value)
    (words : session = cfg.session x.entry (x.body.beforeOpening .compact) d) :
    openingInput (cfg.schedule x.entry) a d session =
      { x.publicFor d y with sponge := Duplex.empty, digest := Keccak.sha3_256 } := by
  simp only [openingInput, Raw.Input.publicFor, statementInput, DirectBytes.Argument.statement,
    DirectBytes.Argument.commitment, Factored.Argument.expand, commitment, scalar, words]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native
