import K30ChangePrefixSegment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix
attribute [local instance] fieldAlgebra quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable (d : Deployment) {ends : Ends} (f : File ends) (key : CompressedTranscript.Key)
  {Msg : Type} (parse : Reader Msg) (s : Supply) (point : Path E (Word d Msg) maxStages)
  (replies : ℕ → Reply)

theorem result_eq (g : Fin 3) :
    result d f g = ((requests d key f g).point, (requests d key f g).value) :=
  requests_eq f.arg (path d f).aggregate (d.plan.setup.vf d.steps) rfl key.commitment.2.val g

theorem ran (ok : Checks d f) (answers : Answers d f replies) (recorded : Recorded point replies)
    (pages : acceptsPages d f parse point)
    (first : (point.wire 0).state = signals d (state d () f))
    (commit : ∀ g : Fin 3, (point.wire 165).opening.commit g =
      (point.wire (if g = 2 then 109 else 0)).opening.commit g)
    (coords : ∀ g : Fin 3, ((point.wire 165).opening.row g).coords = (requests d key f g).point)
    (values : ∀ g : Fin 3, ((point.wire 165).opening.row g).value = (requests d key f g).value) :
    let pkt := packet d parse s
    pkt.track.Ran (pkt.root s).commit (pkt.root s).value (pkt.root s).place point := by
  have submitted := (decoder d parse).submitted s d.plan (point.wire 165)
  let C := track d parse s
  let rt := (packet d parse s).root s
  refine ⟨⟨middle d f, led d f parse s point replies ok answers recorded pages first⟩,
    ?_, result d f, ended d f parse s point replies ok answers recorded pages first, ?_, ?_⟩
  · change rt.commit (point.wire C.root) = C.bound (point.take C.front.finish)
    rw [show C.root = 165 from root d parse s, show C.front.finish = 109 from finish d parse s]
    refine submitted.1.trans ?_
    funext g
    change (point.wire 165).opening.commit g =
      ((point.take 109).wire (if g = 2 then 109 else 0)).opening.commit g
    rw [wire_take (by split <;> decide)]
    exact commit g
  · change rt.place (point.wire C.root) = _
    rw [show C.root = 165 from root d parse s]
    refine submitted.2.2.trans ?_
    funext g
    exact (coords g).trans (congrArg Prod.fst (result_eq d f key g)).symm
  · change rt.value (point.wire C.root) = _
    rw [show C.root = 165 from root d parse s]
    refine submitted.2.1.trans ?_
    funext g
    exact (values g).trans (congrArg Prod.snd (result_eq d f key g)).symm

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.result_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.ran
