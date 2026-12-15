import K30RomBound

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 650000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance] Fresh.pointSpace tableSpace

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape)
local notation "tape" => TapeWith Root Proof Link Tape
local notation "prover" => Serialized.family b (projected b reg p)

open Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision (asOpening)

def pool : Serialized.Pool b tape Unit where
  Code _ := Unit
  idle _ := ()
  run c _ a s z log _ f :=
    some (asOpening (Unmix.pair (b.programs.app c) (List.ofFn a) f
      (reader b reg a c (visible b reg p a s z log) f)))

local notation "P" => pool b reg p
local notation "G" => Serialized.Pool.typed (guarded P)
variable (plan : Fold.Plan (pool b reg p).typed) (c : Fin 4) (k : Fin 2)

def exceptionalAt (d : Fold.Draw Unit) : Serialized.Trial b tape := fun a s r t =>
  let A := b.programs.app c
  let seed := List.ofFn a
  ∃ f, Fold.request b.programs (Serialized.reader b) b.registration.guard prover G plan d
      a s r t c k = some f ∧
    f.Accepted (A.scheme seed) (A.relation seed) ∧
    let v := reader b reg a c (seen b reg p a s r t) f
    Raw.ShortFresh A seed (Raw.input A seed f).pre v ∧ Unmix.Hit A seed f v

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype Tape]

def exceptional : ℝ := 𝔼 d, mean b.programs (exceptionalAt b reg p plan c k d)

local notation "risk" => Fold.risk b.programs (Serialized.reader b) (Registration.guard b.registration)
  prover G plan c k ()

theorem risk_split :
    risk ≤ lossAt b reg p P plan c k + exceptional b reg p plan c k := by
  unfold Fold.risk lossAt exceptional
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun d _ => ?_
  refine Finset.expect_le Finset.univ_nonempty fun coin _ => ?_
  refine le_trans (mean_mono b.programs ?_) (mean_union b.programs _ _)
  intro a s r t bad
  obtain ⟨f, req, ok, fail⟩ := bad
  let A := b.programs.app c
  let seed := List.ofFn a
  let v := reader b reg a c (seen b reg p a s r t) f
  by_cases short : Raw.ShortFresh A seed (Raw.input A seed f).pre v
  · right
    refine ⟨f, req, ok, short, (Unmix.extract A seed f v ok short.2).resolve_left ?_⟩
    apply fail
    exact ite_eq_left ok
  · exact Or.inl ⟨f, req, ok, short⟩

theorem risk_bound [Nonempty Tape] {q : ℕ} (lim : Budget b p q) (cap : Caps b reg p P plan c) :
    risk ≤ 41 / 2 ^ 26 + exceptional b reg p plan c k :=
  (risk_split b reg p plan c k).trans (add_le_add
    ((position b reg p P plan c k).trans (opening b reg p P plan c lim cap)) le_rfl)

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.pool
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.exceptionalAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.exceptional
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.risk_split
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.risk_bound
