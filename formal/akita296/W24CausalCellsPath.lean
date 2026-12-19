import W24CausalCells

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Work (index state)

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

def offloadAt (s : Replayer) : List Move :=
  let σ := firstIn s ⟨0, "stage3.setup_claim", none⟩
  Move.recv (σ.into : E) :: stage3Path E σ (roundsFrom s ⟨0, "stage3", none⟩ 20)
    (firstIn s ⟨0, "stage3.prefix_evaluation", none⟩)

def trailing (s : Replayer) (l : Fin 6) : List Move :=
  if l.val = 0 then offloadAt E s else if l.val = 1 then []
  else tensorAt E s l ((fold24 l).vars - 1)

def localPath (pub : Public) (s : Replayer) (l : Fin 6) : List Move :=
  let F := fold24 l
  pathAt E pub s l F F.euclidean F.compressed F.vars F.batch
    ((productStages F.logBasis).map Prod.fst).zipIdx (trailing E s l)

def localCells (pub : Public) (s : Replayer) : ℕ → Cells E :=
  blocks (E := E) [] (localPath E pub s 0) (localPath E pub s 1) (localPath E pub s 2)
    (localPath E pub s 3) (localPath E pub s 4) (localPath E pub s 5)

variable {pub pub' : Public} {s s' : Replayer} {j : ℕ}

private theorem offloadSame {base : ℕ} (le : base ≤ j)
    (required : ∀ x ∈ offloadNeeds base, x.Holds j s s') :
    Same (j - base) (offloadAt E s) (offloadAt E s') := by
  unfold offloadNeeds at required
  obtain ⟨claim, rest⟩ := List.forall_mem_cons.mp required
  obtain ⟨rounds, rest⟩ := List.forall_mem_append.mp rest
  obtain ⟨final, _⟩ := List.forall_mem_cons.mp rest
  simp only [offloadAt, stage3Path, firstIn_congr (claim.of_values le).1]
  apply Same.recv
  obtain ⟨close, full⟩ := roundsFrom_agree rounds (j - base) (by omega)
  refine plainPath_agree _ 1 _ (by rw [length_roundsFrom]; exact close) fun ge => ?_
  rw [length_roundsFrom] at ge
  rw [firstIn_congr (final.of_values (by omega)).1]
  exact ⟨full ge, Same.refl _ _⟩

theorem localPath_same (l : Fin 6) (required : ∀ x ∈ needs l, x.Holds j s s') :
    Same j (localPath E pub s l) (localPath E pub s' l) := by
  refine pathAt_same E pub l (fold24 l) _ _ _ _ _ (fun base le rest => ?_) required
  unfold trailing
  unfold trailingNeeds at rest
  split_ifs at rest ⊢
  · exact offloadSame E le rest
  · exact Same.refl _ _
  · exact tensorAt_same E le rest

theorem localPath_core (groups : pub.groups = pub'.groups) (setup : pub.setupRows = pub'.setupRows)
    (same : core s = core s') (l : Fin 6) :
    localPath E pub s l = localPath E pub' s' l := by
  have stage : ∀ level F, stage2In pub s level F = stage2In pub' s' level F := by
    intro level F
    rw [stage2In_core pub same]
    have data : dataIn pub s' level = dataIn pub' s' level := by
      funext run
      simp only [dataIn, groups, setup]
    unfold stage2In
    rw [data]
  have recorded := core_recorded same
  have integers := core_integers same
  have rounds : ∀ key n, roundsFrom s key n = roundsFrom s' key n := fun key n => by
    simp only [roundsFrom, recorded]
  have first : ∀ key, firstIn s key = firstIn s' key := fun key => by
    simp only [firstIn, recorded]
  have product : ∀ level n, productFrom s level n = productFrom s' level n := fun level n => by
    funext x
    simp only [productFrom, rounds, first, recorded]
  have closing : ∀ level F bin n after, closingAt E pub s level F bin n after =
      closingAt E pub' s' level F bin n after := fun level F bin n after => by
    simp only [closingAt, rounds, first, stage]
  have last : ∀ level F sq bin n after, lastAt E pub s level F sq bin n after =
      lastAt E pub' s' level F sq bin n after := fun level F sq bin n after => by
    funext claim
    simp only [lastAt, closing, rounds, first, integers]
  simp only [localPath, pathAt, trailing, offloadAt, tensorAt, product, last, first, recorded, rounds]

theorem localCells_core (groups : pub.groups = pub'.groups) (setup : pub.setupRows = pub'.setupRows)
    (same : core s = core s') (k : ℕ) :
    localCells E pub s k = localCells E pub' s' k := by
  simp only [localCells, localPath_core E groups setup same]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localPath_same
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localPath_core
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localCells_core

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
