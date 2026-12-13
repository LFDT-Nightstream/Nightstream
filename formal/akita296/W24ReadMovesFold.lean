import W24ReadMovesPaths

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {k : ℕ}
local notation "Reads" => ReadPath E pub proof messages

def arities (F : Fold) := (productStages F.logBasis).map Prod.fst

def leafAt (k : ℕ) (F : Fold) := k + 3 + (arities F).length * (F.vars+1)

def binaryAt (k : ℕ) (F : Fold) :=
  if F.euclidean then leafAt k F + 1 + F.vars + 1 else leafAt k F + F.vars

def batchAt (k : ℕ) (F : Fold) := binaryAt k F + F.compressed.toNat

def endAt (k : ℕ) (F : Fold) := batchAt k F + 1 + F.vars

structure ReadFold (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) (r : Replayer) (l : ℕ) (F : Fold) : Prop where
  alpha : readValue E pub proof messages k E = some (wordsIn r l F).alpha.into
  tau₀ : readValue E pub proof messages (k+1) (Fin F.vars → E) =
    some (listFn F.vars ((wordsIn r l F).tau0.map Ext.into))
  tau₁ : readValue E pub proof messages (k+2) (Fin F.batch → E) =
    some (listFn F.batch ((wordsIn r l F).tau1.map Ext.into))
  products : ProductsRead E pub proof messages F.vars (k+3) (wordsIn r l F).stages
  leaf : F.euclidean = false → ReadRounds E pub proof messages (leafAt k F) F.vars
    (roundsIn r ⟨l, "range.leaf", none⟩)
  norm : F.euclidean = true →
    readValue E pub proof messages (leafAt k F) E = some (normsIn r l).merge.into ∧
    ReadRounds E pub proof messages (leafAt k F + 1) F.vars (normsIn r l).rounds ∧
    readValue E pub proof messages (leafAt k F + 1 + F.vars) E = some (normsIn r l).eta.into
  binary : F.compressed = true → readValue E pub proof messages (binaryAt k F) E = some (wordsIn r l F).binary.into
  batch : readValue E pub proof messages (batchAt k F) E = some (wordsIn r l F).batch.into
  fused : ReadRounds E pub proof messages (batchAt k F + 1) F.vars (wordsIn r l F).rounds

variable {r : Replayer} {l : ℕ} {F : Fold} (h : ReadFold E pub proof messages k r l F)
  (setup : Array Fq)

private theorem lastAt : k + 3 + (wordsIn r l F).stages.length * (F.vars+1) = leafAt k F := by
  simp [leafAt, arities, wordsIn, productsIn]

include h

private theorem plainTree (route : F.euclidean = false) (tail : List Move)
    (after : Reads (binaryAt k F) tail) :
    Reads (k+3) (treePath (Ext.into (E := E))
      (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ F.logBasis))
        (roundsIn r ⟨l, "range.leaf", none⟩) (wordsIn r l F).image)
      (wordsIn r l F).stages 1 (fun _ => Ext.one) ((wordsIn r l F).point F.low) Ext.zero ++
      match rangeRun (2 ^ F.logBasis) (wordsIn r l F).stages (roundsIn r ⟨l, "range.leaf", none⟩)
          (wordsIn r l F).image ((wordsIn r l F).point F.low) with
      | none => []
      | some _ => tail) := by
  refine h.products.tree _ (leafRun (rangeLeaf (2 ^ F.logBasis))
    (roundsIn r ⟨l, "range.leaf", none⟩) (wordsIn r l F).image) _ _ _ _
    (fun o => match o with | none => [] | some _ => tail) rfl ?_
  intro a w q v
  rw [lastAt, leafPath, List.append_assoc]
  apply (h.leaf route).eqCode
  rw [binaryAt, ite_eq_right (by simp [route])] at after
  split
  · trivial
  · exact after

theorem ReadFold.root (route : F.euclidean = false)
    (stage3 : ReadRounds E pub proof messages (endAt k F) 20 (roundsIn r ⟨l, "stage3", none⟩)) :
    Reads k (offloadPathIn E pub r l F setup F.vars F.batch) := by
  refine ⟨h.alpha, h.tau₀, h.tau₁, ?_⟩
  apply plainTree h route
  apply readBin h.binary
  refine ⟨h.batch, h.fused.plain _ _ ?_⟩
  rw [ReadPath, ReadPath]
  split
  · trivial
  · exact stage3.plain _ _ (by trivial)

theorem ReadFold.fold : Reads k (foldPathIn E pub r l F setup F.vars F.batch) := by
  unfold foldPathIn
  split
  · rename_i route
    obtain ⟨merge, rounds, eta⟩ := h.norm route
    let W := wordsIn r l F
    let N := normsIn r l
    let tail := Move.draw (N.eta.into : E) :: binPath F.compressed (W.binary.into : E) ++
      Move.draw (W.batch.into : E) :: fusedPath E (stage2In pub r l F).fused W.rounds (finishIn setup r l F)
    have after : Reads (leafAt k F + 1 + F.vars) tail := by
      refine ⟨eta, ?_⟩
      rw [← show binaryAt k F = leafAt k F + 1 + F.vars + 1 by rw [binaryAt, ite_eq_left route]]
      exact readBin h.binary ⟨h.batch, h.fused.plain _ _ (by trivial)⟩
    refine ⟨h.alpha, h.tau₀, h.tau₁, ?_⟩
    refine h.products.tree _ (normRun (leafDegree F.logBasis) F.limit N.energy N.merge N.rounds
      N.virtual W.image) _ _ _ _ (fun o => match o with | none => [] | some _ => tail) rfl ?_
    intro a w q v
    rw [lastAt, normPath, List.cons_append, ReadPath]
    by_cases fits : N.energy ≤ F.limit
    · rw [ite_eq_left fits, List.cons_append, ReadPath, List.append_assoc]
      refine ⟨merge, rounds.plain _ _ ?_⟩
      split
      · trivial
      · exact after
    · have bad : ¬ energyFits N.energy F.limit = true := by simp [energyFits, fits]
      rw [ite_eq_right fits, normRun, ite_eq_right bad]
      trivial
  · rename_i route
    refine ⟨h.alpha, h.tau₀, h.tau₁, ?_⟩
    apply plainTree h (Bool.eq_false_iff.mpr route)
    exact readBin h.binary ⟨h.batch, h.fused.plain _ _ (by trivial)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ReadFold.root
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ReadFold.fold

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
