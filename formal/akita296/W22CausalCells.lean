import W22NativeReadsSlots
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalCells

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.W22.Native.CausalCells

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Fresh24.W24Link.Work (state)

noncomputable section

abbrev sk := (skeleton (layout22 0 0)).zipIdx

def first (l : Fin 6) := start l.castSucc + 1

def bound (l : Fin 6) := start l.succ

def last (l : Fin 6) := ![314, 459, 724, 1029, 1332, 1397] l

def fused (l : Fin 6) := fusedIndex (layout22 0 0) l

def held (c c' : ℕ) (keys : List Replay.Key) : Bool :=
  decide (c ≤ c') && frees ((sk.take c').drop c) keys []

def trailingNeeds (l : Fin 6) : ℕ → List Need :=
  if l.val ≤ 1 then fun _ => [] else tensorNeeds l ((fold22 l).vars - 1)

def needs (l : Fin 6) : List Need :=
  let F := fold22 l
  pathNeeds l F.euclidean F.compressed F.vars
    ((productStages F.logBasis).map Prod.fst).zipIdx (trailingNeeds l)

def checkNeed (a L : ℕ) : Need → Bool
  | .values from_ key => held (index (a + from_)) L [key]
  | .value from_ key i =>
    (drawnCount key (sk.take (index (a + from_)))).any fun n => decide (i+1 ≤ n)

def endAt (key : Replay.Key) (n : ℕ) := sk.findIdx fun x => isEndOf key n x.1

def checkRounds (key : Replay.Key) (n c L : ℕ) : Bool :=
  (sk[endAt key n]?).any (fun x => isEndOf key n x.1) && decide (endAt key n < c) &&
    decide (c ≤ L) && frees (sk.take (endAt key n)) [] [key] &&
    held (endAt key n) L (⟨key.level, key.site ++ ".point", none⟩ ::
      (List.range n).map fun r => ⟨key.level, key.site ++ ".round", some r⟩) &&
    (drawnCount ⟨key.level, key.site ++ ".point", none⟩ (sk.take (endAt key n)) == some n)

def checkFold (l : Fin 6) : Bool :=
  held (fused l) (last l) (foldKeys l (fold22 l)) &&
  (foldRounds l (fold22 l)).all (fun k => checkRounds k (fold22 l).vars (fused l) (last l)) &&
  (decide (l.val ≤ 1) ||
    checkRounds ⟨l + 1, "tensor.sumcheck", none⟩ ((fold22 l).vars - 1) (last l) (last l))

theorem checkedFold (l : Fin 6) : checkFold l = true := by
  fin_cases l <;> decide +kernel

theorem lastBound : ∀ l : Fin 6, 71 ≤ first l ∧ bound l < 507 ∧ index (bound l) ≤ last l := by
  decide +kernel

#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.checkedFold
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.lastBound

end
end ProtogaLattice.Akita.W22.Native.CausalCells
