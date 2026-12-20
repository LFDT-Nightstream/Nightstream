import W24CanonicalCells
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalCells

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

abbrev sk := (skeleton (layout24 0 0)).zipIdx

def first (l : Fin 6) := ![76, 151, 224, 311, 396, 474] l

def bound (l : Fin 6) := ![149, 223, 310, 395, 473, 567] l

def last (l : Fin 6) := ![468, 679, 953, 1206, 1512, 1577] l

def fused (l : Fin 6) := fusedIndex (layout24 0 0) l

def held (c c' : ℕ) (keys : List Replay.Key) : Bool :=
  decide (c ≤ c') && frees ((sk.take c').drop c) keys []

def offloadNeeds (base : ℕ) : List Need :=
  .values base ⟨0, "stage3.setup_claim", none⟩ ::
    (roundNeeds base ⟨0, "stage3", none⟩ 20 ++
      [.values (base + 20) ⟨0, "stage3.prefix_evaluation", none⟩])

def trailingNeeds (l : Fin 6) : ℕ → List Need :=
  if l.val = 0 then offloadNeeds else if l.val = 1 then fun _ => []
  else tensorNeeds l ((fold24 l).vars - 1)

def needs (l : Fin 6) : List Need :=
  let F := fold24 l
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
  held (fused l) (last l) (foldKeys l (fold24 l)) &&
  (foldRounds l (fold24 l)).all (fun k => checkRounds k (fold24 l).vars (fused l) (last l)) &&
  (decide (l.val ≤ 1) ||
    checkRounds ⟨l + 1, "tensor.sumcheck", none⟩ ((fold24 l).vars - 1) (last l) (last l))

theorem checkRoot :
    held (fused 0) (last 0) [⟨0, "stage3.setup_claim", none⟩, ⟨0, "stage3.prefix_evaluation", none⟩] = true ∧
    checkRounds ⟨0, "stage3", none⟩ 20 (fused 0) (last 0) = true := by decide +kernel

theorem checkedFold (l : Fin 6) : checkFold l = true := by
  fin_cases l <;> decide +kernel

theorem lastBound : ∀ l : Fin 6, 75 ≤ first l ∧ bound l < 568 ∧ index (bound l) ≤ last l := by
  decide +kernel

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.checkRoot
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.checkedFold
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.lastBound

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
