import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Snapshot
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Layout

/-!
# Equality of packed update witnesses across column exponents
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Layout

open CompilerModel Circuit
attribute [local instance] fact_nonSquare_v1

theorem positive_column {w head n d : ℕ} {ss : List Span} (pos : d < (spanPlace w head ss n).2) :
    n < head+ss.length := by
  rcases spanPlace_cases (Nat.zero_lt_of_lt pos) with h | ⟨_,s,hs,_⟩
  · omega
  · have bound := (List.getElem?_eq_some_iff.mp hs).1
    omega

theorem packed {e f m N w head q : ℕ} [NeZero N] [Fact q.Prime] (ss : List Span)
    (left : head+ss.length ≤ 2^e) (right : head+ss.length ≤ 2^f)
    (x : Fin (2^e) → Fin q) (y : Fin (2^f) → Fin q)
    (same : ∀ (i : Fin (2^e)) (j : Fin (2^f)), i.val=j.val → x i=y j) :
    (spanLayoutC e m N w head ss).encodeLaneC x = (spanLayoutC f m N w head ss).encodeLaneC y := by
  funext k
  apply congrArg RqC.ofFn
  funext t
  simp only [spanLayoutC,spanOwner]
  generalize spanFind w head ss (k.val*N+t.val) = found
  cases found with
  | none => rfl
  | some pair =>
    rcases pair with ⟨n,i⟩
    by_cases owns : (spanPlace w head ss n).1+i = k.val*N+t.val ∧ i < (spanPlace w head ss n).2 ∧
        (spanPlace w head ss n).1+(spanPlace w head ss n).2 ≤ m*N
    · have col := positive_column owns.2.1
      have le : n<2^e := col.trans_le left
      have lt : n<2^f := col.trans_le right
      simp only [dite_eq_left le,dite_eq_left lt,ite_eq_left owns,Equiv.apply_symm_apply,
        spanWidth,show x ⟨n,le⟩ = y ⟨n,lt⟩ from same _ _ rfl]
    · by_cases le : n<2^e <;> by_cases lt : n<2^f <;> simp only [le,lt,dite_true,dite_false,ite_eq_right owns]

theorem occupied (c : Configuration) : v1LaneFirstColumn+c.spans.length ≤ 2^c.ℓz := by
  rw [c.fits.2.2.1]
  exact ((v1LaneFits_iff_first c.h8 _ _).mp c.fits).2.1

def publicState (c : Configuration) (env : Env Params.v1Modulus) : Fin 8 → F := c.lane.dk.cs.pubOf (ccsOf env)

theorem public_words (a b : Configuration) (env : Env Params.v1Modulus) :
    publicState a env = publicState b env := by
  funext i
  have small : i.val < 8 := i.isLt
  have h := a.h8
  have g := b.h8
  simp only [publicState,FqCCS.pubOf,dite_eq_left (show i.val+1<2^a.ℓz by omega),dite_eq_left (show i.val+1<2^b.ℓz by omega)]
  rfl

theorem write (a b : Configuration) (ss : a.spans=b.spans) (env : Env Params.v1Modulus) :
    a.lane.lay.encodeLaneC (ccsOf env) = b.lane.lay.encodeLaneC (ccsOf env) := by
  change (spanLayoutC a.ℓz (2^19) 64 41 v1LaneFirstColumn a.spans).encodeLaneC _ =
    (spanLayoutC b.ℓz (2^19) 64 41 v1LaneFirstColumn b.spans).encodeLaneC _
  rw [← ss]
  apply packed _ (occupied a) (ss ▸ occupied b)
  intro i j eq
  simp only [ccsOf,eq]

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Layout
