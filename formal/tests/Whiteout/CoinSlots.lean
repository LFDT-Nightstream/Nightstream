import tests.Whiteout.CoinPacked
import tests.Whiteout.CoinOracle

/-! # Conditional law of the four reserved fallback slots -/

namespace Whiteout.CoinSlots
open Whiteout.Privacy
open scoped Classical
noncomputable section

run_cmd do
  for m in [`CoinPacked,`CoinBand,`LawNonce,`CoinOracle] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem restrict {I J W : Type} [DecidableEq I] [DecidableEq J]
    [Fintype I] [Fintype J] [Fintype W] [Nonempty W]
    (idx : I → J) (hin : Function.Injective idx) (see : (I → W) → ℝ) :
    average (fun v : J → W => see (v ∘ idx)) = average see := by
  let C := {j : J // j ∉ Set.range idx}
  let split : I ⊕ C ≃ J := (Equiv.sumCongr (Equiv.ofInjective idx hin)
    (Equiv.refl C)).trans (Equiv.sumCompl (· ∈ Set.range idx))
  let cut : (J → W) ≃ (I → W) × (C → W) :=
    (split.symm.arrowCongr (Equiv.refl W)).trans (Equiv.sumArrowEquivProdArrow _ _ _)
  refine (reindex cut (fun x => see x.1)).trans ?_
  rw [split_average]
  exact congrArg average (funext fun i => average_fixed (X := C → W) (see i))

set_option exponentiation.threshold 448

private abbrev Low := Fin (2^384)

variable {n : ℕ} (t u : Fin n → Word)

private abbrev Need := {i : Fin n // band (t i) (u i)}

private def slot (fits : hits t u < 5) (i : Need t u) : Fin (min 4 n) :=
  ⟨gather t u i.val,rank_fits t u i.val i.property fits⟩

private theorem disjoint (fits : hits t u < 5) : Function.Injective (slot t u fits) := by
  intro i j h
  have eq : gather t u i.val = gather t u j.val := congrArg Fin.val h
  apply Subtype.ext
  rcases lt_trichotomy i.val j.val with a|a|a
  · exact False.elim ((rank_mono t u a i.property).ne eq)
  · exact a
  · exact False.elim ((rank_mono t u a j.property).ne eq.symm)

private theorem reserve {W : Type} [Fintype W] [Nonempty W] (fits : hits t u < 5) (see : (Need t u → W) → ℝ) :
    average (fun v : Fin (min 4 n) → W => see (v ∘ slot t u fits)) =
    average (fun v : Fin n → W => see (v ∘ Subtype.val)) :=
  by
    have a := restrict (slot t u fits) (disjoint t u fits) see
    have b := restrict (@Subtype.val (Fin n) (fun i => band (t i) (u i))) Subtype.val_injective see
    exact a.trans b.symm

private def decideAt (v : Fin n → ℕ) (stream : Need t u → Low) (i : Fin n) : Bool :=
  if h : band (t i) (u i) then decide ((u i).val * 2^384 + (stream ⟨i,h⟩).val < v i)
  else decide (u i < t i)

private def packedAt (v : Fin n → ℕ) (stream : Fin n → Low) (i : Fin n) : Bool :=
  decide ((u i).val * 2^384 + (stream i).val < v i)

private theorem same_decisions (fits : hits t u < 5) (v : Fin n → ℕ) (p : Fin n → ℝ)
    (fast : ∀ i, |((t i).val : ℝ) - p i * 2^64| ≤ 14)
    (slow : ∀ i, |(v i : ℝ) / 2^448 - p i| ≤ 1 / 2^189)
    (see : (Fin n → Bool) → ℝ) :
    average (fun buf : Fin (min 4 n) → Low => see (decideAt t u v (buf ∘ slot t u fits))) =
    average (fun stream : Fin n → Low => see (packedAt u v stream)) := by
  refine (reserve (W := Low) t u fits (fun stream => see (decideAt t u v stream))).trans ?_
  apply congrArg average
  funext stream
  apply congrArg see
  funext i
  delta decideAt packedAt
  split
  · rfl
  · next h =>
    have near := proximity (t i) (v i) (p i) (fast i) (slow i)
    exact decide_eq_decide.mpr (fast_iff (t i) (u i) (stream i) (v i) near.1 near.2 h)

end
end Whiteout.CoinSlots
