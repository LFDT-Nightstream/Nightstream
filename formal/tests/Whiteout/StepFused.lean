import tests.Whiteout.StepPlan
import tests.Whiteout.StepCuts

/-! # Fused integer thresholds and the running response after a prefix of shifts -/

namespace Whiteout.StepFused
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepSpin,`StepFactor,`StepPlan,`StepRange,`StepCuts,
      `CoinGate,`CoinRows,`CoinBudget,`CoinTape,`CoinStage,`LawNonce,`LawTransport,
      `CoinCoefficients,`CoinPeak,`CoinRays] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def initial (x : Space) : Lifts := fun i => 4*(x.1 i / 4)
private def current (w : Witness) (x : Space) (u : Lifts) : Space :=
  (fun i => x.1 i / 4 + u i / 4, shifted (Witness.s w) x.2 u)

private def Prefix (t : Ticket) (n : ℕ) (u : Lifts) : Prop :=
  (∀ i, if i.val < n then u i = (axis t i).val ∨ u i = (axis t i).val - 4 else u i = 0)

private theorem small {t : Ticket} {n : ℕ} {u : Lifts} (h : Prefix t n u) : Short u := by
  intro i
  have e := h i
  rw [abs_le]
  split at e <;> omega

private theorem unvisited {t : Ticket} {n : ℕ} {u : Lifts} (h : Prefix t n u) (i : Index)
    (hi : n ≤ i.val) : u i = 0 := by
  have e := h i
  rw [ite_eq_right (not_lt.mpr hi)] at e
  exact e

private theorem initial_eq {x : Space} (h : Ready x) : initial x = x.1 :=
  funext fun j => (h.1 j).2

private def perLine (w : Witness) (t : Ticket) (n : ℕ) := Coins.g (coins (plan w) (data w)) t n

private theorem gates_at {Y L T : Type} {k : T → ℕ} {target : T → Y → ℝ}
    (p : Plan L k target) (d : Data p) (t : T) (n : ℕ) (hn : n < k t) (x : Y) :
    fields (Coins.g (coins p d) t n x) = cuts (LineInputs.h (Data.line d t n hn x))
      (LineInputs.n (Data.line d t n hn x)) (Plan.steps p t n).residue := by
  delta coins
  dsimp only
  rw [dite_eq_left hn]
  exact build_eq _ _ (line (Data.line d t n hn x)) _ rfl

private theorem fields_eq (w : Witness) (t : Ticket) (n : ℕ) (hn : n < 64) (x : Space) :
    fields (perLine w t n x) = cuts (energy (Witness.s w))
      (numerator (rot (Witness.s w) (idx n)) (idx n) x) (axis t (idx n)) := by
  have e := gates_at (plan w) (data w) t n hn x
  have eq : energy (rot (Witness.s w) (idx n)) = energy (Witness.s w) := by
    delta energy
    rw [diagonal]
  rw [← eq]
  exact e

private def direct (rust : Bool) (w : Witness) (t : Ticket) (x : Space) (u : Lifts) (j : Index) :=
  let s := Witness.s w
  let h := 25256^2 + 16 * gram s 0
  let c := if rust then x.1 else initial x
  let n := fused s (dots s x.2) c u j
  cutsAt h n (if rust then peak h n else centerAt h n) (axis t j)

private theorem direct_eq (rust : Bool) (w : Witness) (t : Ticket) (x : Space) (u : Lifts)
    (n : ℕ) (hn : n < 64) (hu : Prefix t n u) (ready : rust = true → Ready x) :
    fields (perLine w t n (current w x u)) = direct rust w t x u (idx n) := by
  have eq : (idx n).val = n := Nat.mod_eq_of_lt hn
  have hz : ∀ i, idx n ≤ i → u i = 0 :=
    fun i hi => unvisited hu i (by rw [← eq]; exact hi)
  refine (fields_eq w t n hn _).trans ?_
  let c : Lifts := fun i => x.1 i / 4 + u i / 4
  have e := linear_input (Witness.s w) x.2 c u (idx n) hz
  have f : fused (Witness.s w) (dots (Witness.s w) x.2) (fun i => 4*c i) u (idx n) =
      fused (Witness.s w) (dots (Witness.s w) x.2) (initial x) u (idx n) := by
    delta fused initial
    simp only [c,hz _ le_rfl,Int.zero_ediv,add_zero]
  delta current direct
  dsimp only
  rw [e.trans f,gram_zero]
  cases rust
  · rfl
  · simp only [ite_true,initial_eq (ready rfl)]
    exact cuts_eq_peak (fits w x (ready rfl) u (small hu) (idx n)) _

private def scaled (g : Cuts) (p : Words) := p.2.val * g.1 / 2^192
private def borrow (g : Cuts) (p : Words) : ℤ := if scaled g p < g.2.1 then 1 else 0
private def survives (g : Cuts) (p : Words) : Bool :=
  decide (scaled g p < g.2.2.1 ∧ p.1.val < g.2.2.2)

private theorem zero_residue (h n b : ℤ) (p : Words) :
    borrow (cutsAt h n b 0) p = 0 := by
  delta borrow cutsAt oriented
  simp only [Fin.val_zero,Nat.cast_zero,ite_self,tsub_self,Nat.not_lt_zero,ite_false]

end
end Whiteout.StepFused
