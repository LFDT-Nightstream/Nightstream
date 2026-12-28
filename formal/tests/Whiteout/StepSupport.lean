import tests.Whiteout.StepRange

/-! # Support of the initial pair and the transport tape -/

namespace Whiteout.StepSupport
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`StepRange,`CoinTape,`CoinVector,`CoinPayload,`CoinCoset,`CoinProposal] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {X Y : Type}

private def Supported (g : Game X) (P : X → Prop) := ∀ t, P (g.out t)

private theorem supported_mean (g : Game X) {P : X → Prop} (h : Supported g P)
    (f k : X → ℝ) (agree : ∀ x, P x → f x = k x) : g.mean f = g.mean k := by
  let : Fintype g.tape := g.finite
  unfold Game.mean
  exact Finset.sum_congr rfl fun t _ => congrArg (g.coins.weight t * ·) (agree _ (h t))

private theorem supported_bind {g : Game X} {k : X → Game Y} {P : X → Prop} {Q : Y → Prop}
    (h : Supported g P) (step : ∀ x, P x → Supported (k x) Q) : Supported (g.bind k) Q :=
  fun t => step _ (h t.1) t.2

private theorem supported_map {g : Game X} {f : X → Y} {P : X → Prop} {Q : Y → Prop}
    (h : Supported g P) (step : ∀ x, P x → Q (f x)) : Supported (g.map f) Q :=
  fun t => step _ (h t.1)

private theorem supported_uniform [Fintype X] [Nonempty X] {k : X → Game Y} {P : Y → Prop}
    (h : ∀ x, Supported (k x) P) : Supported (Game.uniform k) P :=
  fun t => h t.1 t.2

private theorem supported_independent {g : Game X} {P : X → Prop} (h : Supported g P) (n : ℕ) :
    Supported (independent g n) (fun x => ∀ i, P (x i)) := by
  induction n with
  | zero => exact fun _ i => Fin.elim0 i
  | succ n ih =>
    change Supported (g.bind fun x => (independent g n).map (Fin.cons (α := fun _ => X) x)) _
    refine supported_bind h fun x hx => supported_map ih fun xs hs i => ?_
    cases i using Fin.cases with
    | zero => exact hx
    | succ i => exact hs i

private theorem lift_support : Supported drawLift (fun x => |x| ≤ 60 ∧ 4*(x/4) = x) :=
  supported_uniform fun u _ => start_bounds u

private theorem trial_support (m s : ℕ → Digit → ℕ) :
    Supported (trial m s) (fun o => ∀ x, o = some x → |x| ≤ 2^25) := by
  have proposed : Supported proposal (fun k => ∃ u, k = magnitude u) :=
    supported_uniform fun u _ => ⟨u,rfl⟩
  delta trial
  refine supported_bind proposed ?_
  rintro _ ⟨u,rfl⟩
  refine supported_uniform fun w => ?_
  dsimp only
  delta packedDraw
  refine supported_uniform fun hi => supported_uniform fun rest => ?_
  have small := fits u (digit w)
  intro _ x hx
  dsimp only [Game.pure] at hx
  split at hx
  · obtain rfl := Option.some.inj hx
    rw [abs_le]
    omega
  · contradiction

private theorem payload_support : Supported drawPayload (fun x => |x| ≤ 2^25) := by
  intro t
  exact trial_support _ _ t.val _ (Option.some_get t.property).symm

private theorem pair_support : Supported initialPair Ready := by
  delta initialPair
  refine supported_bind (supported_independent lift_support 64) fun c hc => ?_
  exact supported_map (supported_independent payload_support 1410304) fun z hz => ⟨hc,hz⟩

private theorem ready (m : ℕ) :
    Supported (sampleTape m) (fun x => Ready x.1 ∧ x.2.length = m) := by
  induction m with
  | zero =>
    change Supported (initialPair.map fun p => (p,([] : List Words))) _
    exact supported_map pair_support fun p hp => ⟨hp,rfl⟩
  | succ m ih =>
    change Supported ((sampleTape m).bind fun c => words.map fun w => (c.1,c.2 ++ [w])) _
    refine supported_bind ih fun c hc => ?_
    have all_words : Supported words (fun _ => True) := fun _ => trivial
    exact supported_map all_words fun w _ => ⟨hc.1,by simp [hc.2]⟩

end
end Whiteout.StepSupport
