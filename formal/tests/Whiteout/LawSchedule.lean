import tests.Whiteout.PrivateLaw

/-! # Adaptive commitment games under one public setup -/

namespace Whiteout.LawSchedule
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.PrivateLaw `Whiteout.PrivateLaw
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K X Y A S : Type}

private structure Step (K X : Type) where
  real : K → X → Game X
  ideal : K → X → Game X
  cost : K → ℝ
  hides : ∀ k x, Close (real k x) (ideal k x) (cost k)

private def drive (path : List (Step K X)) (choose : Step K X → K → X → Game X)
    (k : K) (start : Game X) :=
  path.foldl (fun g stage => g.bind (choose stage k)) start

private theorem chain (path : List (Step K X)) (k : K) (a b : Game X) {ε : ℝ}
    (hab : Close a b ε) :
    Close (drive path Step.real k a) (drive path Step.ideal k b)
      ((path.map fun s => s.cost k).sum + ε) := by
  induction path generalizing a b ε with
  | nil => simpa only [drive,List.foldl_nil,List.map_nil,List.sum_nil,zero_add] using hab
  | cons s tail ih =>
    have h := hab.bind (e := fun _ => s.cost k) (s.hides k)
    rw [Game.mean_const] at h
    have p := ih _ _ h
    simpa only [drive,List.foldl_cons,List.map_cons,List.sum_cons,add_assoc,add_left_comm] using p

private def loss (path : List (Step K X)) (k : K) :=
  (path.map fun s => s.cost k).sum

private theorem meanLoss (setup : Game K) (path : List (Step K X)) :
    setup.mean (loss path) = (path.map fun s => setup.mean s.cost).sum := by
  symm
  delta loss
  induction path with
  | nil => simp [Game.mean_const]
  | cons s tail ih =>
    simp only [List.map_cons,List.sum_cons,ih]
    simp only [Game.mean,mul_add,Finset.sum_add_distrib]

private def imageStep [AddCommGroup Y] [Fintype Y] [Nonempty S] [Fintype S]
    (hash : A → S → Y) (key : K → A) (msg : K → X → Y) (next : K → X → Y → Game X) :
    Step K X :=
  let noise := fun k => Game.uniform fun s => Game.pure (hash (key k) s)
  { real := fun k x => ((noise k).map fun y => msg k x + y).bind (next k x)
    ideal := fun k x => (Game.uniform Game.pure).bind (next k x)
    cost := fun k => deficit (noise k) (Game.uniform Game.pure)
    hides := fun k x => process (hide_images (noise k) (msg k x) id) (next k x) }

private def Marginal [Fintype A] (setup : Game K) (key : K → A) :=
  ∀ f : A → ℝ, setup.mean (fun k => f (key k)) = average f

private theorem charge [AddCommGroup Y] [Fintype Y] [Nonempty S] [Fintype S] [Fintype A]
    (setup : Game K) (hash : A → S → Y) (key : K → A) (msg : K → X → Y)
    (next : K → X → Y → Game X) {ε : ℝ} (uniformKey : Marginal setup key)
    (small : average (fun a => deficit (Game.uniform fun s => Game.pure (hash a s))
      (Game.uniform Game.pure)) ≤ ε) :
    setup.mean (imageStep hash key msg next).cost ≤ ε := by
  rw [← uniformKey] at small
  exact small

end
end Whiteout.LawSchedule
