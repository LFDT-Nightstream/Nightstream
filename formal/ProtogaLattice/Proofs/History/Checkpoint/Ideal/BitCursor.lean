import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedEvidence

/-! # Serving a bounded request stream from consecutive pieces of one uniform bit vector -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

namespace Source
variable {C D α : Type} {u v : ℕ}

def splitBits (a b : ℕ) : Word (a+b) ≃ Word a × Word b :=
  (finSumFinEquiv.symm.arrowCongr (Equiv.refl Bool)).trans (Equiv.sumArrowEquivProdArrow _ _ _)

def packetBits (w : ℕ) : (k : ℕ) → Word (w*k) ≃ Packet w k
  | 0 => ⟨fun _ => (),fun _ => Fin.elim0,fun _ => funext fun i => Fin.elim0 i,fun _ => rfl⟩
  | k+1 =>
    (Equiv.cast (congrArg Word (Nat.mul_succ w k |>.trans (Nat.add_comm _ _)))).trans
      ((splitBits w (w*k)).trans ((Equiv.refl _).prodCongr (packetBits w k)))

def pull {X : Type} {w b : ℕ} (decode : Word w ≃ X) (ok : w ≤ b) :
    Word b ≃ X × Word (b-w) :=
  (Equiv.cast (congrArg Word (Nat.add_sub_of_le ok).symm)).trans
    ((splitBits w (b-w)).trans (decode.prodCongr (Equiv.refl _)))

variable (coinCode : Word u ≃ C) (packetCode : Word v ≃ D)

def consume : Source C D α → (b : ℕ) → Word b → Option α
  | .finish x,_,_ => some x
  | .coin next,b,t =>
    if ok : u ≤ b then
      let part := pull coinCode ok t
      consume (next part.1) (b-u) part.2
    else none
  | .packet next,b,t =>
    if ok : v ≤ b then
      let part := pull packetCode ok t
      consume (next part.1) (b-v) part.2
    else none

theorem consume_total (p : Source C D α) (b : ℕ) (fits : p.Fits u v b) (t : Word b) :
    ∃ x, p.consume coinCode packetCode b t = some x ∧ Reachable x p := by
  induction p generalizing b with
  | finish x => exact ⟨x,rfl,rfl⟩
  | coin next ih =>
    obtain ⟨ok,all⟩ := fits
    rw [consume,dite_eq_left ok]
    let part := pull coinCode ok t
    obtain ⟨x,eq,h⟩ := ih part.1 _ (all part.1) part.2
    exact ⟨x,eq,part.1,h⟩
  | packet next ih =>
    obtain ⟨ok,all⟩ := fits
    rw [consume,dite_eq_left ok]
    let part := pull packetCode ok t
    obtain ⟨x,eq,h⟩ := ih part.1 _ (all part.1) part.2
    exact ⟨x,eq,part.1,h⟩

theorem pull_mean {X : Type} [Fintype X] {w b : ℕ} (decode : Word w ≃ X)
    (ok : w ≤ b) (f : X → Word (b-w) → ℝ) :
    (𝔼 t, f (pull decode ok t).1 (pull decode ok t).2) = 𝔼 x, 𝔼 r, f x r := by
  rw [← expect_product',univ_product_univ]
  exact Fintype.expect_equiv (pull decode ok) _ _ (fun _ => rfl)

theorem consume_law [Fintype C] [Fintype D] (p : Source C D α) (b : ℕ)
    (fits : p.Fits u v b) (g : Option α → ℝ) :
    (𝔼 t, g (p.consume coinCode packetCode b t)) = p.law u v (fun a _ => g (some a)) := by
  induction p generalizing b with
  | finish => simp [consume,law]
  | coin next ih =>
    obtain ⟨ok,all⟩ := fits
    simp only [consume,dite_eq_left ok,law]
    rw [pull_mean coinCode ok (fun x r => g ((next x).consume coinCode packetCode _ r))]
    exact expect_congr rfl fun x _ => ih x _ (all x)
  | packet next ih =>
    obtain ⟨ok,all⟩ := fits
    simp only [consume,dite_eq_left ok,law]
    rw [pull_mean packetCode ok (fun x r => g ((next x).consume coinCode packetCode _ r))]
    exact expect_congr rfl fun x _ => ih x _ (all x)

end Source
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
