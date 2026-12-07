import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Walk
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Sampling

/-! # Resampling the six initial rate vectors conditional on a fresh capacity profile -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialResample
open CheckpointInitialWalk CheckpointPermutation CheckpointFinalBlock RoK RoK.PermutationWalk
  Finset Fintype Equiv InteractiveGame
open scoped BigOperators
local notation "Q" => Params.v1Modulus
abbrev Completion (h : History) (x : Block) (cs : Profile) :=
  {p : Perm Block // Agrees p h ∧ profile p x = cs}
abbrev Reference (h : History) (x : Block) (cs : Profile) := {p : Completion h x cs // rates p.val x = 0}

def move (cs : Profile) (a b : Rates) (p : Perm Block) : Perm Block := (RateSwap.relabel cs a b).permCongr p

theorem conjugate_back {S : Type} (p e f : Perm S) (inverse : f = e.symm) :
    f.permCongr (e.permCongr p) = p := by
  rw [inverse,←Equiv.permCongr_symm]
  exact e.permCongr.symm_apply_apply p

theorem revert_move (cs : Profile) (a b : Rates) (p : Perm Block) : move cs b a (move cs a b p) = p :=
  conjugate_back p (RateSwap.relabel cs a b) (RateSwap.relabel cs b a) (RateSwap.reversed cs a b)

variable {h : History} {x : Block} {cs : Profile}
theorem move_read (ok : FreshProfile h x cs) (p : Completion h x cs) (b : Rates) :
    let a := rates p.val x
    let q := move cs a b p.val
    Agrees q h ∧ profile q x = cs ∧ rates q x = b := by
  intro a q
  let e := RateSwap.relabel cs a b
  have fx : e x = x := RateSwap.fixed _ _ _ _ ok.initial
  have agree := RateSwap.agrees_congr e p.val h p.property.1 (fun z hz =>
    ⟨RateSwap.fixed _ _ _ _ (fun i => (ok.history i z hz).1), RateSwap.fixed _ _ _ _ (fun i => (ok.history i z hz).2)⟩)
  have listed := RateSwap.walk_congr e p.val x 6
  rw [fx,observed p.val x,p.property.2] at listed
  change walk q x 6 = (follows cs a).map e at listed
  have points := (path_list (n := 6) q x).trans listed
  rw [follows,List.map_ofFn] at points
  have pair (i : Fin 6) : path q x i = (b i,cs i) :=
    (congrFun (List.ofFn_injective points) i).trans (RateSwap.selected _ ok.distinct a b i)
  exact ⟨agree,funext fun i => congrArg Prod.snd (pair i),funext fun i => congrArg Prod.fst (pair i)⟩

def reset (ok : FreshProfile h x cs) (p : Completion h x cs) (b : Rates) : Completion h x cs :=
  ⟨move cs (rates p.val x) b p.val,(move_read ok p b).1,(move_read ok p b).2.1⟩

theorem restored (ok : FreshProfile h x cs) (p : Completion h x cs) (b : Rates) :
    reset ok (reset ok p b) (rates p.val x) = p := by
  apply Subtype.ext
  change move cs (rates (reset ok p b).val x) (rates p.val x) (move cs (rates p.val x) b p.val) = p.val
  rw [show rates (reset ok p b).val x = b from (move_read ok p b).2.2,revert_move]

def separate (ok : FreshProfile h x cs) : Completion h x cs ≃ Reference h x cs × Rates where
  toFun p := (⟨reset ok p 0,(move_read ok p 0).2.2⟩,rates p.val x)
  invFun z := reset ok z.1.val z.2
  left_inv p := restored ok p 0
  right_inv z := by
    obtain ⟨p,b⟩ := z
    refine Prod.ext (Subtype.ext ?_) ((move_read ok p.val b).2.2)
    change reset ok (reset ok p.val b) 0 = p.val
    exact (congrArg (reset ok (reset ok p.val b)) p.property.symm).trans (restored ok p.val b)

open scoped Classical in
theorem independent (ok : FreshProfile h x cs) (stat : Completion h x cs → ℝ) :
    (𝔼 p : Completion h x cs, stat p) =
      𝔼 ref : Reference h x cs, 𝔼 b : Rates, stat ((separate ok).symm (ref,b)) := by
  classical
  let instRef : Fintype (Reference h x cs) := inferInstance
  let e := separate ok
  rw [Fintype.expect_equiv e stat (fun pair => stat (e.symm pair)) (fun p => congrArg stat (e.symm_apply_apply p).symm),
    ←univ_product_univ,expect_product]

def withRates (ok : FreshProfile h x cs) (p : Completion h x cs) (b : Rates) :=
  let e := separate ok
  e.symm ((e p).1,b)

theorem realized (ok : FreshProfile h x cs) (p : Completion h x cs) (b : Rates) :
    let q := withRates ok p b
    Agrees q.val h ∧ profile q.val x = cs ∧ rates q.val x = b :=
  move_read ok ((separate ok p).1.val) b

def codec : Fin ((Q^12)^6) ≃ Rates :=
  finFunctionFinEquiv.symm.trans (Equiv.piCongrRight fun _ => finFunctionFinEquiv.symm)

def sample (slack : ℕ) (bits : Fin (sampleWidth ((Q^12)^6) slack) → Bool) : Rates :=
  codec (modSample (by decide +kernel) _ bits)

theorem sample_bias (slack : ℕ) (test : Rates → ℝ) (lo : ∀ v, 0 ≤ test v) (hi : ∀ v, test v ≤ 1) :
    |(𝔼 bits, test (sample slack bits)) - (𝔼 v, test v)| ≤ 1/2^slack := by
  have bound := modSample_bias (by decide +kernel : 0 < (Q^12)^6) slack (fun i => test (codec i))
    (fun i => lo _) (fun i => hi _)
  dsimp only at bound
  rw [Equiv.sum_comp codec test] at bound
  simpa only [Fintype.expect_eq_sum_div_card,Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat,sample] using bound

theorem replacement (ok : FreshProfile h x cs) (p : Completion h x cs) (slack : ℕ) (bits) :
    let q := withRates ok p (sample slack bits)
    Agrees q.val h ∧ walk q.val x 6 = follows cs (sample slack bits) := by
  obtain ⟨agree,cap,rate⟩ := realized ok p (sample slack bits)
  exact ⟨agree,by rw [observed,cap,rate]⟩

end ProtogaLattice.Exec.IVC.CheckpointInitialResample
