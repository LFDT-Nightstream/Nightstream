import ProtogaLattice.Proofs.Compression.Batch.Link
import ProtogaLattice.Proofs.Compression.Batch.Circuit

/-! # Gate count for decoding an application witness coordinate -/

namespace ProtogaLattice.RoK.Batch.Gates.Build

open Math Protocols Relations Exec Exec.Circuit Exec.Compress.Lane Finset
open scoped Classical
attribute [local instance high] neZero_64
set_option maxRecDepth 4096

variable {K : Type} {Γ : Wires K}

theorem sum_cost {ι : Type} {n : ℕ} (s : Finset ι) (u : World K → ι → Base)
    (each : ∀ i, Build id Γ (fun ω => u ω i) n) :
    Build id Γ (fun ω => ∑ i ∈ s, u ω i) (s.card*(n+1)) := by
  induction s using Finset.induction_on with
  | empty =>
    simp only [card_empty,Nat.zero_mul,sum_empty]
    exact .fixed 0
  | @insert i s ne ih =>
    simp only [card_insert_of_notMem ne,sum_insert ne,Nat.succ_mul]
    exact (Build.apply .fieldAdd ((each i).pair ih)).pad (by omega)

variable {e : ℕ} {W : World K → Column}

theorem cell_cost (h : Build id Γ W 0) (G : SpanLayout e (2^19) 64) (c : Fin e → Bool) :
    Build id Γ (fun ω => freshZ (ℓ₀ := 6) (ℓ₁ := 19) G (W ω) c) (2^27) := by
  by_cases zero : c = fun _ => false
  · simp only [freshZ,decodeLane,zero,↓reduceIte]
    exact (Build.fixed _).pad (Nat.zero_le _)
  simp only [freshZ,decodeLane,zero,↓reduceIte,negaCoeffRep_coeff]
  refine Build.pad (a := Fintype.card (Fin (2^19)) * (Fintype.card (Fin 64) * (1+1) + 1))
    ?_ (by rw [Fintype.card_fin,Fintype.card_fin]; decide)
  rw [← card_univ,← card_univ]
  apply sum_cost
  intro j
  apply sum_cost
  intro i
  have coeff := (Build.apply .unpack (h.get j)).get i
  exact Build.apply .fieldMul ((Build.fixed _).pair coeff)

theorem column_cost (h : Build id Γ W 0) (L : LaneLayoutC e (2^19) 64) (c : ℕ) :
    Build id Γ (fun ω => column L (W ω) c) (2^27) := by
  unfold column circuitEnv Poseidon2.zAt
  by_cases lt : c + (1+4+4) < 2^e
  · let j : Fin (2^e) := ⟨c+(1+4+4),lt⟩
    have eq (ω) := L.toZ_decodeLaneC (fun k => RqC.ofRq (W ω k)) ((binEquiv e).symm j)
    simp only [Equiv.apply_symm_apply,RqC.toRq_ofRq] at eq
    simp only [dite_eq_left lt]
    convert cell_cost h L.span ((binEquiv e).symm j) using 1
    exact funext eq
  · simp only [dite_eq_right lt]
    exact (Build.fixed _).pad (Nat.zero_le _)

end ProtogaLattice.RoK.Batch.Gates.Build
