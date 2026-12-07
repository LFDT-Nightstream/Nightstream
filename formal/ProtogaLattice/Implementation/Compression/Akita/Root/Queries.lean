import ProtogaLattice.Implementation.Compression.Akita.Pool.Count
import ProtogaLattice.Spec.Compression.Game.Game

/-!
# Adaptive queries for the root check word and the eight candidate words

The comparison experiment draws nine independent u64 words on the first request for an
absorb string and reuses that answer on every repeat. The discrepancy attached to a key is
fixed before sampling. Akita d50f700 checks two low bits before it decodes the challenge pool.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootQueries

open CompressedArgument Compression Compression.Game Compression.Lib AkitaPoolCount Finset
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Reply := Word × Tape
abbrev History := List (Bytes × Reply)

def Reply.bytes (a : Reply) : Bytes := wordBytes 8 a.1.val ++ AkitaPoolCount.bytes a.2

def Hit (diff : Weights) (a : Reply) : Prop :=
  a.1.val % 4 = 0 ∧ ∃ γ, AkitaRootSponge.pool (AkitaPoolCount.bytes a.2) = some γ ∧
    (∃ i, diff i ≠ 0) ∧ AkitaCoefficientPacking.batch γ diff = 0

open Classical in
noncomputable def bad (diff : Weights) : Finset Reply := univ.filter (Hit diff)

theorem grind_density :
    density (univ.filter fun w : Word => w.val % 4 = 0) = 1 / 4 := by
  let embed : Fin (2^62) ↪ Word :=
    ⟨fun n => ⟨4*n.val,by have := n.isLt; change 4*n.val < 2^64; omega⟩,
      fun a b eq => Fin.ext (by have h := congrArg Fin.val eq; change 4*a.val=4*b.val at h; omega)⟩
  have same : (univ.filter fun w : Word => w.val % 4 = 0) = univ.map embed := by
    ext w
    simp only [mem_filter,mem_univ,true_and,mem_map]
    constructor
    · intro mod
      have lt := w.isLt
      change w.val < 2^64 at lt
      exact ⟨⟨w.val/4,by omega⟩,Fin.ext (by change 4*(w.val/4)=w.val; omega)⟩
    · rintro ⟨i,rfl⟩
      change 4*i.val % 4 = 0
      omega
  rw [same,density,card_map,card_univ,Fintype.card_fin,Fintype.card_fin]
  norm_num [Params.v1Modulus]

theorem bad_density (diff : Weights) : density (bad diff) ≤ 1 / (4 * (Params.v1Modulus : ℝ)^2) := by
  classical
  by_cases nz : ∃ i, diff i ≠ 0
  · let b := univ.filter fun t : Tape => ∃ γ, AkitaRootSponge.pool (AkitaPoolCount.bytes t) = some γ ∧
        AkitaCoefficientPacking.batch γ diff = 0
    have prod : bad diff = (univ.filter fun w : Word => w.val % 4 = 0) ×ˢ b := by
      ext a; simp [bad,Hit,b,nz]
    rw [prod,density_product,grind_density]
    calc
      _ ≤ (1/4:ℝ) * (1/(Params.v1Modulus : ℝ)^2) :=
        mul_le_mul_of_nonneg_left (false_density_le diff nz) (by norm_num)
      _ = _ := by ring
  · have empty : bad diff = ∅ := by ext a; simp [bad,Hit,nz]
    rw [empty,density_empty]
    positivity

/-- The caller may stop or choose its next key after seeing every prior key and answer. -/
noncomputable def queries (predict : Bytes → Weights) (ask : History → Option Bytes) : ℕ → History → Game History
  | 0, log => .pure log
  | n+1, log =>
    match ask log with
    | none => .pure log
    | some key =>
      match log.lookup key with
      | some a => queries predict ask n ((key,a)::log)
      | none => .draw Reply (bad (predict key)) (fun a => queries predict ask n ((key,a)::log))

def Clean (predict : Bytes → Weights) (log : History) : Prop :=
  ∀ e ∈ log, ¬ Hit (predict e.1) e.2

theorem avoids (predict : Bytes → Weights) (ask : History → Option Bytes) (q : ℕ) (log : History)
    (clean : Clean predict log) : (queries predict ask q log).Avoids (Clean predict) := by
  induction q generalizing log with
  | zero => exact clean
  | succ q ih =>
    simp only [queries]
    split
    · exact clean
    · rename_i key _
      split
      · rename_i a cached
        have member : (key,a) ∈ log := by
          obtain ⟨pre,post,h,_⟩ := List.lookup_eq_some_iff.mp cached
          rw [h]; simp
        apply ih
        intro e inside
        rcases List.mem_cons.mp inside with rfl | old
        · exact clean _ member
        · exact clean _ old
      · intro a outside
        apply ih
        intro e inside
        rcases List.mem_cons.mp inside with rfl | old
        · simpa [bad] using outside
        · exact clean _ old

theorem cost (predict : Bytes → Weights) (ask : History → Option Bytes) (q : ℕ) (log : History) :
    (queries predict ask q log).CostLe (q * (1/(4*(Params.v1Modulus : ℝ)^2))) := by
  have pos : 0 ≤ 1/(4*(Params.v1Modulus : ℝ)^2) := by positivity
  induction q generalizing log with
  | zero => simp [queries,Game.CostLe]
  | succ q ih =>
    simp only [queries]
    split
    · change 0 ≤ _; positivity
    · rename_i key _
      split
      · exact (ih _).mono (by push_cast; linarith)
      · exact ⟨_, by have h := bad_density (predict key); unfold density at h; push_cast; linarith, fun _ => ih _⟩

theorem any_query (predict : Bytes → Weights) (ask : History → Option Bytes) (q : ℕ) (s : Strategy History) :
    prob s (queries predict ask q []) (fun log => ¬Clean predict log) ≤ q * (1/(4*(Params.v1Modulus : ℝ)^2)) :=
  prob_not_le s _ _ _ (avoids predict ask q [] (by simp [Clean])) (cost predict ask q [])

theorem budget_100 (queries : ℕ) :
    (queries : ℝ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) ≤ 1 / 2^100 ↔ queries < 2^30 := by
  constructor
  · intro h
    by_contra! exceeds
    have floor : (2^30 : ℝ) ≤ queries := by exact_mod_cast exceeds
    norm_num [Params.v1Modulus] at h
    linarith
  · intro h
    have cap : queries ≤ 1073741823 := by omega
    have bound : (queries : ℝ) ≤ 1073741823 := by exact_mod_cast cap
    norm_num [Params.v1Modulus]
    linarith

end ProtogaLattice.Exec.IVC.Lane.AkitaRootQueries
