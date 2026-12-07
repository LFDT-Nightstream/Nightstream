import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.Orbit

/-!
# Probability of losing capacity freshness at a terminal group
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOrbit

open RoK RoK.PermutationWalk Finset

def outputs (q : Equiv.Perm State) (x : State) : Vector State 38 :=
  ⟨(walk q x 38).toArray,by simp [walk_length]⟩

def profile (q : Equiv.Perm State) (x : State) (i : Fin 38) : Capacity := ((outputs q x).get i).2

theorem separated_iff (q : Equiv.Perm State) (h : History) (x : State) (unseen : x ∉ h.map Prod.fst) :
    Separated h x (walk q x 38) ↔ Clean h x (profile q x) := by
  have listed : List.ofFn (outputs q x).get = walk q x 38 := by
    rw [AkitaSharedPoolCost.words_of_get]
    simp [outputs,Vector.toList]
  have caps : (walk q x 38).map Prod.snd = List.ofFn (profile q x) := by
    rw [← listed,List.map_ofFn]
    rfl
  constructor
  · rintro ⟨distinct,new⟩
    rw [caps] at distinct
    have mem (i : Fin 38) : (outputs q x).get i ∈ walk q x 38 := by
      rw [← listed]; exact List.mem_ofFn.mpr ⟨i,rfl⟩
    exact ⟨unseen,List.nodup_ofFn.mp distinct,fun i => (new _ (mem i)).1,fun i => (new _ (mem i)).2⟩
  · intro clean
    refine ⟨caps ▸ List.nodup_ofFn.mpr clean.distinct,?_⟩
    intro y hy
    rw [← listed] at hy
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hy
    exact ⟨clean.initial i,clean.previous i⟩

theorem state_dimensions : Fintype.card Rate = 2^1088 ∧ Fintype.card State = 2^1600 := by
  have byte : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  have rate : Fintype.card Rate = 2^1088 := by
    rw [Fintype.card_fun,Fintype.card_fin,byte,show 256 = 2^8 by decide,← pow_mul]
  have cap : Fintype.card Capacity = 2^512 := by
    rw [Fintype.card_fun,Fintype.card_fin,byte,show 256 = 2^8 by decide,← pow_mul]
  exact ⟨rate,by rw [Fintype.card_prod,rate,cap,← pow_add]⟩

theorem loss (h : History) (x : State) (unseen : x ∉ h.map Prod.fst) :
    (Nat.card {q : Equiv.Perm State // Agrees q h ∧ ¬ Clean h x (profile q x)} : ℚ) ≤
      permEscapeSum (fun k => (2*k+1)*2^1088) (2^1600) (dom h).card 38 *
        Nat.card {q : Equiv.Perm State // Agrees q h} := by
  simpa only [separated_iff _ h x unseen,state_dimensions.1,state_dimensions.2] using
    collision_loss h x unseen 38

theorem escape_bound (r c d n : ℕ) (rate : 0 < r) (capacity : 2 ≤ c) (room : d+n ≤ r) :
    permEscapeSum (fun k => (2*k+1)*r) (r*c) d n ≤ ((n^2+2*d*n : ℕ) : ℚ) / (c-1 : ℕ) := by
  calc
    _ ≤ ∑ j ∈ range n, ((2*j+1+2*d : ℕ) : ℚ) / (c-1 : ℕ) := by
      unfold permEscapeSum
      apply sum_le_sum
      intro j hj
      have index : j < n := mem_range.mp hj
      have small : r*(c-1) ≤ r*c-d-j := by rw [Nat.mul_sub_one]; omega
      have positive : (0 : ℚ) < (r*(c-1) : ℕ) := by exact_mod_cast Nat.mul_pos rate (by omega)
      have term := div_le_div_of_nonneg_left (Nat.cast_nonneg ((2*(d+j)+1)*r) : (0:ℚ) ≤ _)
        positive (by exact_mod_cast small : ((r*(c-1) : ℕ):ℚ) ≤ (r*c-d-j : ℕ))
      apply term.trans_eq
      rw [show 2*(d+j)+1=2*j+1+2*d by omega,Nat.mul_comm r (c-1),Nat.cast_mul,Nat.cast_mul]
      exact mul_div_mul_right _ _ (by exact_mod_cast rate.ne')
    _ = _ := by rw [← sum_div,← Nat.cast_sum,sum_range_two_mul_add_one_add]

set_option exponentiation.threshold 1600 in
theorem history_loss (h : History) (x : State) (unseen : x ∉ h.map Prod.fst)
    (room : (dom h).card+38 ≤ 2^1088) :
    (Nat.card {q : Equiv.Perm State // Agrees q h ∧ ¬ Clean h x (profile q x)} : ℚ) ≤
      ((1444+76*(dom h).card : ℕ) : ℚ) / (2^512-1 : ℕ) * Nat.card {q : Equiv.Perm State // Agrees q h} := by
  apply (loss h x unseen).trans
  apply mul_le_mul_of_nonneg_right _ (Nat.cast_nonneg _)
  have states : (2:ℕ)^1088 * 2^512=2^1600 := by rw [← pow_add]
  have linear (d : ℕ) : 2*d*38=76*d := by omega
  simpa only [states,show 38^2=1444 by decide,linear]
    using escape_bound (2^1088) (2^512) (dom h).card 38 (Nat.pow_pos (by decide))
      (show 2^1 ≤ (2:ℕ)^512 from Nat.pow_le_pow_right (by decide) (by decide)) room

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOrbit
