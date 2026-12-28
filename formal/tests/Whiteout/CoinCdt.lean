import tests.Whiteout.CoinWord

/-! # Cumulative threshold scans and variation of their output laws -/

namespace Whiteout.CoinCdt
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinWord `Whiteout.CoinWord
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def passed (cuts : List ℕ) (u : ℕ) := cuts.countP (fun k => decide (k ≤ u))

private theorem rank_le (cuts : List ℕ) (u : ℕ) : passed cuts u ≤ cuts.length :=
  List.countP_le_length

private theorem rank_iff (cuts : List ℕ) (sorted : cuts.Pairwise (· ≤ ·)) (u i : ℕ)
    (hi : i < cuts.length) : passed cuts u ≤ i ↔ u < cuts[i] := by
  induction cuts generalizing i with
  | nil => simp at hi
  | cons a rest ih =>
    obtain ⟨first,tail⟩ := List.pairwise_cons.mp sorted
    by_cases h : a ≤ u
    · have eq : passed (a::rest) u = passed rest u + 1 := by
        rw [passed,List.countP_cons,ite_eq_left (decide_eq_true h),passed]
      cases i with
      | zero => rw [eq,List.getElem_cons_zero]; omega
      | succ i =>
        rw [eq,Nat.succ_le_succ_iff,List.getElem_cons_succ]
        exact ih tail i (by simpa using hi)
    · have eq : passed (a::rest) u = 0 := by
        apply List.countP_eq_zero.mpr
        intro k hk
        apply decide_eq_true_iff.not.mpr
        intro e
        apply h
        apply le_trans _ e
        rcases List.mem_cons.mp hk with rfl | hk
        · exact le_rfl
        · exact first k hk
      have hl : a ≤ (a::rest)[i] := by
        rcases List.mem_cons.mp (List.getElem_mem hi) with h | h
        · exact h.ge
        · exact first _ h
      omega

private def scan (N : ℕ) [NeZero N] (cuts : List ℕ) : Game ℕ :=
  Game.uniform fun i : Fin N => Game.pure (passed cuts i.val)

private def cdf (g : Game ℕ) (i : ℕ) :=
  g.mean fun x => if x ≤ i then 1 else 0

private theorem scan_cdf {N : ℕ} [NeZero N] (cuts : List ℕ) (sorted : cuts.Pairwise (· ≤ ·))
    (i : ℕ) (hi : i < cuts.length) (hk : cuts[i] ≤ N) :
    cdf (scan N cuts) i = (cuts[i] : ℝ) / N := by
  rw [cdf,scan,Game.mean_uniform,average,Fintype.card_fin]
  refine congrArg (fun x : ℝ => x / N) (Eq.trans ?_ (uniformCut hk))
  apply Finset.sum_congr rfl
  intro u _
  rw [Game.mean_pure]
  exact if_congr (rank_iff cuts sorted u i hi) rfl rfl

private theorem telescope (f : ℕ → ℝ) (n k : ℕ) (h : k ≤ n) :
    f k = f n + ∑ i ∈ Finset.range n, (if k ≤ i then (1 : ℝ) else 0) * (f i - f (i+1)) := by
  induction n with
  | zero => simp [Nat.eq_zero_of_le_zero h]
  | succ n ih =>
    by_cases hk : k ≤ n
    · rw [Finset.sum_range_succ, ite_eq_left hk]
      linarith [ih hk]
    · have z : ∀ i ∈ Finset.range (n+1), (if k ≤ i then (1 : ℝ) else 0) * (f i - f (i+1)) = 0 := by
        intro i hi
        rw [ite_eq_right (show ¬ k ≤ i by have := Finset.mem_range.mp hi; omega),zero_mul]
      rw [Finset.sum_eq_zero z,add_zero,show k = n + 1 by omega]

private theorem mean_cdf (g : Game ℕ) (n : ℕ) (bounded : ∀ t, g.out t ≤ n) (f : ℕ → ℝ) :
    g.mean f = f n + ∑ i ∈ Finset.range n, cdf g i * (f i - f (i+1)) := by
  rw [← g.mean_const (f n)]
  simp only [cdf,Game.mean,Finset.sum_mul]
  rw [Finset.sum_comm (s := Finset.range n),← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro t _
  simp only [mul_assoc,← Finset.mul_sum,← mul_add]
  exact congrArg (g.coins.weight t * ·) (telescope f n _ (bounded t))


private theorem error_bound (g h : Game ℕ) (n : ℕ)
    (bg : ∀ t, g.out t ≤ n) (bh : ∀ t, h.out t ≤ n) :
    Close g h (∑ i ∈ Finset.range n, |cdf g i - cdf h i|) := by
  intro f hf
  rw [mean_cdf g n bg,mean_cdf h n bh,add_sub_add_left_eq_sub,← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [← sub_mul,abs_mul]
  apply mul_le_of_le_one_right (abs_nonneg _)
  rw [abs_sub_le_iff]
  exact ⟨(sub_le_self _ (hf _).1).trans (hf _).2,(sub_le_self _ (hf _).1).trans (hf _).2⟩

private theorem scan_error {N : ℕ} [NeZero N] (cuts : List ℕ) (sorted : cuts.Pairwise (· ≤ ·))
    (range : ∀ k ∈ cuts, k ≤ N) (g : Game ℕ) (bounded : ∀ t, g.out t ≤ cuts.length)
    (ε : ℝ) (rounded : ∀ i (hi : i < cuts.length), |(cuts[i] : ℝ) / N - cdf g i| ≤ ε) :
    Close (scan N cuts) g (cuts.length * ε) := by
  have boundedScan : ∀ t, (scan N cuts).out t ≤ cuts.length := fun t => rank_le cuts t.1.val
  intro f hf
  refine (error_bound _ _ _ boundedScan bounded f hf).trans ?_
  rw [← nsmul_eq_mul,← Finset.card_range cuts.length,← Finset.sum_const]
  rw [Finset.card_range]
  apply Finset.sum_le_sum
  intro i hi
  have hi' := Finset.mem_range.mp hi
  rw [scan_cdf cuts sorted i hi' (range _ (List.getElem_mem hi'))]
  exact rounded i hi'

private theorem fold_shift (cuts : List ℕ) (u : ℕ) (x : ℤ) :
    cuts.foldl (fun v t => v + 4 * (if u < t then 0 else 1)) x =
      x + 4 * (passed cuts u : ℤ) := by
  induction cuts generalizing x with
  | nil => simp [passed]
  | cons t ts ih =>
    rw [List.foldl_cons, ih, passed, passed, List.countP_cons]
    by_cases h : u < t
    · rw [ite_eq_left h,ite_eq_right (by simp [not_le.mpr h])]
      simp
    · rw [ite_eq_right h,ite_eq_left (decide_eq_true (le_of_not_gt h))]
      omega

-- akita-params/src/zk/transport/tables.rs:9–40, little-endian Q192 START_CDT.
private def startCuts : List ℕ := [
  0x000000000000000000000000000000000000000014b15e07,
  0x000000000000000000000000000000000002720d4ee4d7a1,
  0x0000000000000000000000000000001b37f8a207be3b5243,
  0x000000000000000000000000006f72708ef87361aac1b226,
  0x0000000000000000000000a7df31f124a102e06216a5cb94,
  0x0000000000000000005d0648f1ab9645bdb246e739ecdaf3,
  0x0000000000000012f6d9630fc5253ab0da42229850a58068,
  0x0000000000016c20ea594966fa1f44c13732d9c7570fb7b5,
  0x000000000a0c9e19926274b765c7b426d40cd0386cedb52f,
  0x0000001a228d979268b9d58890f6588c77c0067aa756171a,
  0x0000190b8bf0235b641f4d9f9211b937f26052cfac7b3810,
  0x0008de57fc86ef83ee1c9248f679b3da823fd06c74eb0ed6,
  0x012b506bdfebbe89927c21d79b83100ed67565248a0fdad5,
  0x0efdaa861667e3982958fddd143bfa8962286e33c9cbf76d,
  0x4cef759ced11872f01fb94c23fff74eebe02195db7ad89af,
  0xb3108a6312ee78d0fe046b3dc0008b1141fde6a248527651,
  0xf1025579e9981c67d6a70222ebc405769dd791cc36340893,
  0xfed4af94201441766d83de28647ceff1298a9adb75f0252b,
  0xfff721a80379107c11e36db709864c257dc02f938b14f12a,
  0xffffe6f4740fdca49be0b2606dee46c80d9fad305384c7f0,
  0xffffffe5dd72686d97462a776f09a773883ff98558a9e8e6,
  0xfffffffff5f361e66d9d8b489a384bd92bf32fc793124ad1,
  0xfffffffffffe93df15a6b69905e0bb3ec8cd2638a8f0484b,
  0xffffffffffffffed09269cf03adac54f25bddd67af5a7f98,
  0xffffffffffffffffffa2f9b70e5469ba424db918c613250d,
  0xffffffffffffffffffffff5820ce0edb5efd1f9de95a346c,
  0xffffffffffffffffffffffffff908d8f71078c9e553e4dda,
  0xffffffffffffffffffffffffffffffe4c8075df841c4adbd,
  0xfffffffffffffffffffffffffffffffffffd8df2b11b285f,
  0xffffffffffffffffffffffffffffffffffffffffeb4ea1f9]

private theorem start_range : ∀ k ∈ startCuts, k ≤ 2^192 := by decide

private theorem start_sorted : startCuts.Pairwise (· ≤ ·) := by decide

private def start (u : Fin (2^192)) := startCuts.foldl
  (fun v t => v + 4 * (if u.val < t then (0 : ℤ) else 1)) (-60)

private theorem start_eq (u : Fin (2^192)) : start u = -60 + 4 * (passed startCuts u.val : ℤ) :=
  fold_shift startCuts u.val (-60)

private theorem start_error (g : Game ℕ) (bounded : ∀ t, g.out t ≤ startCuts.length)
    (rounded : ∀ i (hi : i < startCuts.length),
      |(startCuts[i] : ℝ) / (↑(2^192 : ℕ)) - cdf g i| ≤ 1 / 2^193) :
    Close (Game.uniform fun u => Game.pure (start u)) (g.map fun i => -60 + 4 * (i : ℤ))
      (30 * (1 / 2^193)) := by
  intro f hf
  have h := scan_error startCuts start_sorted start_range g bounded _ rounded
    (fun i => f (-60 + 4 * (i : ℤ))) (fun _ => hf _)
  rw [scan,Game.mean_uniform] at h
  rw [Game.mean_uniform,Game.map,Game.mean_bind]
  have eq : (fun u => (Game.pure (start u)).mean f) =
      (fun u : Fin (2^192) => (Game.pure (passed startCuts u.val)).mean
        (fun i => f (-60 + 4 * (i : ℤ)))) := by
    funext u
    rw [Game.mean_pure,Game.mean_pure,start_eq]
  have eq' : (fun i : ℕ => (Game.pure (-60 + 4 * (i : ℤ))).mean f) =
      (fun i : ℕ => f (-60 + 4 * (i : ℤ))) := funext fun _ => Game.mean_pure _ _
  have count : (startCuts.length : ℝ) = 30 := by exact_mod_cast (show startCuts.length = 30 by rfl)
  rw [eq,eq']
  rw [count] at h
  exact h

end
end Whiteout.CoinCdt
