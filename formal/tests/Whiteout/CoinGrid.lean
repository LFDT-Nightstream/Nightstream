import tests.Whiteout.CoinLog
import tests.Whiteout.CoinFactors

/-! # Sixteen subtract-and-select steps of the Q256 range reduction -/

namespace Whiteout.CoinGrid
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinLog `Whiteout.CoinLog
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

set_option exponentiation.threshold 264

private def reduction : List ℕ := [
  10273402903806887534365939738407689028350805454283513165583727040693754492950003,
  5136701451903443767182969869203844514175402727141756582791863520346877246475001,
  2568350725951721883591484934601922257087701363570878291395931760173438623237500,
  1284175362975860941795742467300961128543850681785439145697965880086719311618750,
  642087681487930470897871233650480564271925340892719572848982940043359655809375,
  321043840743965235448935616825240282135962670446359786424491470021679827904687,
  160521920371982617724467808412620141067981335223179893212245735010839913952343,
  80260960185991308862233904206310070533990667611589946606122867505419956976171,
  40130480092995654431116952103155035266995333805794973303061433752709978488085,
  20065240046497827215558476051577517633497666902897486651530716876354989244042,
  10032620023248913607779238025788758816748833451448743325765358438177494622021,
  5016310011624456803889619012894379408374416725724371662882679219088747311010,
  2508155005812228401944809506447189704187208362862185831441339609544373655505,
  1254077502906114200972404753223594852093604181431092915720669804772186827752,
  627038751453057100486202376611797426046802090715546457860334902386093413876,
  313519375726528550243101188305898713023401045357773228930167451193046706938]

private def step (j : ℕ) := reduction[15-j]?.getD 0

private theorem table : ∀ j ∈ List.range 16,
    step j * 2^15 ≤ gridBase * 2^j ∧
    (gridBase+1) * 2^j ≤ (step j + 1) * 2^15 ∧
    (j < 15 → step (j+1) ≤ 2 * step j + 1) := by decide

private def unit := Real.log 2 * 2^248

private theorem entry (j : ℕ) (h : j < 16) :
    (step j : ℝ) ≤ 2^j * unit ∧ 2^j * unit ≤ step j + 1 := by
  obtain ⟨a,b,_⟩ := table j (List.mem_range.mpr h)
  have lo : (step j : ℝ) * 2^15 ≤ (gridBase : ℝ) * 2^j := by exact_mod_cast a
  have hi : ((gridBase:ℝ)+1) * 2^j ≤ ((step j:ℝ)+1) * 2^15 := by exact_mod_cast b
  obtain ⟨x,y⟩ := bracketing
  rw [div_le_iff₀ (by positivity)] at x
  rw [le_div_iff₀ (by positivity)] at y
  push_cast at y
  delta unit
  have xp := mul_le_mul_of_nonneg_right x (by positivity : (0:ℝ) ≤ 2^j)
  have yp := mul_le_mul_of_nonneg_right y (by positivity : (0:ℝ) ≤ 2^j)
  constructor <;> linarith only [lo,hi,xp,yp]

private def reduce : ℕ → ℕ → ℕ × ℕ :=
  Nat.rec (motive := fun _ => ℕ → ℕ × ℕ) (fun a => (0,a)) fun j recur a =>
    if step j ≤ a then
      let p := recur (a-step j)
      (2^j+p.1,p.2)
    else recur a

private theorem reduce_succ (j : ℕ) (a : ℕ) :
    reduce (j+1) a =
    if step j ≤ a then
      let p := reduce j (a-step j)
      (2^j+p.1,p.2)
    else reduce j a := rfl

private theorem error (n a : ℕ) (h : n ≤ 16) :
    ((reduce n a).1 : ℝ) * unit + (reduce n a).2 - a ∈ Set.Icc (0:ℝ) n := by
  induction n generalizing a with
  | zero => simp [reduce]
  | succ j ih =>
    rw [reduce_succ]
    split
    · next ge =>
      obtain ⟨l,u⟩ := ih (a-step j) (by omega)
      obtain ⟨x,y⟩ := entry j h
      rw [Nat.cast_sub ge] at l u
      simp only [Set.mem_Icc,Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat,Nat.cast_succ]
      constructor <;> linarith
    · obtain ⟨l,u⟩ := ih a (by omega)
      exact ⟨l,u.trans (Nat.cast_le.mpr (Nat.le_succ _))⟩

private theorem residue (n a d : ℕ) (h : n < 16) (lt : a < step n + d) :
    (reduce n a).2 < step 0 + n + d := by
  induction n generalizing a d with
  | zero => simpa [reduce] using lt
  | succ j ih =>
    have h' := (table j (List.mem_range.mpr (show j < 16 by omega))).2.2 (by omega)
    rw [reduce_succ]
    split
    · next ge =>
      have r := ih (a-step j) (d+1) (by omega) (by omega)
      dsimp only
      omega
    · have r := ih a d (by omega) (by omega)
      omega

private theorem size (n a : ℕ) : (reduce n a).1 < 2^n := by
  induction n generalizing a with
  | zero => simp [reduce]
  | succ n ih =>
    rw [reduce_succ,pow_succ]
    split
    · dsimp only
      have := ih (a-step n)
      omega
    · have := ih a
      omega

private theorem top (n a : ℕ) (h : n < 16) (live : a < 2 * step n) :
    (reduce (n+1) a).2 < step 0 + n := by
  rw [reduce_succ]
  split
  · dsimp only
    exact residue n (a-step n) 0 h (by omega)
  · exact residue n a 0 h (by omega)

private theorem tiny (a : ℕ) (live : a < 2 * step 15) :
    ((reduce 16 a).2 : ℝ) / 2^256 ≤ 3/1000 := by
  have u := top 15 a (by decide) live
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have rr : ((reduce 16 a).2:ℝ) ≤ (↑(step 0 + 15 : ℕ) : ℝ) := by exact_mod_cast u.le
  apply le_trans (mul_le_mul_of_nonneg_right rr (by positivity))
  exact_mod_cast (show (step 0 + 15) * 1000 ≤ 3 * 2^256 by decide)

end
end Whiteout.CoinGrid
