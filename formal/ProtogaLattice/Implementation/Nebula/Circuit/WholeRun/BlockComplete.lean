import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Block

/-!
# Completeness of the whole-run block

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The converse of
`RunBlock.block_sound`.

* `RunBlock.block_complete`: block words whose steps are valid in turn, step `0` on `z_i`, are the
  words of the block witness `RunBlock.blockWitness`, whose rows hold, with `z_{i+1}` the last
  step's next state.
* `RunBlock.assemble`: the block words of `n` steps' words, each block word read from the first
  step that holds it (`RunBlock.unchain`). `RunBlock.stepOf_assemble`: each step reads its own
  words back when each step's input words are the step before it's output words.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing
open ProtogaLattice.Exec.Memory.MemoryApp (startEnv startEnv_word startEnv_state startEnv_next
  listFC_pre_agree mapOut_pre carryOut_digest etaChallenges_eq etaOf_reads reads_vec)

local notation "Q" => fieldModulus

namespace RunBlock

/-! ### The checks' preconditions -/

section Pre

variable {p : Geometry} {app : PortApp p} {n : ℕ}

theorem wireValues_startEnv {k : ℕ} (hk : k ≤ n - 1) (z z' : Fin 4 → F) {ws : List F}
    {env : Circuit.Env Q} (agree : ∀ i < checksStart p app n, env i = startEnv z z' ws i) :
    wireValues (wire p app n k) env = MemoryApp.wordOf (stepOf p app n ws k) := by
  rw [wireValues_agree (wiresBelow p app n hk) agree]
  funext w
  unfold wireValues wire
  split
  · next hw => rw [Lin.eval_var, startEnv_word, wordOf_stepOf _ _ _ _ _ hw]
  · next hw =>
    rw [Lin.eval_zero]
    exact (List.getD_eq_default _ _ (by rw [stepOf_length]; omega)).symm

theorem pulledValues_startEnv {k : ℕ} (hk : k ≤ n - 1) (z z' : Fin 4 → F) {ws : List F}
    {env : Circuit.Env Q} (agree : ∀ i < checksStart p app n, env i = startEnv z z' ws i) :
    wireValues (pulled p app n k) env = RunApp.view p app (stepOf p app n ws k) := by
  show wireValues (wire p app n k) env ∘ RunWords.pull p app.toAppShape = _
  rw [wireValues_startEnv hk z z' agree]
  rfl

variable (p app n)

/-- The four words of the last step's next state. -/
def stepState (ws : List F) : Fin 4 → F :=
  fun j => (RunApp.step p app [] (stepOf p app n ws (n - 1))).getD j 0

/-- Step `k`'s checks' preconditions, at every start from the checks', on every assignment that
agrees below it with the one the prover starts from, when its words are valid. -/
theorem stepChecks_pre {k : ℕ} (hk : k < n) (z z' : Fin 4 → F) {ws : List F} {zIn : List F}
    (hv : RunApp.valid p app zIn (stepOf p app n ws k)) :
    ∀ c ∈ stepChecks p app n k, ∀ m, checksStart p app n ≤ m → ∀ env' : Circuit.Env Q,
      (∀ i < checksStart p app n, env' i = startEnv z z' ws i) → c.Pre m env' := by
  intro c hc m hm env' agree
  have hk' : k ≤ n - 1 := by omega
  have hw := (pulledBelow p app n hk').mono hm
  have hwv := pulledValues_startEnv hk' z z' agree
  set v := RunApp.view p app (stepOf p app n ws k) with hvdef
  have bv : ∀ bs, blockValues (pulled p app n k) env' bs = bs.map (List.map (Expr.eval v)) :=
    fun bs => by rw [blockValues, hwv]
  have wireVal : ∀ i, (pulled p app n k i).eval env' = v i := fun i => congrFun hwv i
  obtain ⟨rows, appRows, aux⟩ := hv
  have rows' : (StepWitness.ofWords p app.toAppShape v).RunRowsHold zIn := rows
  simp only [stepChecks, List.mem_cons, List.mem_nil_iff, or_false] at hc
  rcases hc with rfl | rfl | rfl
  · refine digestCheck_pre _ _ _ hw (fun k => hw _) ?_
    rw [bv, chainBlocks_values p app.toAppShape v]
    have chain := rows'.chainOps
    rw [carryOut_digest p _ v (show 26 + 3 < 42 by omega), chainLink, digestOfBlocks] at chain
    rw [← chain]
    funext i
    exact (wireVal _).symm
  · refine etaCheck_pre _ _ _ hw (fun k => hw _) ?_
    rw [bv, etaBlocks_values p app.toAppShape v]
    have fresh : etaChallenges (etaInput p app.toAppShape v) =
        (StepWitness.ofWords p app.toAppShape v).freshEta := rows'.freshEta
    rw [etaChallenges_eq, etaOf_reads] at fresh
    intro i
    rw [wireVal, ← reads_vec, congrFun fresh i]
    rfl
  · refine mapOut_pre.mpr (constraintsCircuit_pre _ _ hw ?_)
    rw [hwv]
    refine (RunRows.polyRows_iff p v app).mpr ⟨rows'.toRunPolyRows, aux, ?_⟩
    have appRows' : ConstraintsHold (StepWitness.ofWords p app.toAppShape v).view.env app.rows :=
      appRows
    rwa [env_appVar v fun i hi => view_past _ _ _ hi] at appRows'

/-- Block words whose steps are valid in turn meet every check's precondition, at every start
from the checks', on every assignment that agrees below it with the one the prover starts from. -/
theorem checks_pre (hn : 0 < n) (z : Fin 4 → F) {ws : List F}
    (hv : ∀ k < n, RunApp.valid p app (inputOf p app n z ws k) (stepOf p app n ws k)) :
    ∀ c ∈ checks p app n, ∀ m, checksStart p app n ≤ m → ∀ env' : Circuit.Env Q,
      (∀ i < checksStart p app n, env' i = startEnv z (stepState p app n ws) ws i) →
        c.Pre m env' := by
  intro c hc m hm env' agree
  have below : ∀ i < 9, i < checksStart p app n := fun i hi => by unfold checksStart; omega
  have varBelow : ∀ i < 9, (Lin.var i : Lin Q).DependsBelow m := fun i hi =>
    Lin.dependsBelow_var (by have := below i hi; omega)
  simp only [checks, List.mem_cons] at hc
  rcases hc with rfl | rfl | hc
  · have hw := (wiresBelow p app n (Nat.zero_le _)).mono hm
    refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [blockValues, wireValues_startEnv (Nat.zero_le _) z _ agree, stateBlocks_values]
    have stateIn : squeezeDigest (absorbed [textWords runTag,
        List.ofFn fun k : Fin app.width => MemoryApp.wordOf (stepOf p app n ws 0) (RunWords.appIn p k),
        List.ofFn fun k : Fin 23 => MemoryApp.wordOf (stepOf p app n ws 0) (RunWords.carryIn k)]) =
          z :=
      List.ofFn_injective (by
        have := (hv 0 hn).1.stateIn
        rw [RunApp.appIn_eq, RunApp.runIn_eq, runStateWords, digestWords] at this
        exact this)
    rw [stateIn]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), startEnv_state]
  · have hw := (wiresBelow p app n le_rfl).mono hm
    refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [blockValues, wireValues_startEnv le_rfl z _ agree, stateBlocks_values]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), startEnv_next]
    show _ = (runStateWords _ _).getD k 0
    rw [runStateWords, digestWords, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · obtain ⟨k, hk, hc⟩ := List.mem_flatMap.mp hc
    have hk := List.mem_range.mp hk
    exact stepChecks_pre p app n hk z _ (hv k hk) c hc m hm env' agree

end Pre

/-! ### Completeness -/

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The block witness of block words `ws` from `z_i = z`: `z_{i+1}` the last step's next state,
the words, and the checks' columns as the program fills them. -/
def blockWitness (z : Fin 4 → F) (ws : List F) : Fin (4 + (block p app n).k) → F :=
  fun j => fill ((program p app n).main.ops (checksStart p app n))
    (startEnv z (stepState p app n ws) ws) (5 + j.val)

/-- Block words of the right length whose steps are valid in turn, step `0` on `z_i`, are the
witness words of `blockWitness`, whose rows hold, with `z_{i+1}` the last step's next state. -/
theorem block_complete (hn : 0 < n) (z : Fin 4 → F) {ws : List F}
    (length : ws.length = wordCount p app n)
    (hv : ∀ k < n, RunApp.valid p app (inputOf p app n z ws k) (stepOf p app n ws k)) :
    (block p app n).valid z (blockWitness p app n z ws) ∧
      words p app n (blockWitness p app n z ws) = ws ∧
      ∀ j, (block p app n).step z (blockWitness p app n z ws) j =
        (RunApp.step p app [] (stepOf p app n ws (n - 1))).getD j 0 := by
  have hP : (program p app n).Pre (checksStart p app n) (startEnv z (stepState p app n ws) ws) :=
    listFC_pre_agree _ _ _ (fun c hc m hm => (checks_assumptions p app n c hc m hm).1)
      (checks_pre p app n hn z hv)
  obtain ⟨agree, rows⟩ := (program p app n).complete _ _ (program_assumptions p app n) hP
  set env₁ := fill ((program p app n).main.ops (checksStart p app n))
    (startEnv z (stepState p app n ws) ws)
  have early : ∀ i < checksStart p app n, env₁ i = startEnv z (stepState p app n ws) ws i :=
    fun i hi => agree i (Or.inl hi)
  have start9 : 9 ≤ checksStart p app n := by unfold checksStart; omega
  refine ⟨?_, ?_, fun j => ?_⟩
  · have henv : env₁ = (block p app n).env z (blockWitness p app n z ws) := by
      refine (block p app n).env_eq z _ ?_ (fun j => ?_) (fun j => ?_) fun c hc => ?_
      · rw [early 0 (by omega)]
        rfl
      · rw [early _ (by omega), startEnv_state]
      · rw [show 1 + 4 + j.val = 5 + j.val by omega]
        rfl
      · have hc' : checksStart p app n + width ((program p app n).main.ops (checksStart p app n)) ≤
            c := by
          simp only [Block.width, block, checksStart] at hc ⊢
          omega
        rw [agree c (Or.inr hc')]
        unfold startEnv
        rw [ite_eq_right (show ¬ c = 0 by omega), dite_eq_right (show ¬ c - 1 < 4 by omega),
          dite_eq_right (show ¬ c - 5 < 4 by omega),
          List.getD_eq_default _ _ (by unfold checksStart at hc'; omega)]
    show RowsHold ((block p app n).env z _) (block p app n).rows
    rw [← henv]
    exact rows
  · apply List.ext_getElem (by rw [words_length, length])
    intro k h₁ h₂
    simp only [words, List.getElem_ofFn]
    show env₁ (5 + (4 + k)) = _
    rw [show 5 + (4 + k) = 9 + k by omega,
      early _ (by unfold checksStart; simp [words] at h₁; omega), startEnv_word,
      List.getD_eq_getElem _ _ h₂]
  · show env₁ (5 + j.val) = _
    rw [early _ (by omega), startEnv_next]
    rfl

/-! ### The block words of `n` steps' words -/

/-- The step and the step word that block word `P` reads: a carry or a state from the step it
enters, and the last from the last step; a step's memory or private word from that step. -/
def unchain (P : ℕ) : ℕ × ℕ :=
  if P < 46 + 23 * (n - 1) then
    if P / 23 ≤ n - 1 then (P / 23, P % 23) else (n - 1, 23 + P % 23)
  else if P < RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1) then
    ((P - (46 + 23 * (n - 1))) / (RunWords.memoryCount p - 46),
      46 + (P - (46 + 23 * (n - 1))) % (RunWords.memoryCount p - 46))
  else if P < RunWords.memoryCount p + 2 * app.width + 23 * (n - 1) +
      (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1) then
    if (P - (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1))) /
        app.width ≤ n - 1 then
      ((P - (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1))) /
          app.width, RunWords.memoryCount p +
        (P - (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1))) %
          app.width)
    else (n - 1, RunWords.memoryCount p + app.width +
      (P - (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1))) %
        app.width)
  else
    ((P - (RunWords.memoryCount p + 2 * app.width + 23 * (n - 1) +
        (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1))) / app.aux,
      RunWords.memoryCount p + 2 * app.width + (P - (RunWords.memoryCount p + 2 * app.width +
        23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1))) % app.aux)

/-- The block words of the step words `wit 0, …, wit (n − 1)`: each block word read from the step
that `unchain` names. -/
def assemble (wit : ℕ → List F) : List F :=
  List.ofFn fun P : Fin (wordCount p app n) =>
    MemoryApp.wordOf (wit (unchain p app n P).1) (unchain p app n P).2

theorem div_mod_add_mul {D i k : ℕ} (hi : i < D) : (i + D * k) / D = k ∧ (i + D * k) % D = i :=
  ⟨by rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hi, zero_add],
    by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi]⟩

/-- Step `k`'s word `w` reads from step `k` itself, or it is an output carry or state word that the
next step reads as its input word. -/
theorem unchain_chained {k w : ℕ} (hk : k ≤ n - 1) (hw : w < RunWords.count p app.toAppShape) :
    unchain p app n (RunWords.chained p app.toAppShape n k w) = (k, w) ∨ k + 1 ≤ n - 1 ∧
      ((∃ i < 23, w = RunWords.carryOut i ∧
          unchain p app n (RunWords.chained p app.toAppShape n k w) = (k + 1, RunWords.carryIn i)) ∨
        ∃ i < app.width, w = RunWords.appOut p app.toAppShape i ∧
          unchain p app n (RunWords.chained p app.toAppShape n k w) = (k + 1, RunWords.appIn p i)) := by
  have hM := RunWords.memoryCount_ge p
  obtain ⟨h1, h2, h3, h4, -⟩ := RunWords.chained_le p app.toAppShape hk
  simp only [RunWords.count] at hw
  simp only [RunWords.carryOut, RunWords.carryIn, RunWords.appOut, RunWords.appIn]
  rcases (show w < 23 ∨ 23 ≤ w ∧ w < 46 ∨ 46 ≤ w ∧ w < RunWords.memoryCount p ∨
      RunWords.memoryCount p ≤ w ∧ w < RunWords.memoryCount p + app.width ∨
      RunWords.memoryCount p + app.width ≤ w ∧ w < RunWords.memoryCount p + 2 * app.width ∨
      RunWords.memoryCount p + 2 * app.width ≤ w by omega) with r | r | r | r | r | r
  · rw [show RunWords.chained p app.toAppShape n k w = w + 23 * k by
      unfold RunWords.chained; rw [ite_eq_left (by omega)]]
    unfold unchain
    rw [ite_eq_left (by omega), ite_eq_left (by omega)]
    exact Or.inl (Prod.ext (by omega) (by omega))
  · rw [show RunWords.chained p app.toAppShape n k w = w + 23 * k by
      unfold RunWords.chained; rw [ite_eq_left (by omega)]]
    unfold unchain
    rw [ite_eq_left (by omega)]
    by_cases last : k + 1 ≤ n - 1
    · rw [ite_eq_left (by omega)]
      exact Or.inr ⟨last, Or.inl ⟨w - 23, by omega, by omega, Prod.ext (by omega) (by omega)⟩⟩
    · rw [ite_eq_right (by omega)]
      exact Or.inl (Prod.ext (by omega) (by omega))
  · rw [show RunWords.chained p app.toAppShape n k w =
        w + 23 * (n - 1) + (RunWords.memoryCount p - 46) * k by
      unfold RunWords.chained; rw [ite_eq_right (by omega), ite_eq_left r.2]]
    unfold unchain
    rw [ite_eq_right (by omega), ite_eq_left (by omega),
      show w + 23 * (n - 1) + (RunWords.memoryCount p - 46) * k - (46 + 23 * (n - 1)) =
        (w - 46) + (RunWords.memoryCount p - 46) * k by omega,
      (div_mod_add_mul (show w - 46 < RunWords.memoryCount p - 46 by omega)).1,
      (div_mod_add_mul (show w - 46 < RunWords.memoryCount p - 46 by omega)).2]
    exact Or.inl (Prod.ext rfl (by omega))
  · have t : w + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1) + app.width * k -
        (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1)) =
          (w - RunWords.memoryCount p) + app.width * k := by omega
    have dm := div_mod_add_mul (k := k) (show w - RunWords.memoryCount p < app.width by omega)
    rw [show RunWords.chained p app.toAppShape n k w = w + 23 * (n - 1) +
        (RunWords.memoryCount p - 46) * (n - 1) + app.width * k by
      unfold RunWords.chained
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]]
    unfold unchain
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), t, dm.1, dm.2,
      ite_eq_left hk]
    exact Or.inl (Prod.ext rfl (by omega))
  · have mul : app.width * (k + 1) = app.width * k + app.width := Nat.mul_succ _ _
    have t : w + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1) + app.width * k -
        (RunWords.memoryCount p + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1)) =
          (w - RunWords.memoryCount p - app.width) + app.width * (k + 1) := by omega
    have dm := div_mod_add_mul (k := k + 1)
      (show w - RunWords.memoryCount p - app.width < app.width by omega)
    rw [show RunWords.chained p app.toAppShape n k w = w + 23 * (n - 1) +
        (RunWords.memoryCount p - 46) * (n - 1) + app.width * k by
      unfold RunWords.chained
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]]
    unfold unchain
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), t, dm.1, dm.2]
    by_cases last : k + 1 ≤ n - 1
    · rw [ite_eq_left last]
      exact Or.inr ⟨last, Or.inr ⟨w - RunWords.memoryCount p - app.width, by omega, by omega,
        Prod.ext rfl (by omega)⟩⟩
    · rw [ite_eq_right last]
      exact Or.inl (Prod.ext (by omega) (by omega))
  · have t : w + 23 * (n - 1) + (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1) +
        app.aux * k - (RunWords.memoryCount p + 2 * app.width + 23 * (n - 1) +
          (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1)) =
          (w - RunWords.memoryCount p - 2 * app.width) + app.aux * k := by omega
    have dm := div_mod_add_mul (k := k)
      (show w - RunWords.memoryCount p - 2 * app.width < app.aux by omega)
    rw [show RunWords.chained p app.toAppShape n k w = w + 23 * (n - 1) +
        (RunWords.memoryCount p - 46) * (n - 1) + app.width * (n - 1) + app.aux * k by
      unfold RunWords.chained
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]]
    unfold unchain
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), t, dm.1, dm.2]
    exact Or.inl (Prod.ext rfl (by omega))

/-- Each step reads its own words back from `assemble`, when each step's input carry and state
words are the step before it's output words. -/
theorem stepOf_assemble (wit : ℕ → List F)
    (lengths : ∀ k ≤ n - 1, (wit k).length = RunWords.count p app.toAppShape)
    (link : ∀ k, k + 1 ≤ n - 1 →
      (∀ i < 23, MemoryApp.wordOf (wit (k + 1)) (RunWords.carryIn i) =
        MemoryApp.wordOf (wit k) (RunWords.carryOut i)) ∧
      ∀ i < app.width, MemoryApp.wordOf (wit (k + 1)) (RunWords.appIn p i) =
        MemoryApp.wordOf (wit k) (RunWords.appOut p app.toAppShape i))
    {k : ℕ} (hk : k ≤ n - 1) : stepOf p app n (assemble p app n wit) k = wit k := by
  apply List.ext_getElem (by rw [stepOf_length, lengths k hk])
  intro w h₁ h₂
  rw [stepOf_length] at h₁
  simp only [stepOf, assemble, List.getElem_ofFn]
  rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact RunWords.chained_lt p _ hk h₁),
    List.getElem_ofFn]
  rw [← List.getD_eq_getElem _ 0 h₂]
  show MemoryApp.wordOf _ _ = MemoryApp.wordOf _ _
  rcases unchain_chained p app n hk h₁ with same | ⟨last, ⟨i, hi, rfl, next⟩ | ⟨i, hi, rfl, next⟩⟩
  · rw [same]
  · rw [next]
    exact (link k last).1 i hi
  · rw [next]
    exact (link k last).2 i hi

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
