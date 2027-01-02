import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp

/-!
# The reference application has one witness a state

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "An honest adversary within
the query bound". The rows of Poseidon2's permutation fix every column that the permutation
allocates, so a block built from it has one valid witness at each state.

* `perm_columns`: where the permutation's rows hold, S-box `j`'s column holds the seventh power
  of that S-box's input on the run on the inputs' values.
* `chainApp_witness_unique`: **a valid witness of the reference block at `z` is
  `chainApp.witness z`.**
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 Fin.CommRing

section Perm

variable {q : ℕ} [NeZero q] {P : Poseidon2.Params} {xs : List (Lin q)} {n : ℕ} {env : Env q}

/-- **The permutation's rows fix its columns**: where they hold, column `n + j` holds the
seventh power of S-box `j`'s input on the run on the inputs' values. -/
theorem perm_columns (hα : P.alpha = 7) (h : RowsHold env (permRows P xs n)) {j : ℕ}
    (hj : j < (permRun P xs n).inputs.length) :
    env (n + j) = (traceRun P (xs.map (·.eval env))).2.getD j 0 ^ 7 := by
  have hT := tracks_of_sbox (P := P) (xs := xs) (n := n) (env := env)
    (R := P.fullRounds + P.partialRounds) hα (fun k hk ht i hi => ?_) _ le_rfl
  · have hrow := (sboxRow_iff _ _ env).mp
      (h _ (List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩))
    rw [hrow, ← getD_map_zero (e := fun f : Lin q => f.eval env) (Lin.eval_zero env)]
    exact congrArg (fun l => l.getD j 0 ^ 7) hT.2.1
  · obtain ⟨hlt, hev⟩ := permRun_input hk ht hi
    have hrow := (sboxRow_iff _ _ env).mp (h _ (List.mem_map.mpr ⟨_, List.mem_range.mpr hlt, rfl⟩))
    rw [hev] at hrow
    rw [← hrow, Nat.add_assoc]

end Perm

local notation "Q" => Params.v1Modulus

/-- The reference circuit's input forms read the state's columns and nothing else of a block's
assignment. -/
theorem chainForms_eval (z : Fin 4 → Fin Q) (ω : Fin (4 + chainApp.block.k) → Fin Q) :
    (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q)).map
        (·.eval (chainApp.block.env z ω)) =
      List.ofFn z ++ List.replicate 12 0 := by
  simp only [chainForms, List.map_append, List.map_ofFn, List.map_replicate, Lin.eval_zero]
  congr 1
  refine congrArg List.ofFn (funext fun j => ?_)
  show (Lin.var (1 + j.val) : Lin Q).eval (chainApp.block.env z ω) = z j
  rw [Lin.eval_var, Block.env_state]

/-- **The reference block has one valid witness at each state**: a witness of a step from `z`
is `chainApp.witness z`, the next state and then the seventh powers of the permutation's 150
S-boxes. -/
theorem chainApp_witness_unique (z : Fin 4 → Fin Q) (ω : Fin (4 + chainApp.block.k) → Fin Q)
    (h : chainApp.block.valid z ω) : ω = chainApp.witness z := by
  have hrows : RowsHold (chainApp.block.env z ω)
      (rows chainApp.ops ++ (List.finRange 4).map chainApp.outRow) := h
  rw [rowsHold_append] at hrows
  have hperm : RowsHold (chainApp.block.env z ω)
      (permRows Poseidon2.v1 (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q))
        (1 + 4 + 4)) := by
    rw [← rows_perm]
    exact hrows.1
  have h4 : 4 ∣ (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q)).length := by
    rw [length_chainForms]
    norm_num
  have hin : (permRun Poseidon2.v1 (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q))
      (1 + 4 + 4)).inputs.length = 150 := by
    rw [permRun, (length_permAt Poseidon2.v1 (1 + 4 + 4) h4 _).2.1, length_chainForms]
    exact Poseidon2.sboxCount_v1
  funext j
  by_cases hj : j.val < 4
  · have hs := congrFun (chainApp.block_sound z ω h) ⟨j.val, hj⟩
    have hc := congrFun (chainApp.block_complete z).2 ⟨j.val, hj⟩
    have hjj : Fin.castAdd chainApp.block.k (⟨j.val, hj⟩ : Fin 4) = j := Fin.ext rfl
    simp only [Block.step, hjj] at hs hc
    rw [hs, hc]
  · have hlt : j.val - 4 < (permRun Poseidon2.v1
        (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q)) (1 + 4 + 4)).inputs.length := by
      rw [hin]
      have := j.isLt
      have hk : chainApp.block.k = 150 := rfl
      omega
    have hcol : 1 + 4 + j.val = 1 + 4 + 4 + (j.val - 4) := by omega
    have hω := perm_columns (by rfl : Poseidon2.v1.alpha = 7) hperm hlt
    rw [← hcol, Block.env_witness, chainForms_eval] at hω
    have hw : chainApp.witness z j =
        fill ((perm Poseidon2.v1 (chainForms fun j : Fin 4 => (Lin.var (1 + j.val) : Lin Q))).ops
          (1 + 4 + 4)) (chainApp.startEnv z) (1 + 4 + 4 + (j.val - 4)) := by
      rw [← hcol]
      rfl
    rw [hω, hw, fill_perm_sbox hlt, AppCircuit.startEnv, chainForms_eval]

end ProtogaLattice.Exec.Circuit
