import ProtogaLattice.Implementation.Nebula.Circuit.HashChecks
import ProtogaLattice.Implementation.Nebula.Circuit.StepRefinement
import ProtogaLattice.Implementation.Nebula.Circuit.WitnessEncoding
import ProtogaLattice.Implementation.Nebula.Circuit.RowMeaning
import ProtogaLattice.Implementation.Circuits.Assembly.Block

/-!
# The memory blocks' word expressions and their checks' lemmas

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3,
`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7, and
`paper/decisions/DR-037-whole-run-memory.md`. SuperNeo's memory circuit
(`Lifecycle/Nebula/MemoryCircuit.lean` at `4630ccf`) is its witness words, nine sponge children and
the parent rows, for one Nebula step. The whole-run step and close blocks (`WholeRun.RunBlock`,
`WholeRun.CloseBlock`) write the same checks as one block of rows `a · b − c + s⁷ = 0`
(`Circuit.Block`) from the pieces here.

* `MemoryApp.textE`, `MemoryApp.wordsE`, `MemoryApp.opsLanes`, `MemoryApp.scanLanes`: a domain
  tag's words, witness words, and the operation and scan slots' lane bits, as polynomials, with
  their values.
* `MemoryApp.carryIn_digest`, `MemoryApp.carryOut_digest`, `MemoryApp.proposalDigest_eq`: the
  digests the checks absorb, as the model computes them.
* `MemoryApp.etaOf`, `MemoryApp.etaOf_reads`, `MemoryApp.etaChallenges_eq`: the challenges
  squeezed from a transcript state, as `etaChallenges` squeezes them, read from lane 0.
* `MemoryApp.listFC_second`, `MemoryApp.listFC_pre_agree`, `MemoryApp.mapOut_spec`: a list of
  checks' circuits, each starting where the one before it ends.
* `MemoryApp.startEnv`: the assignment the prover starts from, `1`, `z_i`, `z_{i+1}`, the witness
  words, `0` past them.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

/-! ### The block's words -/

namespace MemoryApp

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-! ### The blocks of the checks -/

/-- A text's words as constant polynomials. -/
def textE (text : String) : List Expr := (textWords text).map .const

/-- `n` witness words, word `f k` for the `k`-th. -/
def wordsE (f : ℕ → ℕ) (n : ℕ) : List Expr := List.ofFn fun k : Fin n => Sym.word (f k)

/-- The ops lane bits of all slots. -/
def opsLanes : List Expr := (List.ofFn fun j : Fin p.bOps => Sym.opLane p j.val).flatten

/-- The IS or FS lane bits of all scan slots, slot `j` from word `start j`. -/
def scanLanes (start : ℕ → ℕ) : List Expr :=
  (List.ofFn fun j : Fin p.bScan => Sym.scanLane p (start j.val)).flatten

/-! ### The checks' assumptions -/

/-! ### Values -/

variable {p app n}

theorem textE_values (v : Memory.Env) (text : String) :
    (textE text).map (Expr.eval v) = textWords text := by
  simp [textE, List.map_map, Function.comp_def]

theorem wordsE_values (v : Memory.Env) (f : ℕ → ℕ) (n : ℕ) :
    (wordsE f n).map (Expr.eval v) = List.ofFn fun k : Fin n => v (f k) := by
  simp [wordsE, List.map_ofFn, Function.comp_def, Sym.word]

/-! ### The blocks' values -/

section Values

variable (p) (a : AppShape) (v : Memory.Env)

local notation "W" => StepWitness.ofWords p a v

theorem opsLanes_values : (opsLanes p).map (Expr.eval v) = (W).opsLaneBits := by
  simp only [opsLanes, List.map_flatten, List.map_ofFn, Function.comp_def, StepWitness.opsLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => Sym.eval_opLane p a v j))

theorem carryOut_digest {start : ℕ} (h : start + 3 < 42) :
    StepWitness.carryDigest (W).carryOut start = fun k : Fin 4 => v (Words.carryOut (start + k)) := by
  funext k
  have := k.isLt
  simp only [StepWitness.carryDigest, StepWitness.carryWord, dite_eq_left (show start + k.val < 42 by omega)]
  rfl

theorem carryIn_digest {start : ℕ} (h : start + 3 < 42) :
    StepWitness.carryDigest (W).carryIn start = fun k : Fin 4 => v (Words.carryIn (start + k)) := by
  funext k
  have := k.isLt
  simp only [StepWitness.carryDigest, StepWitness.carryWord, dite_eq_left (show start + k.val < 42 by omega)]
  rfl

theorem proposalDigest_eq {start : ℕ} (h : start + 3 < 8) :
    (W).proposalDigest start = fun k : Fin 4 => v (Words.proposal (start + k)) := by
  funext k
  have := k.isLt
  simp only [StepWitness.proposalDigest, dite_eq_left (show start + k.val < 8 by omega)]
  rfl

end Values

theorem laneReads_succ_succ (s : Poseidon2.State) (k : ℕ) :
    laneReads s (k + 2) = s.getD 0 0 :: laneReads (Poseidon2.permute s) (k + 1) := rfl

/-- The challenges squeezed from a transcript state, as `etaChallenges` squeezes them. -/
def etaOf (s : Poseidon2.State) : Fin 3 → F :=
  let (η0, s) := squeezeF s
  let (η1, s) := squeezeF s
  let (η2, _) := squeezeF s
  ![η0, η1, η2]

theorem etaChallenges_eq (inp : EtaInput Digest) :
    etaChallenges inp = etaOf (absorbed (etaInputBlocks inp)) := rfl

/-- The challenges from a state as its three lane-0 reads. -/
theorem etaOf_reads (s : Poseidon2.State) :
    etaOf s = ![(laneReads s 3).getD 0 0, (laneReads s 3).getD 1 0, (laneReads s 3).getD 2 0] := by
  unfold etaOf squeezeF
  rw [laneReads_succ_succ, laneReads_succ_succ]
  generalize Poseidon2.permute = P
  rfl

/-- Three lane-0 reads as a vector. -/
theorem reads_vec (reads : List F) (k : Fin 3) :
    ![reads.getD 0 0, reads.getD 1 0, reads.getD 2 0] k = reads.getD k 0 := by
  fin_cases k <;> rfl

/-! ### Soundness -/

theorem mapOut_spec {α β : Type} {c : FormalCircuit Q α} {f : α → β} {n : ℕ} {env : Circuit.Env Q} :
    (c.mapOut f).Spec n env ↔ c.Spec n env := Iff.rfl

theorem wordOf_past (ws : List F) {k : ℕ} (hk : ws.length ≤ k) : wordOf ws k = 0 :=
  List.getD_eq_default _ _ hk

variable (p app n)

/-! ### The next state's forms -/

/-- A list's second circuit holds where the first ends. -/
theorem listFC_second {α : Type} (c₁ c₂ : FormalCircuit Q α) (cs : List (FormalCircuit Q α))
    {n : ℕ} {env : Circuit.Env Q} (h : (listFC (c₁ :: c₂ :: cs)).Spec n env) :
    c₂.Spec (c₁.main.next n) env := by
  rw [listFC] at h
  obtain ⟨-, rest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  have rest' := mapOut_spec.mp rest
  rw [listFC] at rest'
  exact ((FormalCircuit.andThen_spec _ _ _ env).mp rest').1

/-! ### The run link's form -/

/-! ### Completeness -/

/-- A list of circuits' precondition, when each circuit's holds at every later start on every
assignment that agrees below `n` with the one it starts from. -/
theorem listFC_pre_agree {α : Type} : ∀ (cs : List (FormalCircuit Q α)) (n : ℕ) (env : Circuit.Env Q),
    (∀ c ∈ cs, ∀ m, n ≤ m → c.Assumptions m) →
    (∀ c ∈ cs, ∀ m, n ≤ m → ∀ env' : Circuit.Env Q, (∀ i < n, env' i = env i) → c.Pre m env') →
      (listFC cs).Pre n env
  | [], _, _, _, _ => trivial
  | c :: cs, n, env, hA, hP => by
    have hc := hP c (List.mem_cons_self ..) n le_rfl env fun _ _ => rfl
    have agree := (c.complete n env (hA c (List.mem_cons_self ..) n le_rfl) hc).1
    refine ⟨hc, listFC_pre_agree cs _ _ (fun c' hc' m hm => hA c' (List.mem_cons_of_mem _ hc') m
      (le_trans (c.le_next n) hm)) fun c' hc' m hm env' agree' => hP c' (List.mem_cons_of_mem _ hc') m
        (le_trans (c.le_next n) hm) env' fun i hi => ?_⟩
    rw [agree' i (lt_of_lt_of_le hi (c.le_next n)), agree i (Or.inl hi)]

/-- The assignment the prover starts from: `1`, `z_i`, `z_{i+1}`, the witness words, `0` past
them. -/
def startEnv (z z' : Fin 4 → F) (ws : List F) : Circuit.Env Q := fun c =>
  if c = 0 then 1
  else if h : c - 1 < 4 then z ⟨c - 1, h⟩
  else if h : c - 5 < 4 then z' ⟨c - 5, h⟩
  else ws.getD (c - 9) 0

theorem startEnv_word (z z' : Fin 4 → F) (ws : List F) (k : ℕ) :
    startEnv z z' ws (9 + k) = ws.getD k 0 := by
  unfold startEnv
  rw [ite_eq_right (show ¬ 9 + k = 0 by omega), dite_eq_right (show ¬ 9 + k - 1 < 4 by omega),
    dite_eq_right (show ¬ 9 + k - 5 < 4 by omega), show 9 + k - 9 = k by omega]

variable {p app n} in
theorem startEnv_state (z z' : Fin 4 → F) (ws : List F) (k : Fin 4) :
    startEnv z z' ws (1 + k.val) = z k := by
  unfold startEnv
  rw [ite_eq_right (show ¬ 1 + k.val = 0 by omega), dite_eq_left (show 1 + k.val - 1 < 4 by omega)]
  congr 1
  exact Fin.ext (by simp)

theorem startEnv_next (z z' : Fin 4 → F) (ws : List F) (k : Fin 4) :
    startEnv z z' ws (5 + k.val) = z' k := by
  unfold startEnv
  rw [ite_eq_right (show ¬ 5 + k.val = 0 by omega), dite_eq_right (show ¬ 5 + k.val - 1 < 4 by omega),
    dite_eq_left (show 5 + k.val - 5 < 4 by omega)]
  congr 1
  exact Fin.ext (by simp)

theorem mapOut_pre {α β : Type} {c : FormalCircuit Q α} {f : α → β} {n : ℕ} {env : Circuit.Env Q} :
    (c.mapOut f).Pre n env ↔ c.Pre n env := Iff.rfl

end MemoryApp

end ProtogaLattice.Exec.Memory
