import ProtogaLattice.Implementation.Nebula.Circuit.JointDigest
import ProtogaLattice.Implementation.Nebula.Circuit.BlockProgram

/-!
# A block of joint memory equations and authenticated openings

DR-038. The first nine columns are the constant and the input and output digests.
All checks use the same private words. Hash targets name columns before the scratch space.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open Circuit

local notation "Q" => fieldModulus

structure HashCheck where
  domain : ℕ
  words : List Expr
  target : Fin 4 → ℕ

structure Bundle where
  count : ℕ
  equations : List Expr
  hashes : List HashCheck

namespace Bundle

variable (b : Bundle)

def wire (i : ℕ) : Lin Q := if i < b.count then .var (9 + i) else 0

def hashCircuit (h : HashCheck) : FormalCircuit Q Unit :=
  jointDigestCheck b.wire h.domain h.words (fun k => .var (h.target k))

def checks : List (FormalCircuit Q Unit) :=
  ((constraintsCircuit b.wire b.equations).mapOut fun _ => ()) :: b.hashes.map b.hashCircuit

def program := listFC b.checks

def block : Block Q 4 :=
  ⟨b.count + width (b.program.main.ops (9 + b.count)), rows (b.program.main.ops (9 + b.count))⟩

def values (ω : Fin (4 + b.block.k) → F) : Memory.Env :=
  fun i => if h : i < b.count then ω ⟨4 + i, by simp only [block]; omega⟩ else 0

def Holds (z z' : Fin 4 → F) (v : Memory.Env) : Prop :=
  ConstraintsHold v b.equations ∧ ∀ h ∈ b.hashes, ∀ k : Fin 4,
    (digest h.domain (h.words.map (Expr.eval v))).getD k.val 0 =
      MemoryApp.startEnv z z' (List.ofFn fun j : Fin b.count => v j.val) (h.target k)

theorem wire_below : WiresBelow b.wire (9 + b.count) := by
  intro i
  unfold wire
  split
  · exact Lin.dependsBelow_var (by omega)
  · exact Lin.dependsBelow_zero _

variable (targets : ∀ h ∈ b.hashes, ∀ k, h.target k < 9 + b.count)

include targets in
theorem check_assumptions (c : FormalCircuit Q Unit) (hc : c ∈ b.checks)
    (m : ℕ) (hm : 9 + b.count ≤ m) : c.Assumptions m := by
  rcases List.mem_cons.mp hc with rfl | hh
  · exact constraintsCircuit_assumptions _ _ (b.wire_below.mono hm)
  obtain ⟨h,mem,rfl⟩ := List.mem_map.mp hh
  exact jointDigestCheck_assumptions _ _ _ _ (b.wire_below.mono hm)
    fun k => Lin.dependsBelow_var ((targets h mem k).trans_le hm)

include targets in
theorem program_assumptions : b.program.Assumptions (9 + b.count) :=
  (listFC_assumptions (fun _ _ => True) (fun _ _ _ _ _ => trivial) _ _
    fun c hc m hm => ⟨b.check_assumptions targets c hc m hm, trivial⟩).1

theorem wire_env (z : Fin 4 → F) (ω : Fin (4 + b.block.k) → F) :
    wireValues b.wire (b.block.env z ω) = b.values ω := by
  funext i
  unfold wireValues wire values
  split
  · next h =>
    rw [Lin.eval_var]
    have := b.block.env_witness z ω ⟨4+i, by simp only [block]; omega⟩
    rwa [show 1 + 4 + (4 + i) = 9 + i by omega] at this
  · exact Lin.eval_zero _

theorem initial_agree (z : Fin 4 → F) (ω : Fin (4 + b.block.k) → F) (i : ℕ)
    (hi : i < 9 + b.count) : b.block.env z ω i =
      MemoryApp.startEnv z (b.block.step z ω) (List.ofFn fun j : Fin b.count => b.values ω j.val) i := by
  by_cases h : i = 0
  · subst i
    rw [Block.env_zero]
    rfl
  by_cases hs : i < 5
  · let k : Fin 4 := ⟨i-1, by omega⟩
    rw [show i = 1 + k.val by unfold k; simp; omega, Block.env_state, MemoryApp.startEnv_state]
  by_cases hn : i < 9
  · let k : Fin 4 := ⟨i-5, by omega⟩
    rw [show i = 5 + k.val by unfold k; simp; omega, MemoryApp.startEnv_next]
    exact b.block.env_witness z ω (Fin.castAdd b.block.k k)
  let j := i-9
  have hj : j < b.count := by unfold j; omega
  rw [show i = 9 + j by unfold j; omega, MemoryApp.startEnv_word,
    List.getD_eq_getElem _ _ (by simpa using hj), List.getElem_ofFn]
  have hw := congrFun (b.wire_env z ω) j
  simpa [wireValues, wire, hj, Lin.eval_var] using hw

include targets in
theorem sound {z : Fin 4 → F} {ω : Fin (4 + b.block.k) → F} (valid : b.block.valid z ω) :
    b.Holds z (b.block.step z ω) (b.values ω) := by
  have spec := b.program.sound _ _ (b.program_assumptions targets) valid
  have get := fun c (hc : c ∈ b.checks) => listFC_spec b.checks spec c hc
  constructor
  · obtain ⟨_, h⟩ := get _ (List.mem_cons_self ..)
    have eq := constraintsCircuit_sound b.wire b.equations (MemoryApp.mapOut_spec.mp h)
    rwa [b.wire_env] at eq
  intro h mem k
  obtain ⟨_, ok⟩ := get (b.hashCircuit h) (List.mem_cons_of_mem _ (List.mem_map_of_mem mem))
  have eq := jointDigestCheck_sound b.wire h.domain h.words (fun j => .var (h.target j)) ok
  rw [b.wire_env] at eq
  refine (congrFun eq k).trans ?_
  rw [Lin.eval_var, b.initial_agree z ω _ (targets h mem k)]

variable {z z' : Fin 4 → F} {v : Memory.Env}

include targets in
theorem prepare (zero : ∀ i, b.count ≤ i → v i = 0) (holds : b.Holds z z' v) :
    b.program.Pre (9 + b.count)
      (MemoryApp.startEnv z z' (List.ofFn fun j : Fin b.count => v j.val)) := by
  refine MemoryApp.listFC_pre_agree _ _ _ (b.check_assumptions targets) ?_
  intro c hc m hm env agree
  have hw := b.wire_below.mono hm
  have hv : wireValues b.wire env = v := by
    rw [wireValues_agree b.wire_below agree]
    funext i
    unfold wireValues wire
    split
    · next hi =>
      rw [Lin.eval_var, MemoryApp.startEnv_word, List.getD_eq_getElem _ _ (by simpa using hi),
        List.getElem_ofFn]
    · next hi => rw [Lin.eval_zero, zero i (by omega)]
  rcases List.mem_cons.mp hc with rfl | hh
  · refine MemoryApp.mapOut_pre.mpr (constraintsCircuit_pre _ _ hw ?_)
    rw [hv]
    exact holds.1
  obtain ⟨h, mem, rfl⟩ := List.mem_map.mp hh
  refine jointDigestCheck_pre _ _ _ _ hw
    (fun k => Lin.dependsBelow_var ((targets h mem k).trans_le hm)) ?_
  funext k
  rw [hv, Lin.eval_var, agree _ (targets h mem k)]
  exact holds.2 h mem k

def witness (z z' : Fin 4 → F) (v : Memory.Env) : Fin (4 + b.block.k) → F :=
  let env := MemoryApp.startEnv z z' (List.ofFn fun j : Fin b.count => v j.val)
  fun j => fill (b.program.main.ops (9 + b.count)) env (5 + j.val)

include targets in
theorem complete (zero : ∀ i, b.count ≤ i → v i = 0) (holds : b.Holds z z' v) :
    ∃ ω, b.block.valid z ω ∧ b.block.step z ω = z' ∧ b.values ω = v := by
  let env := MemoryApp.startEnv z z' (List.ofFn fun j : Fin b.count => v j.val)
  obtain ⟨agree,hold⟩ := b.program.complete _ env (b.program_assumptions targets)
    (b.prepare targets zero holds)
  have early : ∀ i < 9 + b.count, fill (b.program.main.ops (9 + b.count)) env i = env i :=
    fun i hi => agree i (.inl hi)
  refine ⟨b.witness z z' v, ?_, ?_, ?_⟩
  · have he : fill (b.program.main.ops (9 + b.count)) env = b.block.env z (b.witness z z' v) := by
      refine b.block.env_eq _ _ ?_ (fun k => ?_) (fun k => ?_) fun i hi => ?_
      · rw [early _ (by omega)]
        rfl
      · rw [early _ (by omega)]
        exact MemoryApp.startEnv_state ..
      · rfl
      · simp only [Block.width, block] at hi
        rw [agree i (.inr (by omega))]
        unfold env MemoryApp.startEnv
        rw [ite_eq_right (show ¬ i = 0 by omega), dite_eq_right (show ¬ i - 1 < 4 by omega),
          dite_eq_right (show ¬ i - 5 < 4 by omega),
          List.getD_eq_default _ _ (by rw [List.length_ofFn]; omega)]
    rw [he] at hold
    exact hold
  · funext k
    change fill _ env (5 + k.val) = _
    rw [early _ (by omega)]
    exact MemoryApp.startEnv_next ..
  · funext i
    unfold values
    split
    · next hi =>
      change fill _ env (5 + (4 + i)) = _
      rw [show 5 + (4 + i) = 9 + i by omega, early _ (by omega)]
      unfold env
      rw [MemoryApp.startEnv_word, List.getD_eq_getElem _ _ (by simpa using hi), List.getElem_ofFn]
    · exact (zero i (by omega)).symm

end Bundle

end ProtogaLattice.Exec.Memory.Joint
