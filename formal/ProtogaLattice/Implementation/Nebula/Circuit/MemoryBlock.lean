import ProtogaLattice.Implementation.Nebula.Circuit.HashChecks
import ProtogaLattice.Implementation.Nebula.Circuit.RelationSound
import ProtogaLattice.Implementation.Nebula.Circuit.RowMeaning
import ProtogaLattice.Implementation.Circuits.Assembly.Block

/-!
# The memory step as a block of rows, for `n` chained Nebula steps

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7. SuperNeo's memory
circuit (`Lifecycle/Nebula/MemoryCircuit.lean` at `4630ccf`) is its witness words, nine sponge
children and the parent rows, for one Nebula step. Here the same checks are one block of rows
`a · b − c + s⁷ = 0` (`Circuit.Block`) for a state of four words, the state digest, and the block
holds `n` Nebula steps in turn, so that one IVC step proves `n` of them.

* `Words.chained n k w`, `Words.chainCount n`: the block's words. Step `k`'s input carry and input
  state are step `k − 1`'s output carry and output state, on the same words, and within a step the
  words keep their order. With `n = 1` it is one step's layout.
* `wire n k w`: step `k`'s witness word `w`, at local column `9 + Words.chained n k w`, after the
  constant, `z_i` and `z_{i+1}`.
* `checks`: the first step's input state digest against `z_i`, the last step's output state digest
  against `z_{i+1}`, and each step's three record chains against its output carry's seen digests,
  its challenge transcript against its fresh challenge words, and its polynomial rows
  (`Rows.polyRows`) compiled (`constraintsCircuit`). The steps between have no state digest: their
  input words are the words before them.
* `block`: the witness words, then the checks' columns, with the checks' rows.
* `block_sound`: rows that hold make each step's words valid for the step relation, step `0` on
  `z_i` and each later step on the step before it's output state (`MemoryApp.valid`), with
  `z_{i+1}` the last step's step function's value (`MemoryApp.step`).
* `block_refines`: so the block refines the memory application with `n` invocations a witness.
* `block_complete`: every block of words whose steps are valid in turn is the words of a block
  witness whose rows hold.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

/-! ### The block's words -/

namespace Words

variable (p : Geometry) (a : AppShape)

/-- Word `w` of step `k` in a block of `n` chained steps. The block's words are the `n + 1`
carries, then each step's memory words past its two carries, then the `n + 1` application states,
then each step's private words. Step `k`'s input and output carries are carries `k` and `k + 1`,
and its input and output states are states `k` and `k + 1`. -/
def chained (n k w : ℕ) : ℕ :=
  if w < 84 then w + 42 * k
  else if w < memoryCount p then w + 42 * (n - 1) + (memoryCount p - 84) * k
  else if w < memoryCount p + 2 * a.width then
    w + 42 * (n - 1) + (memoryCount p - 84) * (n - 1) + a.width * k
  else w + 42 * (n - 1) + (memoryCount p - 84) * (n - 1) + a.width * (n - 1) + a.aux * k

/-- The words of a block of `n` chained steps: one step's, then each later step's but its input
carry and its input state. -/
def chainCount (n : ℕ) : ℕ := count p a + (n - 1) * (count p a - 42 - a.width)

theorem memoryCount_ge : 112 ≤ memoryCount p := by
  simp only [memoryCount, gatedWt, start, cnt, scanProducts, opsProducts, segBits, tsBits,
    finalStart, initialStart]
  omega

/-- With one step, step `0`'s words are the block's. -/
theorem chained_one (w : ℕ) : chained p a 1 0 w = w := by
  unfold chained
  split_ifs <;> simp

theorem chainCount_one : chainCount p a 1 = count p a := by
  simp [chainCount]

/-- Step `k + 1`'s input carry is step `k`'s output carry. -/
theorem chained_carryIn (n k : ℕ) {i : ℕ} (hi : i < 42) :
    chained p a n (k + 1) (carryIn i) = chained p a n k (carryOut i) := by
  unfold chained carryIn carryOut
  rw [ite_eq_left (by omega), ite_eq_left (by omega)]
  ring

/-- Step `k + 1`'s input state is step `k`'s output state. -/
theorem chained_appIn (n k : ℕ) {i : ℕ} (hi : i < a.width) :
    chained p a n (k + 1) (appIn p i) = chained p a n k (appOut p a i) := by
  have := memoryCount_ge p
  unfold chained appIn appOut
  rw [ite_eq_right (show ¬ memoryCount p + i < 84 by omega),
    ite_eq_right (show ¬ memoryCount p + i < memoryCount p by omega),
    ite_eq_left (show memoryCount p + i < memoryCount p + 2 * a.width by omega),
    ite_eq_right (show ¬ memoryCount p + a.width + i < 84 by omega),
    ite_eq_right (show ¬ memoryCount p + a.width + i < memoryCount p by omega),
    ite_eq_left (show memoryCount p + a.width + i < memoryCount p + 2 * a.width by omega)]
  ring

/-- The product facts the bounds below read, for `k ≤ n − 1`. -/
theorem chained_le {n k : ℕ} (hk : k ≤ n - 1) :
    42 * k ≤ 42 * (n - 1) ∧ (memoryCount p - 84) * k ≤ (memoryCount p - 84) * (n - 1) ∧
      a.width * k ≤ a.width * (n - 1) ∧ a.aux * k ≤ a.aux * (n - 1) ∧
      (n - 1) * (count p a - 42 - a.width) =
        42 * (n - 1) + (memoryCount p - 84) * (n - 1) + a.width * (n - 1) + a.aux * (n - 1) := by
  have := memoryCount_ge p
  refine ⟨Nat.mul_le_mul_left _ hk, Nat.mul_le_mul_left _ hk, Nat.mul_le_mul_left _ hk,
    Nat.mul_le_mul_left _ hk, ?_⟩
  rw [show count p a - 42 - a.width = 42 + (memoryCount p - 84) + a.width + a.aux by
    simp only [count]; omega]
  ring

/-- A step's words lie among the block's. -/
theorem chained_lt {n k w : ℕ} (hk : k ≤ n - 1) (hw : w < count p a) :
    chained p a n k w < chainCount p a n := by
  have := memoryCount_ge p
  obtain ⟨h1, h2, h3, h4, h5⟩ := chained_le p a hk
  unfold chained chainCount
  rw [h5]
  simp only [count] at hw ⊢
  split_ifs <;> omega

/-- Within a step the words keep their order. -/
theorem chained_lt_chained {n k w w' : ℕ} (hk : k ≤ n - 1) (lt : w < w') :
    chained p a n k w < chained p a n k w' := by
  have := memoryCount_ge p
  obtain ⟨h1, h2, h3, h4, -⟩ := chained_le p a hk
  unfold chained
  split_ifs <;> omega

end Words

namespace MemoryApp

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The number of witness words of a block of `n` steps. -/
abbrev wordCount : ℕ := Words.chainCount p app.toAppShape n

/-- Step `k`'s witness word `w` as a form: local column `9 + Words.chained n k w`; `0` past the
step's words. -/
def wire (k w : ℕ) : Lin Q :=
  if w < Words.count p app.toAppShape then .var (9 + Words.chained p app.toAppShape n k w) else 0

/-- Where the checks start: after the witness words. -/
def checksStart : ℕ := 9 + wordCount p app n

theorem wiresBelow {k : ℕ} (hk : k ≤ n - 1) : WiresBelow (wire p app n k) (checksStart p app n) :=
  fun w => by
    unfold wire
    split
    · next hw =>
      exact Lin.dependsBelow_var (by
        have : Words.chained p app.toAppShape n k w < wordCount p app n :=
          Words.chained_lt p app.toAppShape hk hw
        unfold checksStart; omega)
    · exact Lin.dependsBelow_zero _

/-! ### The blocks of the checks -/

/-- A text's words as constant polynomials. -/
def textE (text : String) : List Expr := (textWords text).map .const

/-- `n` witness words, word `f k` for the `k`-th. -/
def wordsE (f : ℕ → ℕ) (n : ℕ) : List Expr := List.ofFn fun k : Fin n => Sym.word (f k)

/-- The blocks of a state digest: the tag, the application words, the carry words. -/
def stateBlocks (appWords carry : ℕ → ℕ) : List (List Expr) :=
  [textE "ProtogaLattice/Nebula/v1/state", wordsE appWords app.width, wordsE carry 42]

/-- The blocks of a chain link: the tag, the index and the previous digest, the packed lanes. -/
def chainBlocks (lane : Lane) (previous : ℕ) (lanes : List Expr) : List (List Expr) :=
  [textE (chainTag lane), Sym.idxEff :: wordsE (fun k => Words.seenPrev (previous + k)) 4,
    Expr.pack lanes]

/-- The ops lane bits of all slots. -/
def opsLanes : List Expr := (List.ofFn fun j : Fin p.bOps => Sym.opLane p j.val).flatten

/-- The IS or FS lane bits of all scan slots, slot `j` from word `start j`. -/
def scanLanes (start : ℕ → ℕ) : List Expr :=
  (List.ofFn fun j : Fin p.bScan => Sym.scanLane p (start j.val)).flatten

/-- The blocks of the challenge transcript. -/
def etaBlocks : List (List Expr) :=
  [textE "ProtogaLattice/Nebula/v1/eta", (digestWords (planDigest p)).map .const, [Sym.cIn 2],
    wordsE Words.proposal 4 ++ wordsE (fun k => Words.carryIn (38 + k)) 4 ++
      wordsE (fun k => Words.proposal (4 + k)) 4]

/-- Step `k`'s checks, in order: its three record chains, its challenge transcript and its
polynomial rows. -/
def stepChecks (k : ℕ) : List (FormalCircuit Q Unit) :=
  [digestCheck (wire p app n k) (chainBlocks .ops 0 (opsLanes p))
      fun i => wire p app n k (Words.carryOut (26 + i)),
    digestCheck (wire p app n k) (chainBlocks .mem 4 (scanLanes p fun j => Words.initial p j 0))
      fun i => wire p app n k (Words.carryOut (30 + i)),
    digestCheck (wire p app n k) (chainBlocks .mem 8 (scanLanes p fun j => Words.final p j 0))
      fun i => wire p app n k (Words.carryOut (34 + i)),
    etaCheck (wire p app n k) (etaBlocks p) fun i => wire p app n k (Words.etaFresh i),
    (constraintsCircuit (wire p app n k) (Rows.polyRows p app)).mapOut fun _ => ()]

/-- The checks, in order: the first step's input state digest, the last step's output state
digest, then each step's checks. With `n = 1` they are one step's seven. -/
def checks : List (FormalCircuit Q Unit) :=
  digestCheck (wire p app n 0) (stateBlocks p app (Words.appIn p) Words.carryIn)
      (fun i => .var (1 + i)) ::
    digestCheck (wire p app n (n - 1)) (stateBlocks p app (Words.appOut p app.toAppShape)
      Words.carryOut) (fun i => .var (5 + i)) ::
    (List.range n).flatMap (stepChecks p app n)

/-- The checks as one program. -/
def program : FormalCircuit Q (List Unit) := listFC (checks p app n)

/-- The block of `n` steps: the witness words, then the checks' columns and rows. -/
def block : Block Q 4 :=
  ⟨wordCount p app n + width ((program p app n).main.ops (checksStart p app n)),
    rows ((program p app n).main.ops (checksStart p app n))⟩

/-- The witness words of a block witness. -/
def words (ω : Fin (4 + (block p app n).k) → F) : List F :=
  List.ofFn fun k : Fin (wordCount p app n) => ω ⟨4 + k.val, by simp only [block]; omega⟩

/-- Step `k`'s witness words in the block's witness words `ws`. -/
def stepOf (ws : List F) (k : ℕ) : List F :=
  List.ofFn fun w : Fin (Words.count p app.toAppShape) =>
    ws.getD (Words.chained p app.toAppShape n k w) 0

/-- Step `k`'s input state in the block's witness words `ws` from `z_i = z`: `z` for step `0`,
and the step before it's output state for each later step. -/
def inputOf (z : Fin 4 → F) (ws : List F) : ℕ → List F
  | 0 => List.ofFn z
  | k + 1 => MemoryApp.step p app [] (stepOf p app n ws k)

theorem stepOf_length (ws : List F) (k : ℕ) :
    (stepOf p app n ws k).length = Words.count p app.toAppShape :=
  List.length_ofFn

theorem wordOf_stepOf (ws : List F) (k : ℕ) {w : ℕ} (hw : w < Words.count p app.toAppShape) :
    wordOf (stepOf p app n ws k) w = ws.getD (Words.chained p app.toAppShape n k w) 0 := by
  unfold wordOf stepOf
  rw [List.getD_eq_getElem _ _ (by simpa using hw), List.getElem_ofFn]

/-- Step `k + 1`'s input words are step `k`'s output words. -/
theorem stepOf_link (ws : List F) (k : ℕ) :
    (decode p app (stepOf p app n ws (k + 1))).appIn = (decode p app (stepOf p app n ws k)).appOut ∧
      (decode p app (stepOf p app n ws (k + 1))).carryIn =
        (decode p app (stepOf p app n ws k)).carryOut := by
  have hc : Words.memoryCount p + 2 * app.width ≤ Words.count p app.toAppShape := by
    simp only [Words.count]; omega
  have hm := Words.memoryCount_ge p
  refine ⟨funext fun i => ?_, funext fun i => ?_⟩
  · have := i.isLt
    show wordOf _ (Words.appIn p i) = wordOf _ (Words.appOut p app.toAppShape i)
    rw [wordOf_stepOf _ _ _ _ _ (by simp only [Words.appIn]; omega),
      wordOf_stepOf _ _ _ _ _ (by simp only [Words.appOut]; omega),
      Words.chained_appIn p _ n k i.isLt]
  · have := i.isLt
    show wordOf _ (Words.carryIn i) = wordOf _ (Words.carryOut i)
    rw [wordOf_stepOf _ _ _ _ _ (by simp only [Words.carryIn]; omega),
      wordOf_stepOf _ _ _ _ _ (by simp only [Words.carryOut]; omega),
      Words.chained_carryIn p _ n k i.isLt]

/-- Step `k + 1`'s input state, the digest of its input words, is step `k`'s output state. -/
theorem inputOf_succ (z : Fin 4 → F) (ws : List F) (k : ℕ) :
    stateWords (List.ofFn (decode p app (stepOf p app n ws (k + 1))).appIn)
      (List.ofFn (decode p app (stepOf p app n ws (k + 1))).carryIn) = inputOf p app n z ws (k + 1) := by
  rw [(stepOf_link p app n ws k).1, (stepOf_link p app n ws k).2]
  rfl

/-- Step `k`'s witness words of a block witness. -/
abbrev stepWords (ω : Fin (4 + (block p app n).k) → F) (k : ℕ) : List F :=
  stepOf p app n (words p app n ω) k

/-! ### The checks' assumptions -/

theorem mem_checks_of_step {k : ℕ} (hk : k < n) {c : FormalCircuit Q Unit}
    (hc : c ∈ stepChecks p app n k) : c ∈ checks p app n :=
  List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, hc⟩))

theorem checks_assumptions : ∀ c ∈ checks p app n, ∀ m, checksStart p app n ≤ m →
    c.Assumptions m ∧ True := by
  intro c hc m hm
  have stateBelow : ∀ i < 9, ∀ k : ℕ, k = i → (Lin.var k : Lin Q).DependsBelow m :=
    fun i hi k hk => Lin.dependsBelow_var (by unfold checksStart at hm; omega)
  refine ⟨?_, trivial⟩
  simp only [checks, List.mem_cons] at hc
  rcases hc with rfl | rfl | hc
  · exact digestCheck_assumptions _ _ _ ((wiresBelow p app n (Nat.zero_le _)).mono hm)
      fun k => stateBelow (1 + k) (by omega) _ rfl
  · exact digestCheck_assumptions _ _ _ ((wiresBelow p app n le_rfl).mono hm)
      fun k => stateBelow (5 + k) (by omega) _ rfl
  · obtain ⟨k, hk, hc⟩ := List.mem_flatMap.mp hc
    have hw := (wiresBelow p app n (show k ≤ n - 1 by have := List.mem_range.mp hk; omega)).mono hm
    have wireBelow : ∀ i, (wire p app n k i).DependsBelow m := hw
    simp only [stepChecks, List.mem_cons, List.mem_nil_iff, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl | rfl
    · exact digestCheck_assumptions _ _ _ hw fun k => wireBelow _
    · exact digestCheck_assumptions _ _ _ hw fun k => wireBelow _
    · exact digestCheck_assumptions _ _ _ hw fun k => wireBelow _
    · exact etaCheck_assumptions _ _ _ hw fun k => wireBelow _
    · exact constraintsCircuit_assumptions _ _ hw

theorem program_assumptions : (program p app n).Assumptions (checksStart p app n) :=
  (listFC_assumptions (fun _ _ => True) (fun _ _ _ _ _ => trivial) _ _
    fun c hc m hm => checks_assumptions p app n c hc m hm).1

/-! ### Values -/

variable {p app n}

theorem words_length (ω : Fin (4 + (block p app n).k) → F) :
    (words p app n ω).length = wordCount p app n :=
  List.length_ofFn

theorem wireValues_env {k : ℕ} (hk : k ≤ n - 1) (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F) :
    wireValues (wire p app n k) ((block p app n).env z ω) = wordOf (stepWords p app n ω k) := by
  funext w
  unfold wireValues wire
  split
  · next hw =>
    have hg : Words.chained p app.toAppShape n k w < wordCount p app n :=
      Words.chained_lt p app.toAppShape hk hw
    rw [Lin.eval_var, wordOf_stepOf _ _ _ _ _ hw, List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    have := (block p app n).env_witness z ω ⟨4 + Words.chained p app.toAppShape n k w, by
      simp only [block]; omega⟩
    rw [show 1 + 4 + (4 + Words.chained p app.toAppShape n k w) =
      9 + Words.chained p app.toAppShape n k w by omega] at this
    rw [this]
    simp only [words, List.getElem_ofFn]
  · next hw =>
    rw [Lin.eval_zero]
    exact (List.getD_eq_default _ _ (by rw [stepOf_length]; omega)).symm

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

theorem stateBlocks_values (app : PortApp p) (f g : ℕ → ℕ) :
    (stateBlocks p app f g).map (List.map (Expr.eval v)) =
      [textWords "ProtogaLattice/Nebula/v1/state", List.ofFn fun k : Fin app.width => v (f k),
        List.ofFn fun k : Fin 42 => v (g k)] := by
  simp only [stateBlocks, List.map_cons, List.map_nil, textE_values, wordsE_values]

theorem chainBlocks_values (lane : Lane) (previous : ℕ) (lanes : List Expr) :
    (chainBlocks lane previous lanes).map (List.map (Expr.eval v)) =
      [textWords (chainTag lane), v Words.idxEff :: List.ofFn fun k : Fin 4 =>
        v (Words.seenPrev (previous + k)), packWords (lanes.map (Expr.eval v))] := by
  simp only [chainBlocks, List.map_cons, List.map_nil, textE_values, wordsE_values,
    Expr.eval_pack]
  rfl

theorem opsLanes_values : (opsLanes p).map (Expr.eval v) = (W).opsLaneBits := by
  simp only [opsLanes, List.map_flatten, List.map_ofFn, Function.comp_def, StepWitness.opsLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => Sym.eval_opLane p a v j))

theorem initialLanes_values :
    (scanLanes p fun j => Words.initial p j 0).map (Expr.eval v) =
      StepWitness.scanLaneBits (W).initial := by
  simp only [scanLanes, List.map_flatten, List.map_ofFn, Function.comp_def,
    StepWitness.scanLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => Sym.eval_initialLane p a v j))

theorem finalLanes_values :
    (scanLanes p fun j => Words.final p j 0).map (Expr.eval v) =
      StepWitness.scanLaneBits (W).final := by
  simp only [scanLanes, List.map_flatten, List.map_ofFn, Function.comp_def,
    StepWitness.scanLaneBits]
  exact congrArg List.flatten (congrArg List.ofFn (funext fun j => Sym.eval_finalLane p a v j))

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

theorem previousDigest_eq {start : ℕ} (h : start + 3 < 12) :
    (W).previousDigest start = fun k : Fin 4 => v (Words.seenPrev (start + k)) := by
  funext k
  have := k.isLt
  simp only [StepWitness.previousDigest, dite_eq_left (show start + k.val < 12 by omega)]
  rfl

theorem proposalDigest_eq {start : ℕ} (h : start + 3 < 8) :
    (W).proposalDigest start = fun k : Fin 4 => v (Words.proposal (start + k)) := by
  funext k
  have := k.isLt
  simp only [StepWitness.proposalDigest, dite_eq_left (show start + k.val < 8 by omega)]
  rfl

/-- The challenge transcript's input of the decoded witness. -/
def etaInput : EtaInput Digest :=
  ⟨planDigest p, ((W).cIn 2).val, (W).proposalDigest 0, StepWitness.carryDigest (W).carryIn 38,
    (W).proposalDigest 4⟩

theorem etaBlocks_values : (etaBlocks p).map (List.map (Expr.eval v)) = etaInputBlocks (etaInput p a v) := by
  simp only [etaBlocks, etaInput, etaInputBlocks, List.map_cons, List.map_nil, textE_values,
    List.map_append, wordsE_values, List.map_map, Function.comp_def, Expr.eval_const, List.map_id',
    Sym.eval_cIn p a v, natWord_of_val, proposalDigest_eq p a v (show 0 + 3 < 8 by omega),
    proposalDigest_eq p a v (show 4 + 3 < 8 by omega), carryIn_digest p a v (show 38 + 3 < 42 by omega),
    digestWords]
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

/-- Step `k`'s checks holding make its words valid for the step relation on any input state that
is the digest of its input words. -/
theorem stepChecks_sound {k : ℕ} (hk : k < n) (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) (zIn : List F)
    (stateIn : stateWords (List.ofFn (decode p app (stepWords p app n ω k)).appIn)
      (List.ofFn (decode p app (stepWords p app n ω k)).carryIn) = zIn) :
    MemoryApp.valid p app zIn (stepWords p app n ω k) := by
  have spec := (program p app n).sound (checksStart p app n) ((block p app n).env z ω)
    (program_assumptions p app n) hv
  have get := fun c (hc : c ∈ stepChecks p app n k) =>
    listFC_spec (checks p app n) spec c (mem_checks_of_step p app n hk hc)
  have hk' : k ≤ n - 1 := by omega
  have hwv : wireValues (wire p app n k) ((block p app n).env z ω) = wordOf (stepWords p app n ω k) :=
    wireValues_env hk' z ω
  have bv : ∀ bs, blockValues (wire p app n k) ((block p app n).env z ω) bs =
      bs.map (List.map (Expr.eval (wordOf (stepWords p app n ω k)))) := fun bs => by
    rw [blockValues, hwv]
  have wireVal : ∀ i, (wire p app n k i).eval ((block p app n).env z ω) =
      wordOf (stepWords p app n ω k) i := fun i => congrFun hwv i
  obtain ⟨m₃, h₃⟩ := get _ (List.mem_cons_self ..)
  obtain ⟨m₄, h₄⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  obtain ⟨m₅, h₅⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))
  obtain ⟨m₆, h₆⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
  obtain ⟨m₇, h₇⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
  set v := wordOf (stepWords p app n ω k) with hvdef
  have cOps := digestCheck_sound _ _ _ h₃
  rw [bv, chainBlocks_values, opsLanes_values p app.toAppShape v] at cOps
  have cInitial := digestCheck_sound _ _ _ h₄
  rw [bv, chainBlocks_values, initialLanes_values p app.toAppShape v] at cInitial
  have cFinal := digestCheck_sound _ _ _ h₅
  rw [bv, chainBlocks_values, finalLanes_values p app.toAppShape v] at cFinal
  have eta := etaCheck_sound _ _ _ h₆
  rw [bv, etaBlocks_values p app.toAppShape v] at eta
  have cons : ConstraintsHold v (Rows.polyRows p app) := by
    have := constraintsCircuit_sound (wire p app n k) (Rows.polyRows p app) (mapOut_spec.mp h₇)
    rwa [hwv] at this
  obtain ⟨poly, aux, appRows⟩ := (Rows.polyRows_iff p v app).mp cons
  have hdec : decode p app (stepWords p app n ω k) = StepWitness.ofWords p app.toAppShape v := rfl
  rw [MemoryApp.valid, hdec]
  rw [hdec] at stateIn
  refine ⟨⟨poly, ?_, ?_, ?_, ?_, stateIn⟩, ?_, aux⟩
  · rw [carryOut_digest p _ v (show 26 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 0 + 3 < 12 by omega), chainLink,
      digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl, cOps]
    funext i
    exact (wireVal _).symm
  · rw [carryOut_digest p _ v (show 30 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 4 + 3 < 12 by omega), chainLink,
      digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl, cInitial]
    funext i
    exact (wireVal _).symm
  · rw [carryOut_digest p _ v (show 34 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 8 + 3 < 12 by omega), chainLink,
      digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl, cFinal]
    funext i
    exact (wireVal _).symm
  · show etaChallenges (etaInput p app.toAppShape v) = _
    rw [etaChallenges_eq, etaOf_reads]
    set S := laneReads (absorbed (etaInputBlocks (etaInput p app.toAppShape v))) 3
    have e0 : S.getD 0 0 = v (Words.etaFresh 0) := (eta 0).trans (wireVal _)
    have e1 : S.getD 1 0 = v (Words.etaFresh 1) := (eta 1).trans (wireVal _)
    have e2 : S.getD 2 0 = v (Words.etaFresh 2) := (eta 2).trans (wireVal _)
    rw [e0, e1, e2]
    funext i
    fin_cases i <;> rfl
  · show ConstraintsHold (StepWitness.ofWords p app.toAppShape v).view.env app.rows
    rw [env_appVar v fun i hi => wordOf_past _ (by rw [stepOf_length]; exact hi)]
    exact appRows

/-- Rows that hold make each step's words valid for the step relation, step `0` on `z_i` and each
later step on the step before it's output state, with `z_{i+1}` the last step's step function's
value. -/
theorem block_sound (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) :
    (∀ k < n, MemoryApp.valid p app (inputOf p app n z (words p app n ω) k) (stepWords p app n ω k)) ∧
      ∀ j, (block p app n).step z ω j =
        (MemoryApp.step p app [] (stepWords p app n ω (n - 1))).getD j 0 := by
  have spec := (program p app n).sound (checksStart p app n) ((block p app n).env z ω)
    (program_assumptions p app n) hv
  have get := fun c (hc : c ∈ checks p app n) => listFC_spec (checks p app n) spec c hc
  obtain ⟨m₁, h₁⟩ := get _ (List.mem_cons_self ..)
  obtain ⟨m₂, h₂⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · refine stepChecks_sound p app n hk z ω hv _ ?_
    cases k with
    | zero =>
      have sIn := digestCheck_sound _ _ _ h₁
      rw [blockValues, wireValues_env (Nat.zero_le _) z ω, stateBlocks_values] at sIn
      have sIn' : squeezeDigest (absorbed [textWords "ProtogaLattice/Nebula/v1/state",
          List.ofFn fun k : Fin app.width => wordOf (stepWords p app n ω 0) (Words.appIn p k),
          List.ofFn fun k : Fin 42 => wordOf (stepWords p app n ω 0) (Words.carryIn k)]) = z := by
        rw [sIn]
        funext i
        rw [Lin.eval_var, (block p app n).env_state z ω i]
      show stateWords _ _ = List.ofFn z
      rw [stateWords, digestWords]
      exact congrArg List.ofFn sIn'
    | succ k => exact inputOf_succ p app n z _ k
  · have sOut := digestCheck_sound _ _ _ h₂
    rw [blockValues, wireValues_env le_rfl z ω, stateBlocks_values] at sOut
    have sOut' : squeezeDigest (absorbed [textWords "ProtogaLattice/Nebula/v1/state",
        List.ofFn fun k : Fin app.width => wordOf (stepWords p app n ω (n - 1))
          (Words.appOut p app.toAppShape k),
        List.ofFn fun k : Fin 42 => wordOf (stepWords p app n ω (n - 1)) (Words.carryOut k)]) =
        (block p app n).step z ω := by
      rw [sOut]
      funext k
      rw [Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app n).k k).val from by simp,
        (block p app n).env_witness z ω]
      rfl
    show _ = (stateWords _ _).getD j 0
    rw [stateWords, digestWords, sOut', List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]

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

/-- Where the second check, `z_{i+1}`'s digest, starts: after the first, `z_i`'s. -/
def nextStart : ℕ :=
  (digestCheck (wire p app n 0) (stateBlocks p app (Words.appIn p) Words.carryIn)
    fun k => .var (1 + k)).main.next (checksStart p app n)

/-- The four forms of `z_{i+1}` on the block's local columns: the lanes of the state that the
second check absorbs the last step's output words into. They read neither state, and the prover's
batches never read `z_{i+1}`, so a prover reads `z_{i+1}` from them once the batches have run. -/
def nextForms (k : Fin 4) : Lin Q :=
  (digestState (wire p app n (n - 1))
    (stateBlocks p app (Words.appOut p app.toAppShape) Words.carryOut) (nextStart p app n)).1 (lane k)

/-- On a witness whose rows hold, the forms give `z_{i+1}`. -/
theorem nextForms_eval (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) (k : Fin 4) :
    (nextForms p app n k).eval ((block p app n).env z ω) = (block p app n).step z ω k := by
  have spec := (program p app n).sound (checksStart p app n) ((block p app n).env z ω)
    (program_assumptions p app n) hv
  rw [program, checks] at spec
  have h₂ := listFC_second _ _ _ spec
  rw [nextForms, nextStart, digestCheck_lanes _ _ _ h₂ k, Lin.eval_var,
    show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app n).k k).val from by simp,
    (block p app n).env_witness z ω]
  rfl

/-! ### The run link's form -/

/-- The state digest of the block's state: its four words. -/
def blockBinding : StateBinding (Fin 3 → F) Digest (Fin app.width → F) (Fin 42 → F) (Fin 4 → F) :=
  ⟨fun s c j => (stateWords (List.ofFn s) (List.ofFn c)).getD j 0, decodeCarry⟩

/-- What a block witness reads as: its `n` steps' words' decodings in turn. -/
def blockRead (ω : Fin (4 + (block p app n).k) → F) :
    MemoryStep (Fin app.width → F) (Fin 42 → F) Digest :=
  MemoryStep.chain (fun k => read p app (stepWords p app n ω k)) (n - 1)

/-- A block's steps in turn hold from a reachable carry with `n ≥ 1` invocations, when each
step holds with one: the chain's input words are step `0`'s, and its output words step
`n − 1`'s. -/
theorem blockRead_holds {σ' : Type} {ctx : Context (Fin 3 → F) Digest}
    {model : Application ctx.plan.toGeometry σ'} {Reach : MemoryCarry → Prop} (hn : 0 < n)
    {f : ℕ → MemoryStep σ' (Fin 42 → F) Digest} {b : StateBinding (Fin 3 → F) Digest σ' (Fin 42 → F) (Fin 4 → F)}
    (holds : ∀ j < n, Reach (b.decode (f j).carryIn) →
      (f j).Holds ctx model b 1 (b.digest (f j).appOut (f j).carryOut) ∧ Reach (b.decode (f j).carryOut))
    (link : ∀ j, (f (j + 1)).input = (f j).output) (reach : Reach (b.decode (MemoryStep.chain f (n - 1)).carryIn)) :
    (MemoryStep.chain f (n - 1)).Holds ctx model b n
        (b.digest (MemoryStep.chain f (n - 1)).appOut (MemoryStep.chain f (n - 1)).carryOut) ∧
      Reach (b.decode (MemoryStep.chain f (n - 1)).carryOut) := by
  have input := MemoryStep.chain_input f (n - 1)
  have output := MemoryStep.chain_output f (n - 1)
  have hcin : (MemoryStep.chain f (n - 1)).carryIn = (f 0).carryIn := congrArg Prod.snd input
  have hcout : (MemoryStep.chain f (n - 1)).carryOut = (f (n - 1)).carryOut := congrArg Prod.snd output
  obtain ⟨h, r⟩ := MemoryStep.chain_holds (ctx := ctx) (app := model) (b := b) (Reach := Reach)
    (n - 1) (f := f) (z := fun k => b.digest (f k).appOut (f k).carryOut)
    (fun j hj r => holds j (by omega) r) (fun j _ => link j) (hcin ▸ reach) (n - 1) le_rfl
  exact ⟨⟨rfl, by rw [h.count]; omega, h.invoke, h.application⟩, hcout ▸ r⟩

/-- The block of `n ≥ 1` steps refines the memory application from the reachable carries with `n`
invocations a witness, in the form that `V1LaneMemory` takes. -/
theorem block_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (hn : 0 < n) :
    Refines (context plan) app.model (blockBinding plan.toGeometry app) n
      (block plan.toGeometry app n).valid (block plan.toGeometry app n).step
      (blockRead plan.toGeometry app n) (Reach plan.toGeometry) where
  start := reach_startCarry
  opens z ω hv := by
    have input := MemoryStep.chain_input (fun k => read plan.toGeometry app
      (stepWords plan.toGeometry app n ω k)) (n - 1)
    have hin : (blockRead plan.toGeometry app n ω).appIn =
        (read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).appIn := congrArg Prod.fst input
    have hcin : (blockRead plan.toGeometry app n ω).carryIn =
        (read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).carryIn := congrArg Prod.snd input
    have opened : List.ofFn z = stateWords
        (List.ofFn (read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).appIn)
        (List.ofFn (read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).carryIn) :=
      (refines plan app valid).opens _ _ ((block_sound _ app n z ω hv).1 0 hn)
    funext j
    show z j = (stateWords _ _).getD j 0
    rw [hin, hcin, ← opened, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  holds z ω hv reach := by
    obtain ⟨sound, step⟩ := block_sound _ app n z ω hv
    obtain ⟨h, r⟩ := blockRead_holds (ctx := context plan) (model := app.model)
      (Reach := Reach plan.toGeometry) (b := blockBinding plan.toGeometry app) n hn
      (f := fun k => read plan.toGeometry app (stepWords plan.toGeometry app n ω k))
      (fun j hj r => by
        obtain ⟨h, r'⟩ := (refines plan app valid).holds _ _ (sound j hj) r
        exact ⟨⟨rfl, h.count, h.invoke, h.application⟩, r'⟩)
      (fun j => by
        have link := stepOf_link plan.toGeometry app n (words plan.toGeometry app n ω) j
        exact Prod.ext link.1 link.2) reach
    refine ⟨⟨?_, h.count, h.invoke, h.application⟩, r⟩
    have output := MemoryStep.chain_output (fun k => read plan.toGeometry app
      (stepWords plan.toGeometry app n ω k)) (n - 1)
    funext j
    rw [step j, show (blockRead plan.toGeometry app n ω).appOut = _ from congrArg Prod.fst output,
      show (blockRead plan.toGeometry app n ω).carryOut = _ from congrArg Prod.snd output]
    rfl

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
theorem wireValues_startEnv {k : ℕ} (hk : k ≤ n - 1) (z z' : Fin 4 → F) {ws : List F}
    {env : Circuit.Env Q} (agree : ∀ i < checksStart p app n, env i = startEnv z z' ws i) :
    wireValues (wire p app n k) env = wordOf (stepOf p app n ws k) := by
  rw [wireValues_agree (wiresBelow p app n hk) agree]
  funext w
  unfold wireValues wire
  split
  · next hw => rw [Lin.eval_var, startEnv_word, wordOf_stepOf _ _ _ _ _ hw]
  · next hw =>
    rw [Lin.eval_zero]
    exact (List.getD_eq_default _ _ (by rw [stepOf_length]; omega)).symm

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

/-- The four words of the last step's step function's value. -/
def stepState (ws : List F) : Fin 4 → F :=
  fun j => (MemoryApp.step p app [] (stepOf p app n ws (n - 1))).getD j 0

theorem mapOut_pre {α β : Type} {c : FormalCircuit Q α} {f : α → β} {n : ℕ} {env : Circuit.Env Q} :
    (c.mapOut f).Pre n env ↔ c.Pre n env := Iff.rfl

/-- Step `k`'s checks' preconditions, at every start from the checks', on every assignment that
agrees below it with the one the prover starts from, when its words are valid. -/
theorem stepChecks_pre {k : ℕ} (hk : k < n) (z z' : Fin 4 → F) {ws : List F} {zIn : List F}
    (hv : MemoryApp.valid p app zIn (stepOf p app n ws k)) :
    ∀ c ∈ stepChecks p app n k, ∀ m, checksStart p app n ≤ m → ∀ env' : Circuit.Env Q,
      (∀ i < checksStart p app n, env' i = startEnv z z' ws i) → c.Pre m env' := by
  intro c hc m hm env' agree
  have hk' : k ≤ n - 1 := by omega
  have hw := (wiresBelow p app n hk').mono hm
  have hwv := wireValues_startEnv hk' z z' agree
  have bv : ∀ bs, blockValues (wire p app n k) env' bs =
      bs.map (List.map (Expr.eval (wordOf (stepOf p app n ws k)))) := fun bs => by
    rw [blockValues, hwv]
  have wireVal : ∀ i, (wire p app n k i).eval env' = wordOf (stepOf p app n ws k) i :=
    fun i => congrFun hwv i
  obtain ⟨rows, appRows, aux⟩ := hv
  set v := wordOf (stepOf p app n ws k) with hvdef
  have rows' : (StepWitness.ofWords p app.toAppShape v).RowsHold zIn := rows
  simp only [stepChecks, List.mem_cons, List.mem_nil_iff, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl
  · refine digestCheck_pre _ _ _ hw (fun k => hw _) ?_
    rw [bv, chainBlocks_values, opsLanes_values p app.toAppShape v]
    have chain := rows'.chainOps
    rw [carryOut_digest p _ v (show 26 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 0 + 3 < 12 by omega), chainLink, digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl] at chain
    rw [← chain]
    funext i
    exact (wireVal _).symm
  · refine digestCheck_pre _ _ _ hw (fun k => hw _) ?_
    rw [bv, chainBlocks_values, initialLanes_values p app.toAppShape v]
    have chain := rows'.chainInitial
    rw [carryOut_digest p _ v (show 30 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 4 + 3 < 12 by omega), chainLink, digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl] at chain
    rw [← chain]
    funext i
    exact (wireVal _).symm
  · refine digestCheck_pre _ _ _ hw (fun k => hw _) ?_
    rw [bv, chainBlocks_values, finalLanes_values p app.toAppShape v]
    have chain := rows'.chainFinal
    rw [carryOut_digest p _ v (show 34 + 3 < 42 by omega),
      previousDigest_eq p _ v (show 8 + 3 < 12 by omega), chainLink, digestOfBlocks, digestWords,
      show (StepWitness.ofWords p app.toAppShape v).idxEff = v Words.idxEff from rfl] at chain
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
    refine (Rows.polyRows_iff p v app).mpr ⟨rows'.toPolyRows, aux, ?_⟩
    have appRows' : ConstraintsHold (StepWitness.ofWords p app.toAppShape v).view.env app.rows :=
      appRows
    rwa [env_appVar v fun i hi => wordOf_past _ (by rw [stepOf_length]; exact hi)] at appRows'

/-- Block words whose steps are valid in turn meet every check's precondition, at every start
from the checks', on every assignment that agrees below it with the one the prover starts from. -/
theorem checks_pre (hn : 0 < n) (z : Fin 4 → F) {ws : List F}
    (hv : ∀ k < n, MemoryApp.valid p app (inputOf p app n z ws k) (stepOf p app n ws k)) :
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
    have stateIn : squeezeDigest (absorbed [textWords "ProtogaLattice/Nebula/v1/state",
        List.ofFn fun k : Fin app.width => wordOf (stepOf p app n ws 0) (Words.appIn p k),
        List.ofFn fun k : Fin 42 => wordOf (stepOf p app n ws 0) (Words.carryIn k)]) = z :=
      List.ofFn_injective (by
        have := (hv 0 hn).1.stateIn
        rw [stateWords, digestWords] at this
        exact this)
    rw [stateIn]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), startEnv_state]
  · have hw := (wiresBelow p app n le_rfl).mono hm
    refine digestCheck_pre _ _ _ hw (fun k => varBelow _ (by omega)) ?_
    rw [blockValues, wireValues_startEnv le_rfl z _ agree, stateBlocks_values]
    funext k
    rw [Lin.eval_var, agree _ (below _ (by omega)), startEnv_next]
    show _ = (stateWords _ _).getD k 0
    rw [stateWords, digestWords, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  · obtain ⟨k, hk, hc⟩ := List.mem_flatMap.mp hc
    have hk := List.mem_range.mp hk
    exact stepChecks_pre p app n hk z _ (hv k hk) c hc m hm env' agree

/-- Block words of the right length whose steps are valid in turn, step `0` on `z_i`, are the
witness words of a block witness whose rows hold, with `z_{i+1}` the last step's step function's
value. -/
theorem block_complete (hn : 0 < n) (z : Fin 4 → F) {ws : List F} (length : ws.length = wordCount p app n)
    (hv : ∀ k < n, MemoryApp.valid p app (inputOf p app n z ws k) (stepOf p app n ws k)) :
    ∃ ω, (block p app n).valid z ω ∧ words p app n ω = ws ∧
      ∀ j, (block p app n).step z ω j = (MemoryApp.step p app [] (stepOf p app n ws (n - 1))).getD j 0 := by
  have hP : (program p app n).Pre (checksStart p app n) (startEnv z (stepState p app n ws) ws) :=
    listFC_pre_agree _ _ _ (fun c hc m hm => (checks_assumptions p app n c hc m hm).1)
      (checks_pre p app n hn z hv)
  obtain ⟨agree, rows⟩ := (program p app n).complete _ _ (program_assumptions p app n) hP
  set env₁ := fill ((program p app n).main.ops (checksStart p app n))
    (startEnv z (stepState p app n ws) ws)
  have early : ∀ i < checksStart p app n, env₁ i = startEnv z (stepState p app n ws) ws i :=
    fun i hi => agree i (Or.inl hi)
  have start9 : 9 ≤ checksStart p app n := by unfold checksStart; omega
  refine ⟨fun j => env₁ (5 + j.val), ?_, ?_, fun j => ?_⟩
  · have henv : env₁ = (block p app n).env z (fun j => env₁ (5 + j.val)) := by
      refine (block p app n).env_eq z _ ?_ (fun j => ?_) (fun j => ?_) fun c hc => ?_
      · rw [early 0 (by omega)]
        rfl
      · rw [early _ (by omega), startEnv_state]
      · rw [show 1 + 4 + j.val = 5 + j.val by omega]
      · have hc' : checksStart p app n + width ((program p app n).main.ops (checksStart p app n)) ≤ c := by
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
    rw [show 5 + (4 + k) = 9 + k by omega, early _ (by unfold checksStart; simp [words] at h₁; omega),
      startEnv_word, List.getD_eq_getElem _ _ h₂]
  · show env₁ (5 + j.val) = _
    rw [early _ (by omega), startEnv_next]
    rfl

end MemoryApp

end ProtogaLattice.Exec.Memory
