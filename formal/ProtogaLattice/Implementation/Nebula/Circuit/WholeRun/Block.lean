import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Step
import ProtogaLattice.Implementation.Nebula.Circuit.BlockProgram

/-!
# The whole-run step as a block of rows, for `n` chained steps

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The whole-run step
as one block of rows of `BlockProgram.lean`'s checks: a state of four words, the run state digest,
and `n` steps in turn, each with its ops chain link, its open's challenge transcript and its
polynomial rows. It has no IS or FS chain and no close.

* `RunBlock.wire n k w`: step `k`'s witness word `w`, at local column `9 + RunWords.chained n k w`.
  `RunBlock.pulled n k x`: the word that holds a full step's word `x` (`RunWords.pull`), which
  the chain, the transcript and the rows read.
* `RunBlock.checks`: the first step's input state digest against `z_i`, the last step's output
  state digest against `z_{i+1}`, and each step's ops chain against its output carry's seen digest,
  its transcript against its fresh challenge words and its rows (`RunRows.polyRows`) compiled.
* `RunBlock.block_sound`: rows that hold make each step's words valid for the step relation
  (`RunApp.valid`), each on the step before it's output state, and `z_{i+1}` is the last step's
  next state (`RunApp.step`).
* `RunBlock.block_refines`: the block refines the whole-run step with `n` calls a witness.
* `RunBlock.start_decode`, `RunBlock.proposalOf_blockRead`: the start carry's words decode to it,
  and the run's open reads step `0`'s proposal words, so `WholeRun.final_or_collision` applies to
  a run of blocks.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Binding RunStep StepRefines callsOf proposalOf)
open Circuit
open Fin.CommRing
open ProtogaLattice.Exec.Memory.MemoryApp (textE wordsE opsLanes textE_values wordsE_values
  opsLanes_values carryOut_digest carryIn_digest proposalDigest_eq etaChallenges_eq etaOf_reads
  reads_vec mapOut_spec wordOf_past)

local notation "Q" => fieldModulus

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The number of witness words of a block of `n` steps. -/
abbrev wordCount : ℕ := RunWords.chainCount p app.toAppShape n

/-- Step `k`'s witness word `w` as a form: local column `9 + RunWords.chained n k w`; `0` past the
step's words. -/
def wire (k w : ℕ) : Lin Q :=
  if w < RunWords.count p app.toAppShape then .var (9 + RunWords.chained p app.toAppShape n k w)
  else 0

/-- Step `k`'s word that holds a full step's word `x`; `0` for a word that the step drops. -/
def pulled (k x : ℕ) : Lin Q := wire p app n k (RunWords.pull p app.toAppShape x)

/-- Where the checks start: after the witness words. -/
def checksStart : ℕ := 9 + wordCount p app n

theorem wiresBelow {k : ℕ} (hk : k ≤ n - 1) : WiresBelow (wire p app n k) (checksStart p app n) :=
  fun w => by
    unfold wire
    split
    · next hw =>
      exact Lin.dependsBelow_var (by
        have : RunWords.chained p app.toAppShape n k w < wordCount p app n :=
          RunWords.chained_lt p app.toAppShape hk hw
        unfold checksStart; omega)
    · exact Lin.dependsBelow_zero _

theorem pulledBelow {k : ℕ} (hk : k ≤ n - 1) :
    WiresBelow (pulled p app n k) (checksStart p app n) :=
  fun x => wiresBelow p app n hk (RunWords.pull p app.toAppShape x)

/-! ### The blocks of the checks -/

/-- The blocks of the run state digest: the tag, the application words, the 28 carry words. -/
def stateBlocks (appWords carry : ℕ → ℕ) : List (List Expr) :=
  [textE runTag, wordsE appWords app.width, wordsE carry 28]

/-- The blocks of the ops chain link: the tag, the input index and the previous digest, the packed
lanes. -/
def chainBlocks : List (List Expr) :=
  [textE (chainTag .ops), Sym.cIn 1 :: wordsE Words.seenPrev 4, Expr.pack (opsLanes p)]

/-- The blocks of the open's challenge transcript, with the input carry's segment index and opening
root. -/
def etaBlocks : List (List Expr) :=
  [textE "ProtogaLattice/Nebula/v1/eta", (digestWords (planDigest p)).map .const, [Sym.cIn 0],
    wordsE Words.proposal 4 ++ wordsE (fun k => Words.carryIn (38 + k)) 4 ++
      wordsE (fun k => Words.proposal (4 + k)) 4]

/-- Step `k`'s checks, in order: its ops chain, its challenge transcript and its polynomial rows. -/
def stepChecks (k : ℕ) : List (FormalCircuit Q Unit) :=
  [digestCheck (pulled p app n k) (chainBlocks p)
      fun i => pulled p app n k (Words.carryOut (26 + i)),
    etaCheck (pulled p app n k) (etaBlocks p) fun i => pulled p app n k (Words.etaFresh i),
    (constraintsCircuit (pulled p app n k) (RunRows.polyRows p app)).mapOut fun _ => ()]

/-- The checks, in order: the first step's input state digest, the last step's output state
digest, then each step's checks. -/
def checks : List (FormalCircuit Q Unit) :=
  digestCheck (wire p app n 0) (stateBlocks p app (RunWords.appIn p) RunWords.carryIn)
      (fun i => .var (1 + i)) ::
    digestCheck (wire p app n (n - 1)) (stateBlocks p app (RunWords.appOut p app.toAppShape)
      RunWords.carryOut) (fun i => .var (5 + i)) ::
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
  List.ofFn fun w : Fin (RunWords.count p app.toAppShape) =>
    ws.getD (RunWords.chained p app.toAppShape n k w) 0

/-- Step `k`'s input state in the block's witness words `ws` from `z_i = z`. -/
def inputOf (z : Fin 4 → F) (ws : List F) : ℕ → List F
  | 0 => List.ofFn z
  | k + 1 => RunApp.step p app [] (stepOf p app n ws k)

/-- Step `k`'s witness words of a block witness. -/
abbrev stepWords (ω : Fin (4 + (block p app n).k) → F) (k : ℕ) : List F :=
  stepOf p app n (words p app n ω) k

theorem stepOf_length (ws : List F) (k : ℕ) :
    (stepOf p app n ws k).length = RunWords.count p app.toAppShape :=
  List.length_ofFn

theorem wordOf_stepOf (ws : List F) (k : ℕ) {w : ℕ} (hw : w < RunWords.count p app.toAppShape) :
    MemoryApp.wordOf (stepOf p app n ws k) w = ws.getD (RunWords.chained p app.toAppShape n k w) 0 := by
  unfold MemoryApp.wordOf stepOf
  rw [List.getD_eq_getElem _ _ (by simpa using hw), List.getElem_ofFn]

/-- Step `k + 1`'s input words are step `k`'s output words. -/
theorem stepOf_link (ws : List F) (k : ℕ) :
    (RunApp.decode p app (stepOf p app n ws (k + 1))).appIn =
        (RunApp.decode p app (stepOf p app n ws k)).appOut ∧
      RunView.runIn (RunApp.decode p app (stepOf p app n ws (k + 1))) =
        RunView.runOut (RunApp.decode p app (stepOf p app n ws k)) := by
  have hm := RunWords.memoryCount_ge p
  rw [RunApp.appIn_eq, RunApp.appOut_eq, RunApp.runIn_eq, RunApp.runOut_eq]
  refine ⟨funext fun i => ?_, funext fun i => ?_⟩
  · have := i.isLt
    rw [wordOf_stepOf _ _ _ _ _ (by simp only [RunWords.appIn, RunWords.count]; omega),
      wordOf_stepOf _ _ _ _ _ (by simp only [RunWords.appOut, RunWords.count]; omega),
      RunWords.chained_appIn p _ n k i.isLt]
  · have := i.isLt
    rw [wordOf_stepOf _ _ _ _ _ (by simp only [RunWords.carryIn, RunWords.count]; omega),
      wordOf_stepOf _ _ _ _ _ (by simp only [RunWords.carryOut, RunWords.count]; omega),
      RunWords.chained_carryIn p _ n k i.isLt]

/-- Step `k + 1`'s input state, the digest of its input words, is step `k`'s output state. -/
theorem inputOf_succ (z : Fin 4 → F) (ws : List F) (k : ℕ) :
    runStateWords (List.ofFn (RunApp.decode p app (stepOf p app n ws (k + 1))).appIn)
      (List.ofFn (RunView.runIn (RunApp.decode p app (stepOf p app n ws (k + 1))))) =
        inputOf p app n z ws (k + 1) := by
  rw [(stepOf_link p app n ws k).1, (stepOf_link p app n ws k).2, inputOf, RunApp.step_eq]
  rfl

/-! ### The checks' assumptions -/

theorem mem_checks_of_step {k : ℕ} (hk : k < n) {c : FormalCircuit Q Unit}
    (hc : c ∈ stepChecks p app n k) : c ∈ checks p app n :=
  List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, hc⟩))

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
    have hw := (pulledBelow p app n (show k ≤ n - 1 by have := List.mem_range.mp hk; omega)).mono hm
    have wireBelow : ∀ i, (pulled p app n k i).DependsBelow m := hw
    simp only [stepChecks, List.mem_cons, List.mem_nil_iff, or_false] at hc
    rcases hc with rfl | rfl | rfl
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

theorem wireValues_env {k : ℕ} (hk : k ≤ n - 1) (z : Fin 4 → F)
    (ω : Fin (4 + (block p app n).k) → F) :
    wireValues (wire p app n k) ((block p app n).env z ω) =
      MemoryApp.wordOf (stepWords p app n ω k) := by
  funext w
  unfold wireValues wire
  split
  · next hw =>
    have hg : RunWords.chained p app.toAppShape n k w < wordCount p app n :=
      RunWords.chained_lt p app.toAppShape hk hw
    rw [Lin.eval_var, wordOf_stepOf _ _ _ _ _ hw,
      List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    have := (block p app n).env_witness z ω ⟨4 + RunWords.chained p app.toAppShape n k w, by
      simp only [block]; omega⟩
    rw [show 1 + 4 + (4 + RunWords.chained p app.toAppShape n k w) =
      9 + RunWords.chained p app.toAppShape n k w by omega] at this
    rw [this]
    simp only [words, List.getElem_ofFn]
  · next hw =>
    rw [Lin.eval_zero]
    exact (List.getD_eq_default _ _ (by rw [stepOf_length]; omega)).symm

/-- The pulled words of step `k` are its full step's word vector. -/
theorem pulledValues_env {k : ℕ} (hk : k ≤ n - 1) (z : Fin 4 → F)
    (ω : Fin (4 + (block p app n).k) → F) :
    wireValues (pulled p app n k) ((block p app n).env z ω) =
      RunApp.view p app (stepWords p app n ω k) := by
  show wireValues (wire p app n k) _ ∘ RunWords.pull p app.toAppShape = _
  rw [wireValues_env hk z ω]
  rfl

/-- A step's full step word vector is zero past the full step's words. -/
theorem view_past (ws : List F) (k : ℕ) (x : ℕ) (hx : Words.count p app.toAppShape ≤ x) :
    RunApp.view p app (stepOf p app n ws k) x = 0 := by
  show MemoryApp.wordOf _ (RunWords.pull p app.toAppShape x) = 0
  rw [RunWords.pull_past p _ hx]
  exact wordOf_past _ (by rw [stepOf_length])

/-! ### The blocks' values -/

section Values

variable (p) (a : AppShape) (v : Memory.Env)

local notation "W" => StepWitness.ofWords p a v

theorem stateBlocks_values (app : PortApp p) (f g : ℕ → ℕ) :
    (stateBlocks p app f g).map (List.map (Expr.eval v)) =
      [textWords runTag, List.ofFn fun k : Fin app.width => v (f k),
        List.ofFn fun k : Fin 28 => v (g k)] := by
  simp only [stateBlocks, List.map_cons, List.map_nil, textE_values, wordsE_values]

theorem chainBlocks_values :
    (chainBlocks p).map (List.map (Expr.eval v)) =
      [textWords (chainTag .ops), (W).cIn 1 :: digestWords ((W).previousDigest 0),
        packWords ((W).opsLaneBits)] := by
  simp only [chainBlocks, List.map_cons, List.map_nil, textE_values, wordsE_values,
    Expr.eval_pack, Sym.eval_cIn p a v, opsLanes_values p a v, digestWords]
  rfl

/-- The challenge transcript's input of the decoded witness: the input carry's segment index and
opening root. -/
def etaInput : EtaInput Digest :=
  ⟨planDigest p, ((W).cIn 0).val, (W).proposalDigest 0, StepWitness.carryDigest (W).carryIn 38,
    (W).proposalDigest 4⟩

theorem etaBlocks_values :
    (etaBlocks p).map (List.map (Expr.eval v)) = etaInputBlocks (etaInput p a v) := by
  simp only [etaBlocks, etaInput, etaInputBlocks, List.map_cons, List.map_nil, textE_values,
    List.map_append, wordsE_values, List.map_map, Function.comp_def, Expr.eval_const, List.map_id',
    Sym.eval_cIn p a v, natWord_of_val, proposalDigest_eq p a v (show 0 + 3 < 8 by omega),
    proposalDigest_eq p a v (show 4 + 3 < 8 by omega),
    carryIn_digest p a v (show 38 + 3 < 42 by omega), digestWords]
  rfl

end Values

/-! ### Soundness -/

variable (p app n)

/-- Step `k`'s checks holding make its words valid for the step relation on any input state that
is the digest of its input words. -/
theorem stepChecks_sound {k : ℕ} (hk : k < n) (z : Fin 4 → F)
    (ω : Fin (4 + (block p app n).k) → F) (hv : (block p app n).valid z ω) (zIn : List F)
    (stateIn : runStateWords (List.ofFn (RunApp.decode p app (stepWords p app n ω k)).appIn)
      (List.ofFn (RunView.runIn (RunApp.decode p app (stepWords p app n ω k)))) = zIn) :
    RunApp.valid p app zIn (stepWords p app n ω k) := by
  have spec := (program p app n).sound (checksStart p app n) ((block p app n).env z ω)
    (program_assumptions p app n) hv
  have get := fun c (hc : c ∈ stepChecks p app n k) =>
    listFC_spec (checks p app n) spec c (mem_checks_of_step p app n hk hc)
  have hwv := pulledValues_env (show k ≤ n - 1 by omega) z ω
  set v := RunApp.view p app (stepWords p app n ω k) with hvdef
  have bv : ∀ bs, blockValues (pulled p app n k) ((block p app n).env z ω) bs =
      bs.map (List.map (Expr.eval v)) := fun bs => by
    rw [blockValues, hwv]
  have wireVal : ∀ i, (pulled p app n k i).eval ((block p app n).env z ω) = v i :=
    fun i => congrFun hwv i
  obtain ⟨m₁, h₁⟩ := get _ (List.mem_cons_self ..)
  obtain ⟨m₂, h₂⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  obtain ⟨m₃, h₃⟩ := get _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))
  have cOps := digestCheck_sound _ _ _ h₁
  rw [bv, chainBlocks_values p app.toAppShape v] at cOps
  have eta := etaCheck_sound _ _ _ h₂
  rw [bv, etaBlocks_values p app.toAppShape v] at eta
  have cons : ConstraintsHold v (RunRows.polyRows p app) := by
    have := constraintsCircuit_sound (pulled p app n k) (RunRows.polyRows p app) (mapOut_spec.mp h₃)
    rwa [hwv] at this
  obtain ⟨poly, aux, appRows⟩ := (RunRows.polyRows_iff p v app).mp cons
  have hdec : RunApp.decode p app (stepWords p app n ω k) = StepWitness.ofWords p app.toAppShape v :=
    rfl
  rw [RunApp.valid, hdec]
  rw [hdec] at stateIn
  refine ⟨⟨poly, ?_, ?_, stateIn⟩, ?_, aux⟩
  · rw [carryOut_digest p _ v (show 26 + 3 < 42 by omega), chainLink, digestOfBlocks, cOps]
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
    rw [env_appVar v fun i hi => view_past _ _ _ hi]
    exact appRows

/-- Rows that hold make each step's words valid for the step relation, step `0` on `z_i` and each
later step on the step before it's output state, with `z_{i+1}` the last step's next state. -/
theorem block_sound (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) :
    (∀ k < n, RunApp.valid p app (inputOf p app n z (words p app n ω) k) (stepWords p app n ω k)) ∧
      ∀ j, (block p app n).step z ω j =
        (RunApp.step p app [] (stepWords p app n ω (n - 1))).getD j 0 := by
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
      have sIn' : squeezeDigest (absorbed [textWords runTag,
          List.ofFn fun k : Fin app.width =>
            MemoryApp.wordOf (stepWords p app n ω 0) (RunWords.appIn p k),
          List.ofFn fun k : Fin 28 =>
            MemoryApp.wordOf (stepWords p app n ω 0) (RunWords.carryIn k)]) = z := by
        rw [sIn]
        funext i
        rw [Lin.eval_var, (block p app n).env_state z ω i]
      rw [RunApp.appIn_eq, RunApp.runIn_eq]
      show runStateWords _ _ = List.ofFn z
      rw [runStateWords, digestWords]
      exact congrArg List.ofFn sIn'
    | succ k => exact inputOf_succ p app n z _ k
  · have sOut := digestCheck_sound _ _ _ h₂
    rw [blockValues, wireValues_env le_rfl z ω, stateBlocks_values] at sOut
    have sOut' : squeezeDigest (absorbed [textWords runTag,
        List.ofFn fun k : Fin app.width => MemoryApp.wordOf (stepWords p app n ω (n - 1))
          (RunWords.appOut p app.toAppShape k),
        List.ofFn fun k : Fin 28 =>
          MemoryApp.wordOf (stepWords p app n ω (n - 1)) (RunWords.carryOut k)]) =
        (block p app n).step z ω := by
      rw [sOut]
      funext k
      rw [Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app n).k k).val from by simp,
        (block p app n).env_witness z ω]
      rfl
    show _ = (runStateWords _ _).getD j 0
    rw [runStateWords, digestWords, sOut', List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]

/-! ### The refinement -/

/-- The run state digest of the block's state: its four words. -/
def blockBinding : Binding (Fin 3 → F) Digest (Fin app.width → F) (Fin 28 → F) (Fin 4 → F) :=
  ⟨fun s c j => (runStateWords (List.ofFn s) (List.ofFn c)).getD j 0, decodeRunCarry⟩

/-- What a block witness reads as: its `n` steps' readings in turn. -/
def blockRead (ω : Fin (4 + (block p app n).k) → F) :
    RunStep (Fin app.width → F) (Fin 28 → F) Digest :=
  RunStep.chain (fun k => RunApp.read p app (stepWords p app n ω k)) (n - 1)

/-- A block's steps in turn hold with `n ≥ 1` calls from a carry in `Reach` whose index leaves
room for `n` calls below `bound`, when each step holds with one call. -/
theorem blockRead_holds {σ' : Type} {ctx : Context (Fin 3 → F) Digest}
    {model : Application ctx.plan.toGeometry σ'} {Reach : RunCarry → Prop} {bound : ℕ} (hn : 0 < n)
    {f : ℕ → RunStep σ' (Fin 28 → F) Digest}
    {b : Binding (Fin 3 → F) Digest σ' (Fin 28 → F) (Fin 4 → F)}
    (holds : ∀ j < n, Reach (b.decode (f j).carryIn) → (b.decode (f j).carryIn).idx + 1 ≤ bound →
      (f j).Holds ctx model b 1 (b.digest (f j).appOut (f j).carryOut) ∧
        Reach (b.decode (f j).carryOut))
    (link : ∀ j, (f (j + 1)).input = (f j).output)
    (reach : Reach (b.decode (RunStep.chain f (n - 1)).carryIn))
    (budget : (b.decode (RunStep.chain f (n - 1)).carryIn).idx + n ≤ bound) :
    (RunStep.chain f (n - 1)).Holds ctx model b n
        (b.digest (RunStep.chain f (n - 1)).appOut (RunStep.chain f (n - 1)).carryOut) ∧
      Reach (b.decode (RunStep.chain f (n - 1)).carryOut) := by
  have hcin : (RunStep.chain f (n - 1)).carryIn = (f 0).carryIn :=
    congrArg Prod.snd (RunStep.chain_input f (n - 1))
  have hcout : (RunStep.chain f (n - 1)).carryOut = (f (n - 1)).carryOut :=
    congrArg Prod.snd (RunStep.chain_output f (n - 1))
  rw [hcin] at reach budget
  obtain ⟨h, r⟩ := RunStep.chain_holds (ctx := ctx) (app := model) (b := b) (Reach := Reach)
    (n - 1) bound (f := f) (z := fun k => b.digest (f k).appOut (f k).carryOut)
    (fun j hj r i => holds j (by omega) r i) (fun j _ => link j) reach (by omega) (n - 1) le_rfl
  exact ⟨⟨rfl, by rw [h.count]; omega, h.invoke, h.application⟩, hcout ▸ r⟩

/-- The block of `n ≥ 1` steps refines the whole-run step with `n` calls a witness, from the carries
whose timestamp is below `2 ^ W_ts`, with index budget `q − 1`. -/
theorem block_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (hn : 0 < n) :
    StepRefines (context plan) app.model (blockBinding plan.toGeometry app) n (fieldModulus - 1)
      (block plan.toGeometry app n).valid (block plan.toGeometry app n).step
      (blockRead plan.toGeometry app n) (RunReach plan.toGeometry) where
  start := (RunApp.refines plan app valid).start
  opens z ω hv := by
    have input := RunStep.chain_input (fun k => RunApp.read plan.toGeometry app
      (stepWords plan.toGeometry app n ω k)) (n - 1)
    have hin : (blockRead plan.toGeometry app n ω).appIn =
        (RunApp.read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).appIn :=
      congrArg Prod.fst input
    have hcin : (blockRead plan.toGeometry app n ω).carryIn =
        (RunApp.read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).carryIn :=
      congrArg Prod.snd input
    have opened : List.ofFn z = runStateWords
        (List.ofFn (RunApp.read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).appIn)
        (List.ofFn (RunApp.read plan.toGeometry app (stepWords plan.toGeometry app n ω 0)).carryIn) :=
      (RunApp.refines plan app valid).opens _ _ ((block_sound _ app n z ω hv).1 0 hn)
    funext j
    show z j = (runStateWords _ _).getD j 0
    rw [hin, hcin, ← opened, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  holds z ω hv reach budget := by
    obtain ⟨sound, step⟩ := block_sound _ app n z ω hv
    obtain ⟨h, r⟩ := blockRead_holds n (ctx := context plan) (model := app.model)
      (Reach := RunReach plan.toGeometry) (b := blockBinding plan.toGeometry app) hn
      (f := fun k => RunApp.read plan.toGeometry app (stepWords plan.toGeometry app n ω k))
      (fun j hj r i => by
        obtain ⟨h, r'⟩ := (RunApp.refines plan app valid).holds _ _ (sound j hj) r i
        exact ⟨⟨rfl, h.count, h.invoke, h.application⟩, r'⟩)
      (fun j => by
        have link := stepOf_link plan.toGeometry app n (words plan.toGeometry app n ω) j
        exact Prod.ext link.1 link.2) reach budget
    refine ⟨⟨?_, h.count, h.invoke, h.application⟩, r⟩
    have output := RunStep.chain_output (fun k => RunApp.read plan.toGeometry app
      (stepWords plan.toGeometry app n ω k)) (n - 1)
    funext j
    rw [step j, RunApp.step_eq,
      show (blockRead plan.toGeometry app n ω).appOut = _ from congrArg Prod.fst output,
      show (blockRead plan.toGeometry app n ω).carryOut = _ from congrArg Prod.snd output]
    rfl

/-! ### The run's start and open -/

/-- The start carry's 28 words decode to it. -/
theorem start_decode (plan : Plan) (app : PortApp plan.toGeometry) :
    (blockBinding plan.toGeometry app).decode
        (runVector (Protocols.Memory.WholeRun.startCarry (context plan))) =
      Protocols.Memory.WholeRun.startCarry (context plan) :=
  decodeRunCarry_runVector (show 0 < fieldModulus by unfold fieldModulus Params.v1Modulus; norm_num)
    (show 0 < fieldModulus by unfold fieldModulus Params.v1Modulus; norm_num)
    (show 0 < fieldModulus by unfold fieldModulus Params.v1Modulus; norm_num)

/-- Steps `f 0`, …, `f k` in turn make the calls of `f 0` first. -/
theorem chain_calls_head {σ' : Type} (f : ℕ → RunStep σ' (Fin 28 → F) Digest)
    (first : (f 0).calls ≠ []) : ∀ k, (RunStep.chain f k).calls.head? = (f 0).calls.head?
  | 0 => rfl
  | k + 1 => by
    show ((RunStep.chain f k).calls ++ (f (k + 1)).calls).head? = _
    have nonempty : (RunStep.chain f k).calls ≠ [] := fun empty => by
      have := chain_calls_head f first k
      rw [empty, List.head?_nil] at this
      exact first (List.head?_eq_none_iff.mp this.symm)
    rw [List.head?_append_of_ne_nil _ nonempty, chain_calls_head f first k]

/-- The run's open reads the first block's step `0`'s proposal words. -/
theorem proposalOf_blockRead (ω : Fin (4 + (block p app n).k) → F)
    (ws : List (Fin (4 + (block p app n).k) → F)) :
    proposalOf (blockRead p app n) (ω :: ws) =
      some (RunApp.decode p app (stepWords p app n ω 0)).proposals := by
  have head := chain_calls_head (fun k => RunApp.read p app (stepWords p app n ω k))
    (List.cons_ne_nil _ _) (n - 1)
  unfold proposalOf
  rw [Protocols.Memory.WholeRun.callsOf_cons, List.head?_append_of_ne_nil]
  · show Option.map _ (RunStep.chain _ (n - 1)).calls.head? = _
    rw [head]
    rfl
  · intro empty
    change (RunStep.chain (fun k => RunApp.read p app (stepWords p app n ω k)) (n - 1)).calls = []
      at empty
    rw [empty, List.head?_nil] at head
    exact absurd head.symm (by simp [RunApp.read])

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
