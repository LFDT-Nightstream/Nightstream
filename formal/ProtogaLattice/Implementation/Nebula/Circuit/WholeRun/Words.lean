import ProtogaLattice.Implementation.Nebula.Circuit.PortApp
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Link

/-!
# The whole-run step's words and its 28-word carry

Decision records: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1, and
`paper/decisions/DR-038-incremental-memory.md`, Route A. A step of the whole-run check carries
`WholeRun.Carry`: the index, the timestamp, the three copies of the challenge and of the read and
write products, the proposal, the ops chain digest, and the segment index and opening root that the
open's challenge input reads, 28 words. Its state digest has its own tag,
`ProtogaLattice/Nebula/v1/run`. Its witness words are those of SuperNeo's full step layout
(`Exec.Memory.Words`, the 42-word carry) without the close, the IS and FS products and chains, the
scan slots, the segment bits and the effective index. The segment index and the opening root are
the full carry's `seg_idx` and `D_mem`.

* `runVector`, `decodeRunCarry`: the 28 carry words and their decoding; the decoding inverts the
  encoding on carries whose counters are field values.
* `runStateWords`, `runStateWords_eq_or_collision`: the state digest, which binds its words or
  gives a Poseidon2 transcript collision.
* `RunWords`: the step's word layout, and `RunWords.pull`, the step's word that holds a full
  step's word, so that the full step's decoding (`StepWitness.ofWords`) and its rows read the
  step's words through it. A dropped word reads the word past the step's words.
* `RunWords.chained`, `RunWords.chainCount`: the words of a block of `n` chained steps.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory

/-- The whole-run carry over three copies of `F` and four-word digests. -/
abbrev RunCarry := Protocols.Memory.WholeRun.Carry (Fin 3 → F) Digest

/-- The 28 carry words, in field order: the index, the timestamp, the three challenges, the read and
write products a copy, the proposed ops and FS roots, the ops chain digest, the segment index and
the opening root. -/
def runVector (c : RunCarry) : Fin 28 → F :=
  ![natWord c.idx, natWord c.ts, c.eta 0, c.eta 1, c.eta 2, c.read 0, c.read 1, c.read 2,
    c.write 0, c.write 1, c.write 2, c.proposed.1 0, c.proposed.1 1, c.proposed.1 2,
    c.proposed.1 3, c.proposed.2 0, c.proposed.2 1, c.proposed.2 2, c.proposed.2 3,
    c.seenOps 0, c.seenOps 1, c.seenOps 2, c.seenOps 3, natWord c.segment, c.opening 0,
    c.opening 1, c.opening 2, c.opening 3]

/-- The decoding of the 28 carry words. Each counter is the canonical value of its word. -/
def decodeRunCarry (v : Fin 28 → F) : RunCarry where
  idx := (v 0).val
  ts := (v 1).val
  eta := ![v 2, v 3, v 4]
  read := ![v 5, v 6, v 7]
  write := ![v 8, v 9, v 10]
  proposed := (![v 11, v 12, v 13, v 14], ![v 15, v 16, v 17, v 18])
  seenOps := ![v 19, v 20, v 21, v 22]
  segment := (v 23).val
  opening := ![v 24, v 25, v 26, v 27]

theorem vec3_ext (x : Fin 3 → F) : ![x 0, x 1, x 2] = x := by
  funext i
  fin_cases i <;> rfl

theorem vec4_ext (x : Digest) : ![x 0, x 1, x 2, x 3] = x := by
  funext i
  fin_cases i <;> rfl

/-- The decoding inverts the encoding on carries whose counters are below `q`. -/
theorem decodeRunCarry_runVector {c : RunCarry} (idx : c.idx < fieldModulus)
    (ts : c.ts < fieldModulus) (segment : c.segment < fieldModulus) :
    decodeRunCarry (runVector c) = c := by
  obtain ⟨i, t, eta, r, w, ⟨pOps, pFs⟩, seen, k, root⟩ := c
  simp only [decodeRunCarry, runVector]
  congr 1
  · exact natWord_val idx
  · exact natWord_val ts
  · exact vec3_ext eta
  · exact vec3_ext r
  · exact vec3_ext w
  · exact Prod.ext (vec4_ext pOps) (vec4_ext pFs)
  · exact vec4_ext seen
  · exact natWord_val segment
  · exact vec4_ext root

/-- The tag of the whole-run state digest. -/
def runTag : String := "ProtogaLattice/Nebula/v1/run"

/-- The four state words of a whole-run step: the digest of the application words and the 28
carry words under `runTag`. -/
def runStateWords (app carry : List F) : List F :=
  digestWords (squeezeDigest (absorbed [textWords runTag, app, carry]))

theorem runStateWords_length (app carry : List F) : (runStateWords app carry).length = 4 := by
  simp [runStateWords, digestWords]

/-- A state collision: two different absorbed chunk sequences of the state digest with the same
four words. -/
def RunStateCollision (app carry app' carry' : List F) : Prop :=
  TranscriptCollision [textWords runTag, app, carry] [textWords runTag, app', carry']

/-- Equal state words bind the application words and the carry words, or give a Poseidon2
transcript collision. -/
theorem runStateWords_eq_or_collision {app carry app' carry' : List F}
    (small : app.length < fieldModulus) (small' : app'.length < fieldModulus)
    (carrySmall : carry.length < fieldModulus) (carrySmall' : carry'.length < fieldModulus)
    (same : runStateWords app carry = runStateWords app' carry') :
    (app = app' ∧ carry = carry') ∨ RunStateCollision app carry app' carry' := by
  by_cases chunks : blockChunks [textWords runTag, app, carry] =
      blockChunks [textWords runTag, app', carry']
  · have tag : (textWords runTag).length < fieldModulus := by
      simp [textWords, runTag, fieldModulus, Params.v1Modulus]
    have blocksEq := blockChunks_injective
      (bs := [textWords runTag, app, carry]) (bs' := [textWords runTag, app', carry'])
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl) <;> assumption)
      (by simp only [List.mem_cons, List.mem_nil_iff, or_false]
          rintro b (rfl | rfl | rfl) <;> assumption)
      chunks
    simp only [List.cons.injEq, true_and, and_true] at blocksEq
    exact Or.inl blocksEq
  · exact Or.inr ⟨chunks, List.ofFn_injective same⟩

/-! ### The step's words -/

namespace RunWords

variable (p : Geometry)

def carryIn (i : ℕ) : ℕ := i
def carryOut (i : ℕ) : ℕ := 28 + i
def proposal (i : ℕ) : ℕ := 56 + i
def isOpen : ℕ := 64
def openInverse : ℕ := 65
def etaFresh (i : ℕ) : ℕ := 66 + i
def seenPrev (i : ℕ) : ℕ := 69 + i

/-- Word `k` of operation slot `j`, laid out as in a full step. -/
def op (j k : ℕ) : ℕ := 73 + j * Words.opWords p + k

def tsBits (k : ℕ) : ℕ := 73 + p.bOps * Words.opWords p + k

/-- Copy `c` of the running product `pair` after operation slot `j`: word `3 · pair + c` of the
slot's six. -/
def opsProducts (j c : ℕ) : ℕ := tsBits p p.wTs + 6 * j + c

/-- The counter `cnt_j` of operation slot `j` (row O2). -/
def cnt (j : ℕ) : ℕ := opsProducts p p.bOps 0 + j

/-- Copy `copy` of start product `s` (0 RS, 1 WS). -/
def start (s copy : ℕ) : ℕ := cnt p p.bOps + 3 * s + copy

/-- The gated write stamp of operation slot `j`. -/
def gatedWt (j : ℕ) : ℕ := start p 2 0 + j

/-- The number of memory words. The application's words follow them. -/
def memoryCount : ℕ := gatedWt p p.bOps

variable (a : AppShape)

def appIn (i : ℕ) : ℕ := memoryCount p + i
def appOut (i : ℕ) : ℕ := memoryCount p + a.width + i
def aux (i : ℕ) : ℕ := memoryCount p + 2 * a.width + i

/-- The number of witness words. -/
def count : ℕ := memoryCount p + 2 * a.width + a.aux

/-- The 42-word carry's word of run carry word `i`: the run carry drops the IS and FS products and
the IS and FS seen digests, and keeps `seg_idx` and `D_mem` as its last five words. -/
def keep (i : ℕ) : ℕ :=
  if i < 11 then i + 1 else if i < 23 then i + 7 else if i = 23 then 0 else i + 14

/-- The step's word that holds a full step's word `x`. A word that the step drops reads word
`count`, past the step's words. -/
def pull (x : ℕ) : ℕ :=
  if x < 42 then
    (if x = 0 then 23 else if x < 12 then x - 1 else if 18 ≤ x ∧ x < 30 then x - 7
      else if 38 ≤ x then x - 14 else count p a)
  else if x < 84 then
    (if x = 42 then 51 else if x < 54 then x - 15 else if 60 ≤ x ∧ x < 72 then x - 21
      else if 80 ≤ x then x - 28 else count p a)
  else if x < 94 then x - 28
  else if x < 96 then count p a
  else if x < 103 then x - 30
  else if x < Words.op p 0 0 then count p a
  else if x < Words.initialStart p then x - 39
  else if x < Words.tsBits p 0 then count p a
  else if x < Words.segBits p 0 then x - (Words.tsBits p 0 - tsBits p 0)
  else if x < Words.opsProducts p 0 0 then count p a
  else if x < Words.scanProducts p 0 0 then x - (Words.opsProducts p 0 0 - opsProducts p 0 0)
  else if x < Words.cnt p 0 then count p a
  else if x < Words.start p 2 0 then x - (Words.cnt p 0 - cnt p 0)
  else if x < Words.gatedWt p 0 then count p a
  else if x < Words.count p a then x - (Words.gatedWt p 0 - gatedWt p 0)
  else count p a

theorem keep_lt {i : ℕ} (hi : i < 28) : keep i < 42 := by
  unfold keep
  split_ifs <;> omega

theorem full_offsets :
    Words.tsBits p 0 = Words.initialStart p + 2 * (p.bScan * p.scanWidth) ∧
      Words.segBits p 0 = Words.tsBits p 0 + p.wTs ∧
      Words.opsProducts p 0 0 = Words.segBits p 0 + p.segWidth ∧
      Words.scanProducts p 0 0 = Words.opsProducts p 0 0 + 6 * p.bOps ∧
      Words.cnt p 0 = Words.scanProducts p 0 0 + 6 * p.bScan ∧
      Words.start p 2 0 = Words.cnt p 0 + p.bOps + 6 ∧
      Words.gatedWt p 0 = Words.start p 2 0 + 6 ∧
      Words.memoryCount p = Words.gatedWt p 0 + p.bOps ∧
      Words.initialStart p = 112 + p.bOps * Words.opWords p ∧ Words.op p 0 0 = 112 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [Words.tsBits, Words.segBits, Words.opsProducts, Words.scanProducts, Words.cnt,
      Words.start, Words.gatedWt, Words.memoryCount, Words.finalStart, Words.initialStart,
      Words.op] <;> omega

theorem run_offsets :
    tsBits p 0 = 73 + p.bOps * Words.opWords p ∧ opsProducts p 0 0 = tsBits p 0 + p.wTs ∧
      cnt p 0 = opsProducts p 0 0 + 6 * p.bOps ∧ start p 2 0 = cnt p 0 + p.bOps + 6 ∧
      gatedWt p 0 = start p 2 0 ∧ memoryCount p = gatedWt p 0 + p.bOps := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [tsBits, opsProducts, cnt, start, gatedWt, memoryCount] <;> omega

theorem count_eq : count p a = memoryCount p + 2 * a.width + a.aux := rfl

/-- `pull` on a word `x`, by the region that holds `x`, when the offsets are in order. -/
macro "pull_region" : tactic =>
  `(tactic| (simp (disch := omega) only [pull, ite_eq_left, ite_eq_right, ↓reduceIte] <;> omega))

theorem keep_cases {i : ℕ} (hi : i < 28) :
    (i < 11 ∧ keep i = i + 1) ∨ (11 ≤ i ∧ i < 23 ∧ keep i = i + 7) ∨ (i = 23 ∧ keep i = 0) ∨
      (23 < i ∧ keep i = i + 14) := by
  unfold keep
  split_ifs <;> omega

theorem pull_carryIn {i : ℕ} (hi : i < 28) : pull p a (Words.carryIn (keep i)) = carryIn i := by
  unfold Words.carryIn carryIn
  rcases keep_cases hi with ⟨h, e⟩ | ⟨h, h', e⟩ | ⟨h, e⟩ | ⟨h, e⟩ <;> rw [e] <;> pull_region

theorem pull_carryOut {i : ℕ} (hi : i < 28) : pull p a (Words.carryOut (keep i)) = carryOut i := by
  unfold Words.carryOut carryOut
  rcases keep_cases hi with ⟨h, e⟩ | ⟨h, h', e⟩ | ⟨h, e⟩ | ⟨h, e⟩ <;> rw [e] <;> pull_region

theorem pull_proposal {i : ℕ} (hi : i < 8) : pull p a (Words.proposal i) = proposal i := by
  unfold Words.proposal proposal
  pull_region

theorem pull_isOpen : pull p a Words.isOpen = isOpen := by
  unfold Words.isOpen isOpen
  pull_region

theorem pull_openInverse : pull p a Words.openInverse = openInverse := by
  unfold Words.openInverse openInverse
  pull_region

theorem pull_etaFresh {i : ℕ} (hi : i < 3) : pull p a (Words.etaFresh i) = etaFresh i := by
  unfold Words.etaFresh etaFresh
  pull_region

theorem pull_seenPrev {i : ℕ} (hi : i < 4) : pull p a (Words.seenPrev i) = seenPrev i := by
  have := full_offsets p
  unfold Words.seenPrev seenPrev
  pull_region

theorem pull_op {j k : ℕ} (hj : j < p.bOps) (hk : k < Words.opWords p) :
    pull p a (Words.op p j k) = op p j k := by
  have := full_offsets p
  have slot : j * Words.opWords p + Words.opWords p ≤ p.bOps * Words.opWords p := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hj
  have e : Words.op p j k = 112 + j * Words.opWords p + k := rfl
  rw [e]
  unfold op
  pull_region

theorem pull_appIn {i : ℕ} (hi : i < a.width) : pull p a (Words.appIn p i) = appIn p i := by
  have := full_offsets p
  have := run_offsets p
  unfold Words.appIn appIn
  have e : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  pull_region

theorem pull_appOut {i : ℕ} (hi : i < a.width) :
    pull p a (Words.appOut p a i) = appOut p a i := by
  have := full_offsets p
  have := run_offsets p
  unfold Words.appOut appOut
  have e : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  pull_region

theorem pull_aux {i : ℕ} (hi : i < a.aux) : pull p a (Words.aux p a i) = aux p a i := by
  have := full_offsets p
  have := run_offsets p
  unfold Words.aux aux
  have e : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  pull_region

/-- Past the full step's words, the step reads word `count`. -/
theorem pull_past {x : ℕ} (hx : Words.count p a ≤ x) : pull p a x = count p a := by
  have := full_offsets p
  have e : Words.count p a = Words.memoryCount p + 2 * a.width + a.aux := rfl
  pull_region

/-! ### A block of `n` chained steps -/

theorem memoryCount_ge : 73 ≤ memoryCount p := by
  have := run_offsets p
  omega

/-- Word `w` of step `k` in a block of `n` chained steps: the `n + 1` carries, then each step's
memory words past its two carries, then the `n + 1` application states, then each step's private
words. -/
def chained (n k w : ℕ) : ℕ :=
  if w < 56 then w + 28 * k
  else if w < memoryCount p then w + 28 * (n - 1) + (memoryCount p - 56) * k
  else if w < memoryCount p + 2 * a.width then
    w + 28 * (n - 1) + (memoryCount p - 56) * (n - 1) + a.width * k
  else w + 28 * (n - 1) + (memoryCount p - 56) * (n - 1) + a.width * (n - 1) + a.aux * k

/-- The words of a block of `n` chained steps. -/
def chainCount (n : ℕ) : ℕ := count p a + (n - 1) * (count p a - 28 - a.width)

theorem chained_one (w : ℕ) : chained p a 1 0 w = w := by
  unfold chained
  split_ifs <;> simp

theorem chainCount_one : chainCount p a 1 = count p a := by
  simp [chainCount]

/-- Step `k + 1`'s input carry is step `k`'s output carry. -/
theorem chained_carryIn (n k : ℕ) {i : ℕ} (hi : i < 28) :
    chained p a n (k + 1) (carryIn i) = chained p a n k (carryOut i) := by
  unfold chained carryIn carryOut
  rw [ite_eq_left (by omega), ite_eq_left (by omega)]
  ring

/-- Step `k + 1`'s input state is step `k`'s output state. -/
theorem chained_appIn (n k : ℕ) {i : ℕ} (hi : i < a.width) :
    chained p a n (k + 1) (appIn p i) = chained p a n k (appOut p a i) := by
  have := memoryCount_ge p
  unfold chained appIn appOut
  rw [ite_eq_right (show ¬ memoryCount p + i < 56 by omega),
    ite_eq_right (show ¬ memoryCount p + i < memoryCount p by omega),
    ite_eq_left (show memoryCount p + i < memoryCount p + 2 * a.width by omega),
    ite_eq_right (show ¬ memoryCount p + a.width + i < 56 by omega),
    ite_eq_right (show ¬ memoryCount p + a.width + i < memoryCount p by omega),
    ite_eq_left (show memoryCount p + a.width + i < memoryCount p + 2 * a.width by omega)]
  ring

theorem chained_le {n k : ℕ} (hk : k ≤ n - 1) :
    28 * k ≤ 28 * (n - 1) ∧ (memoryCount p - 56) * k ≤ (memoryCount p - 56) * (n - 1) ∧
      a.width * k ≤ a.width * (n - 1) ∧ a.aux * k ≤ a.aux * (n - 1) ∧
      (n - 1) * (count p a - 28 - a.width) =
        28 * (n - 1) + (memoryCount p - 56) * (n - 1) + a.width * (n - 1) + a.aux * (n - 1) := by
  have := memoryCount_ge p
  refine ⟨Nat.mul_le_mul_left _ hk, Nat.mul_le_mul_left _ hk, Nat.mul_le_mul_left _ hk,
    Nat.mul_le_mul_left _ hk, ?_⟩
  rw [show count p a - 28 - a.width = 28 + (memoryCount p - 56) + a.width + a.aux by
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

end RunWords

/-! ### The carries of a full step's decoding -/

namespace RunView

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

/-- The run carry words of the input carry. -/
def runIn : Fin 28 → F := fun i => w.cIn (RunWords.keep i)

/-- The run carry words of the output carry. -/
def runOut : Fin 28 → F := fun i => w.cOut (RunWords.keep i)

/-- The decoded input carry. -/
def runInCarry : RunCarry := decodeRunCarry (runIn w)

/-- The decoded output carry. -/
def runOutCarry : RunCarry := decodeRunCarry (runOut w)

end RunView

end ProtogaLattice.Exec.Memory.WholeRun
