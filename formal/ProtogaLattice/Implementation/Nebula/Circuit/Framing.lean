import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Proofs.Nebula.Memory.Scans
import ProtogaLattice.Proofs.Nebula.Memory.Soundness
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness
import ProtogaLattice.Spec.Parameters.Memory

/-!
# The memory phase's Poseidon2 framing

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at `4630ccf`,
`formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/Framing.lean` (Apache-2.0; see
`NOTICE`). Only the names and the imports differ, except as follows. The domain tags are this
project's, `ProtogaLattice/Nebula/v1/…`. The challenge transcript squeezes three elements of `F`,
one for each independent copy (`etaChallenges`). The framing's separation reads the lanes and cells
below `q` (`Geometry.FitsField`).

Owns the concrete Poseidon2 framing of the Nebula memory phase: the
framed-block transcript of SuperNeo's SPEC.md section 7.4 over the Stage 1 sponge absorb, the
record-chain digests and the `η` transcript of SuperNeo's SPEC.md section 7.4, the plan
digest of section 7.1, the concrete verifier context, and `D_init` over word lists for
executable code.
It also owns the transcript framing: canonical chain inputs and canonical challenge
inputs absorb different padded chunk sequences, so a collision among the chain
inputs of an accepted run is a Poseidon2 transcript collision. Each WASM size fits the field
(`Params.WasmSize.fieldValid`), as `WholeRun.RunBlock.block_refines` asks of a geometry. The framing
holds for chain indices below any bound under `q` (`collision_transcript_below`), so it also covers
the whole run of `paper/decisions/DR-037-whole-run-memory.md`, whose indices reach `S_max · N − 1`
(`WholeRun.runCollision_transcript`). -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- A digest: four field words (SuperNeo's SPEC.md section 7.4). -/
abbrev Digest := Fin 4 → F

/-- The words of a digest, in lane order. -/
def digestWords (d : Digest) : List F := List.ofFn d

/-- ASCII text as field words, one per byte (SuperNeo's SPEC.md section 7.4). -/
def textWords (text : String) : List F := text.toList.map fun c => natWord c.toNat

/-- The header tags of SuperNeo's SPEC.md section 7.4. -/
def headerTag : Lane → String
  | .ops => "ProtogaLattice/Nebula/v1/header-ops"
  | .mem => "ProtogaLattice/Nebula/v1/header-mem"

/-- The chain tags of SuperNeo's SPEC.md section 7.4. -/
def chainTag : Lane → String
  | .ops => "ProtogaLattice/Nebula/v1/chain-ops"
  | .mem => "ProtogaLattice/Nebula/v1/chain-mem"

/-- The absorbed blocks of `Digest(tag, block_1, …, block_n)` (SuperNeo's SPEC.md section 7.4). -/
def blocks : HashInput Digest → List (List F)
  | .header lane pd => [textWords (headerTag lane), digestWords pd]
  | .chain lane j D P => [textWords (chainTag lane), natWord j :: digestWords D, P.map natWord]

/-- `absorb_block_v1_1` (SuperNeo's SPEC.md section 7.4): the block's length, then its words. The
Stage 1 fold transcript has no framed blocks, so this file owns them. -/
def absorbBlock (s : Poseidon2.State) (xs : List F) : Poseidon2.State :=
  Transcript.absorb s (block xs)

/-- One `absorb_block_v1_1` per block, in order. -/
def absorbBlocks (s : Poseidon2.State) (bs : List (List F)) : Poseidon2.State :=
  bs.foldl absorbBlock s

/-- Lane 0, then one permutation. -/
def squeezeF (s : Poseidon2.State) : F × Poseidon2.State := (s.getD 0 0, Poseidon2.permute s)

/-- The transcript state after `reset_v1_1` and one `absorb_block_v1_1` per
block. -/
def absorbed (bs : List (List F)) : Poseidon2.State :=
  absorbBlocks Transcript.initialState bs

/-- `squeeze_digest_v1_1`: the first four lanes. -/
def squeezeDigest (s : Poseidon2.State) : Digest := fun i => s.getD i 0

/-- The SuperNeo's SPEC.md section 7.4 digest of a record-chain input. -/
def hash (x : HashInput Digest) : Digest := squeezeDigest (absorbed (blocks x))

/-- SuperNeo's SPEC.md section 7.1 `plan_digest`: the geometry only. The images enter through
`D_init` (`Context.initRoot`), so one package serves every program of a
geometry. -/
def planDigest (p : Geometry) : Digest :=
  squeezeDigest (absorbed [textWords "ProtogaLattice/Nebula/v1/plan",
    [p.r, p.μ, p.wTs, p.bOps, p.bScan, p.n, p.sMax].map natWord])

/-- The absorbed blocks of the SuperNeo's SPEC.md section 7.4 challenge transcript. -/
def etaInputBlocks (inp : EtaInput Digest) : List (List F) :=
  [textWords "ProtogaLattice/Nebula/v1/eta", digestWords inp.planDigest, [natWord inp.ts],
    digestWords inp.opsRoot ++ digestWords inp.memRoot ++ digestWords inp.finalRoot]

/-- DR-033's challenge transcript: the three challenges of a run, one a copy, squeezed in copy
order. -/
def etaChallenges (inp : EtaInput Digest) : Fin 3 → F :=
  let s := absorbed (etaInputBlocks inp)
  let (η0, s) := squeezeF s
  let (η1, s) := squeezeF s
  let (η2, _) := squeezeF s
  ![η0, η1, η2]

/-- The verifier setup of a geometry: Poseidon2 chains, the challenge transcript,
and the plan digest that the verifier computes. -/
def setup (p : Geometry) : VerifierSetup (Fin 3 → F) Digest :=
  ⟨p, hash, fun _ => etaChallenges, planDigest p⟩

/-- The verifier context of a plan: the setup of its geometry and its images. -/
def context (p : Plan) : Context (Fin 3 → F) Digest :=
  ⟨p, hash, fun _ => etaChallenges, planDigest p.toGeometry⟩

/-! ### Word digests for executable code

Compiled code recomputes a function digest at each read, so a chain of `n`
hashes would cost `4^n` hashes. Executable code computes a chain over word
lists instead and reads the result through `ofWords`. -/

/-- Four words as a digest. -/
def ofWords (words : List F) : Digest := fun i => words.getD i 0

theorem ofWords_digestWords (d : Digest) : ofWords (digestWords d) = d := by
  funext i
  fin_cases i <;> rfl

/-- `hash` over word-list digests. -/
def wordHash : HashInput (List F) → List F
  | .header lane pd => digestWords (hash (.header lane (ofWords pd)))
  | .chain lane j D P => digestWords (hash (.chain lane j (ofWords D) P))

/-- A memory root over word lists is the memory root over digests. -/
theorem ofWords_memoryRoot (p : Geometry) (pd : Digest) (mem : Mem) :
    ofWords (memoryRoot wordHash p (digestWords pd) mem) = memoryRoot hash p pd mem := by
  have links : ∀ (packed : List (List ℕ)) (w : List F) (k : ℕ),
      ofWords (packed.foldl (fun acc P => (wordHash (.chain .mem acc.2 acc.1 P), acc.2 + 1)) (w, k)).1 =
        (packed.foldl (fun acc P => (hash (.chain .mem acc.2 acc.1 P), acc.2 + 1)) (ofWords w, k)).1 := by
    intro packed
    induction packed with
    | nil => intro w k; rfl
    | cons P rest ih =>
      intro w k
      simp only [List.foldl_cons]
      rw [ih, wordHash, ofWords_digestWords]
  simp only [memoryRoot, chainRoot, chainState]
  rw [links, wordHash, ofWords_digestWords, ofWords_digestWords]

/-- `D_init` of a plan for executable code (`ofWords_initRootWords`). -/
def initRootWords (p : Plan) : List F :=
  memoryRoot wordHash p.toGeometry (digestWords (planDigest p.toGeometry)) (initialMemory p)

theorem ofWords_initRootWords (p : Plan) : ofWords (initRootWords p) = (context p).initRoot := by
  simp only [initRootWords, Context.initRoot, context, ofWords_memoryRoot]

/-! ### Absorbed chunks -/

/-- One rate chunk padded with zeros: the words that `Poseidon2.absorbBlock`
adds to the state. -/
def pad (c : List F) : Fin Poseidon2.rate → F := fun i => c.getD i 0

/-- The padded rate chunks that `Transcript.absorb` adds for one word list. -/
def chunks (xs : List F) : List (Fin Poseidon2.rate → F) :=
  (List.range ((xs.length + Poseidon2.rate - 1) / Poseidon2.rate)).map fun c =>
    pad ((xs.drop (c * Poseidon2.rate)).take Poseidon2.rate)

/-- The padded chunks of self-delimiting blocks, in absorb order. -/
def blockChunks (bs : List (List F)) : List (Fin Poseidon2.rate → F) :=
  bs.flatMap fun b => chunks (block b)

theorem blockChunks_cons (b : List F) (bs : List (List F)) :
    blockChunks (b :: bs) = chunks (block b) ++ blockChunks bs :=
  List.flatMap_cons

/-- A Poseidon2 transcript collision: two different padded chunk sequences
whose absorption gives the same digest. -/
def TranscriptCollision (bs bs' : List (List F)) : Prop :=
  blockChunks bs ≠ blockChunks bs' ∧ squeezeDigest (absorbed bs) = squeezeDigest (absorbed bs')

theorem absorbBlock_pad (s : Poseidon2.State) {c : List F}
    (short : c.length ≤ Poseidon2.rate) :
    Poseidon2.absorbBlock s c = Poseidon2.absorbBlock s (List.ofFn (pad c)) := by
  unfold Poseidon2.absorbBlock
  congr 1
  apply List.map_congr_left
  intro i _
  congr 1
  by_cases low : i < Poseidon2.rate
  · simp [pad, List.getD_eq_getElem?_getD, low]
  · rw [List.getD_eq_default _ _ (by omega), List.getD_eq_default _ _ (by simp; omega)]

/-- One `absorb` adds exactly the padded chunks of its words. -/
theorem absorb_eq (s : Poseidon2.State) (xs : List F) :
    Transcript.absorb s xs =
      (chunks xs).foldl (fun s c => Poseidon2.absorbBlock s (List.ofFn c)) s := by
  simp only [Transcript.absorb, chunks, List.foldl_map]
  exact List.foldl_ext _ _ _ fun s c _ => absorbBlock_pad s (List.length_take_le _ _)

/-- The transcript state depends only on the padded chunk sequence. -/
theorem absorbBlocks_eq (s : Poseidon2.State) (bs : List (List F)) :
    absorbBlocks s bs =
      (blockChunks bs).foldl (fun s c => Poseidon2.absorbBlock s (List.ofFn c)) s := by
  induction bs generalizing s with
  | nil => rfl
  | cons b bs ih =>
    show absorbBlocks (Transcript.absorb s (block b)) bs = _
    rw [ih, absorb_eq, blockChunks_cons, List.foldl_append]

theorem natWord_injective {a b : ℕ} (ha : a < fieldModulus)
    (hb : b < fieldModulus) (same : natWord a = natWord b) : a = b := by
  have := congrArg Fin.val same
  simp only [natWord, Poseidon2.ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at this
  exact this

theorem chunk_word (xs : List F) {c : ℕ} (i : Fin Poseidon2.rate) :
    pad ((xs.drop (c * Poseidon2.rate)).take Poseidon2.rate) i =
      xs.getD (c * Poseidon2.rate + i) 0 := by
  simp [pad, List.getD_eq_getElem?_getD, i.isLt]

theorem chunks_length (xs : List F) :
    (chunks xs).length = (xs.length + Poseidon2.rate - 1) / Poseidon2.rate := by
  simp [chunks]

/-- Equal-length word lists with the same padded chunks are equal. -/
theorem chunks_injective {xs ys : List F} (length : xs.length = ys.length)
    (same : chunks xs = chunks ys) : xs = ys := by
  apply List.ext_getElem length
  intro t hx hy
  have rate : Poseidon2.rate = 12 := by unfold Poseidon2.rate; rfl
  have hc : t / Poseidon2.rate < (xs.length + Poseidon2.rate - 1) / Poseidon2.rate := by
    rw [rate]; omega
  have hc' : t / Poseidon2.rate < (ys.length + Poseidon2.rate - 1) / Poseidon2.rate := by
    rw [← length]; exact hc
  have entry := congrArg (fun l => l[t / Poseidon2.rate]?) same
  simp only [chunks, List.getElem?_map, List.getElem?_range hc, List.getElem?_range hc',
    Option.map_some, Option.some.injEq] at entry
  have word := congrFun entry ⟨t % Poseidon2.rate, Nat.mod_lt _ (by decide)⟩
  rw [chunk_word, chunk_word, Nat.div_add_mod'] at word
  rwa [List.getD_eq_getElem _ _ hx, List.getD_eq_getElem _ _ hy] at word

theorem chunks_block_ne_nil (b : List F) : chunks (block b) ≠ [] := by
  have rate : Poseidon2.rate = 12 := by unfold Poseidon2.rate; rfl
  rw [chunks, Ne, List.map_eq_nil_iff, List.range_eq_nil, block, List.length_cons, rate]
  omega

theorem chunks_block_head (b : List F) (h : chunks (block b) ≠ []) :
    (chunks (block b)).head h ⟨0, by decide⟩ = natWord b.length := by
  have positive : 0 < Poseidon2.rate := by unfold Poseidon2.rate; decide
  unfold chunks at h ⊢
  rw [List.head_map, List.head_range, zero_mul, List.drop_zero, block, List.take_cons positive]
  exact List.getD_cons_zero

/-- Blocks whose lengths are canonical have different padded chunk
sequences when they differ. -/
theorem blockChunks_injective : ∀ {bs bs' : List (List F)},
    (∀ b ∈ bs, b.length < fieldModulus) → (∀ b ∈ bs', b.length < fieldModulus) →
      blockChunks bs = blockChunks bs' → bs = bs'
  | [], [], _, _, _ => rfl
  | [], b :: _, _, _, same => by
    simp only [blockChunks, List.flatMap_nil, List.flatMap_cons] at same
    exact absurd (List.append_eq_nil_iff.1 same.symm).1 (chunks_block_ne_nil b)
  | b :: _, [], _, _, same => by
    simp only [blockChunks, List.flatMap_nil, List.flatMap_cons] at same
    exact absurd (List.append_eq_nil_iff.1 same).1 (chunks_block_ne_nil b)
  | b :: bs, b' :: bs', small, small', same => by
    simp only [blockChunks, List.flatMap_cons] at same
    have nonempty := chunks_block_ne_nil b
    have nonempty' := chunks_block_ne_nil b'
    have heads : (chunks (block b)).head nonempty = (chunks (block b')).head nonempty' := by
      have := congrArg List.head? same
      rw [List.head?_append_of_ne_nil _ nonempty, List.head?_append_of_ne_nil _ nonempty',
        List.head?_eq_some_head nonempty, List.head?_eq_some_head nonempty'] at this
      exact Option.some.inj this
    have lengths : b.length = b'.length := natWord_injective (small b (by simp))
      (small' b' (by simp)) (by
        rw [← chunks_block_head b nonempty, ← chunks_block_head b' nonempty', heads])
    have blockLength : (block b).length = (block b').length := by simp [block, lengths]
    obtain ⟨first, rest⟩ := List.append_inj same (by rw [chunks_length, chunks_length, blockLength])
    have equal := chunks_injective blockLength first
    rw [block, block, List.cons.injEq] at equal
    rw [equal.2, blockChunks_injective (fun x hx => small x (by simp [hx]))
      (fun x hx => small' x (by simp [hx])) rest]

/-! ### Framing of the challenge transcript -/

/-- Framing of the challenge transcript (SuperNeo's SPEC.md section 7.4): canonical inputs
(`ts < q`) that differ absorb different padded chunk sequences. -/
theorem etaInputBlocks_injective {inp inp' : EtaInput Digest}
    (small : inp.ts < fieldModulus) (small' : inp'.ts < fieldModulus)
    (same : blockChunks (etaInputBlocks inp) = blockChunks (etaInputBlocks inp')) :
    inp = inp' := by
  have lengths (x : EtaInput Digest) : ∀ b ∈ etaInputBlocks x, b.length < fieldModulus := by
    intro b hb
    simp only [etaInputBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl | rfl
    · decide
    all_goals simp [digestWords, fieldModulus, Params.v1Modulus]
  have blocksEq := blockChunks_injective (lengths inp) (lengths inp') same
  simp only [etaInputBlocks, List.cons.injEq, and_true] at blocksEq
  obtain ⟨-, plan, ts, roots⟩ := blocksEq
  obtain ⟨front, final⟩ := List.append_inj roots (by simp [digestWords])
  obtain ⟨ops, mem⟩ := List.append_inj front (by simp [digestWords])
  cases inp
  cases inp'
  simp only [EtaInput.mk.injEq]
  exact ⟨List.ofFn_injective plan, natWord_injective small small' ts, List.ofFn_injective ops,
    List.ofFn_injective mem, List.ofFn_injective final⟩

/-! ### Framing of the record chains -/

theorem headerTag_injective {l l' : Lane}
    (same : textWords (headerTag l) = textWords (headerTag l')) : l = l' := by
  cases l <;> cases l' <;> first | rfl | exact absurd same (by decide)

theorem chainTag_injective {l l' : Lane}
    (same : textWords (chainTag l) = textWords (chainTag l')) : l = l' := by
  cases l <;> cases l' <;> first | rfl | exact absurd same (by decide)

theorem packed_injective {P P' : List ℕ} (small : ∀ x ∈ P, x < 2 ^ 63)
    (small' : ∀ x ∈ P', x < 2 ^ 63) (same : P.map natWord = P'.map natWord) : P = P' := by
  have modulus : (2 : ℕ) ^ 63 < fieldModulus := by decide
  apply List.ext_getElem (by simpa using congrArg List.length same)
  intro i h h'
  have word := congrArg (fun l => l[i]?) same
  simp only [List.getElem?_map, List.getElem?_eq_getElem h, List.getElem?_eq_getElem h',
    Option.map_some, Option.some.injEq] at word
  exact natWord_injective ((small _ (List.getElem_mem h)).trans modulus)
    ((small' _ (List.getElem_mem h')).trans modulus) word

/-- Inputs that are canonical below any index bound have canonical block lengths. -/
theorem blocks_small_below {p : Geometry} (fits : p.FitsField fieldModulus) {bound : ℕ}
    {x : HashInput Digest} (canonical : x.Canonical p.laneLength bound) :
    ∀ b ∈ blocks x, b.length < fieldModulus := by
  cases x with
  | header lane pd =>
    intro b hb
    simp only [blocks, List.mem_cons, List.mem_nil_iff, or_false] at hb
    rcases hb with rfl | rfl
    · cases lane <;> decide
    · simp [digestWords, fieldModulus, Params.v1Modulus]
  | chain lane j D P =>
    obtain ⟨-, length, -⟩ := canonical
    intro b hb
    simp only [blocks, List.mem_cons, List.mem_nil_iff, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · cases lane <;> decide
    · simp [digestWords, fieldModulus, Params.v1Modulus]
    · rw [List.length_map, length]
      exact Geometry.laneLength_lt fits lane

/-- SuperNeo's `Geometry.Valid`: rules 1 to 5 with the modulus `q = 2^64 − 59`, the lanes and
the cells below `q`. -/
structure _root_.ProtogaLattice.Protocols.Memory.Geometry.FieldValid (p : Geometry) : Prop
    extends p.Valid, p.FitsField fieldModulus

/-- Each WASM size fits the field: rules 1 to 5, and its lanes and cells below `q`. -/
theorem _root_.ProtogaLattice.Params.WasmSize.fieldValid (size : Params.WasmSize) :
    size.geometry.FieldValid :=
  ⟨size.valid, by cases size <;> exact ⟨by decide +kernel, by decide +kernel⟩⟩

/-- The chain indices of a whole run are below `q`:
`S_max · N ≤ S_max · N · B_ops < 2^W_ts ≤ 2^31 < q` (`Geometry.Valid.timestampRange` and
`Geometry.Valid.fieldEncoding`). -/
theorem runIndices_lt {p : Geometry} (valid : p.Valid) : p.sMax * p.n < fieldModulus :=
  calc p.sMax * p.n ≤ p.sMax * p.n * p.bOps := Nat.le_mul_of_pos_right _ valid.positive.1
    _ < 2 ^ p.wTs := valid.timestampRange
    _ ≤ 2 ^ 31 := Nat.pow_le_pow_right (by decide) valid.fieldEncoding
    _ < fieldModulus := by decide

/-- The framing separates inputs that are canonical below an index bound under `q`. -/
theorem blocks_injective_below {laneLength : Lane → ℕ} {bound : ℕ} (indices : bound < fieldModulus)
    {x y : HashInput Digest}
    (canonicalX : x.Canonical laneLength bound) (canonicalY : y.Canonical laneLength bound)
    (same : blocks x = blocks y) : x = y := by
  cases x with
  | header lane pd =>
    cases y with
    | header lane' pd' =>
      simp only [blocks, List.cons.injEq, and_true] at same
      rw [headerTag_injective same.1, List.ofFn_injective same.2]
    | chain => simp [blocks] at same
  | chain lane j D P =>
    cases y with
    | header => simp [blocks] at same
    | chain lane' j' D' P' =>
      obtain ⟨hj, -, hP⟩ := canonicalX
      obtain ⟨hj', -, hP'⟩ := canonicalY
      simp only [blocks, List.cons.injEq, and_true] at same
      obtain ⟨tag, ⟨index, digest⟩, packed⟩ := same
      rw [chainTag_injective tag, natWord_injective (hj.trans indices) (hj'.trans indices) index,
        List.ofFn_injective digest, packed_injective hP hP' packed]

/-- Framing of two input lists: if every input is canonical below an index bound under `q`, a
collision of the Poseidon2 chains between the lists is a Poseidon2 transcript collision. -/
theorem collision_transcript_below {ctx : Context (Fin 3 → F) Digest} (concrete : ctx.hash = hash)
    (fits : ctx.plan.FitsField fieldModulus) {bound : ℕ} (indices : bound < fieldModulus)
    {xs ys : List (HashInput Digest)}
    (canonicalX : ∀ x ∈ xs, x.Canonical ctx.plan.laneLength bound)
    (canonicalY : ∀ y ∈ ys, y.Canonical ctx.plan.laneLength bound)
    (collision : CollisionIn ctx.hash xs ys) :
    ∃ a ∈ xs, ∃ b ∈ ys, TranscriptCollision (blocks a) (blocks b) := by
  obtain ⟨a, ha, b, hb, differ, same⟩ := collision
  rw [concrete] at same
  refine ⟨a, ha, b, hb, fun chunksEqual => differ ?_, same⟩
  exact blocks_injective_below indices (canonicalX a ha) (canonicalY b hb)
    (blockChunks_injective (blocks_small_below fits (canonicalX a ha))
      (blocks_small_below fits (canonicalY b hb)) chunksEqual)

/-- Canonical inputs have canonical block lengths. -/
theorem blocks_small {p : Geometry} (fits : p.FitsField fieldModulus) {x : HashInput Digest}
    (canonical : x.Canonical p.laneLength p.n) :
    ∀ b ∈ blocks x, b.length < fieldModulus :=
  blocks_small_below fits canonical

/-- The framing separates canonical inputs. -/
theorem blocks_injective {p : Geometry} (valid : p.Valid) (fits : p.FitsField fieldModulus)
    {x y : HashInput Digest}
    (canonicalX : x.Canonical p.laneLength p.n) (canonicalY : y.Canonical p.laneLength p.n)
    (same : blocks x = blocks y) : x = y := by
  have indices : p.n < fieldModulus := by
    have := fits.belowModulus
    have := valid.exactCover
    have := valid.positive.2.1
    unfold Geometry.cells at *
    nlinarith
  exact blocks_injective_below indices canonicalX canonicalY same

/-- Framing of two input lists: if every input is canonical, a collision of the
Poseidon2 chains between the lists is a Poseidon2 transcript collision. -/
theorem collision_transcript {ctx : Context (Fin 3 → F) Digest} (concrete : ctx.hash = hash)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsField fieldModulus)
    {xs ys : List (HashInput Digest)}
    (canonicalX : ∀ x ∈ xs, x.Canonical ctx.plan.laneLength ctx.plan.n)
    (canonicalY : ∀ y ∈ ys, y.Canonical ctx.plan.laneLength ctx.plan.n)
    (collision : CollisionIn ctx.hash xs ys) :
    ∃ a ∈ xs, ∃ b ∈ ys, TranscriptCollision (blocks a) (blocks b) :=
  collision_transcript_below concrete fits
    (lt_of_le_of_lt (Nat.le_mul_of_pos_left _ valid.positive.2.2.2) (runIndices_lt valid.toValid))
    canonicalX canonicalY collision

variable {σ : Type} {ctx : Context (Fin 3 → F) Digest} {app : Application ctx.plan.toGeometry σ}
  {stmt : Statement σ Digest} {run : List (Invocation σ Digest)}

/-- Framing of the record chains: when the context uses the Poseidon2 chains, a
collision among the hash inputs of an accepted run is a Poseidon2 transcript
collision. -/
theorem runCollision_transcript (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsField fieldModulus) (accepted : Accepts ctx app stmt run) (collision : RunCollision ctx run stmt.segments) :
    ∃ a ∈ runInputs ctx run stmt.segments, ∃ b ∈ runInputs ctx run stmt.segments,
      TranscriptCollision (blocks a) (blocks b) :=
  collision_transcript concrete valid fits (runInputs_canonical valid accepted)
    (runInputs_canonical valid accepted) collision

/-- Deterministic memory soundness with the Poseidon2 chains: an accepted run gives an
execution, or a Poseidon2 transcript collision among its own chain inputs, or a
segment whose challenges pass the product test with unbalanced multisets. -/
theorem poseidon2_soundness (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsField fieldModulus) (accepted : Accepts ctx app stmt run) :
    Attests ctx app stmt run ∨
      (∃ a ∈ runInputs ctx run stmt.segments, ∃ b ∈ runInputs ctx run stmt.segments,
        TranscriptCollision (blocks a) (blocks b)) ∨
      ∃ k < stmt.segments, BadChallenge ctx (segmentView ctx run k) :=
  (soundness valid accepted).imp_right
    (Or.imp_left (runCollision_transcript concrete valid fits accepted))

/-! ### Framing of the whole-run chains -/

namespace WholeRun

/-- Framing of the whole-run chains: when the context uses the Poseidon2 chains, a collision among
the hash inputs of an accepted run is a Poseidon2 transcript collision. The inputs are canonical
below `S_max · N` (`WholeRun.runInputs_canonical`), which is below `q` (`runIndices_lt`). -/
theorem runCollision_transcript {stmt : WholeRun.Statement σ Digest} {proposal : Digest × Digest}
    {run : List (WholeRun.Invocation σ)} {scan : WholeRun.Scan} (concrete : ctx.hash = hash)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsField fieldModulus)
    (accepted : WholeRun.Accepts ctx app stmt proposal run scan)
    (collision : WholeRun.RunCollision ctx (WholeRun.view proposal run scan)) :
    ∃ a ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
      ∃ b ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
        TranscriptCollision (blocks a) (blocks b) :=
  collision_transcript_below concrete fits (runIndices_lt valid.toValid)
    (WholeRun.runInputs_canonical valid accepted) (WholeRun.runInputs_canonical valid accepted)
    collision

/-- Deterministic soundness of the whole-run check with the Poseidon2 chains: an accepted run
attests to its statement, or two of its own chain inputs form a Poseidon2 transcript collision, or
its challenge passes the product test while its multisets are not balanced. -/
theorem poseidon2_soundness {stmt : WholeRun.Statement σ Digest} {proposal : Digest × Digest}
    {run : List (WholeRun.Invocation σ)} {scan : WholeRun.Scan} (concrete : ctx.hash = hash)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsField fieldModulus)
    (accepted : WholeRun.Accepts ctx app stmt proposal run scan) :
    WholeRun.Attests ctx app stmt run ∨
      (∃ a ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
        ∃ b ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
          TranscriptCollision (blocks a) (blocks b)) ∨
      WholeRun.BadChallenge ctx (WholeRun.view proposal run scan) :=
  (WholeRun.soundness valid accepted).imp_right
    (Or.imp_left (runCollision_transcript concrete valid fits accepted))

end WholeRun

end ProtogaLattice.Exec.Memory
