import ProtogaLattice.Implementation.Nebula.Circuit.Framing
import ProtogaLattice.Implementation.Circuits.Gadgets.Sponge
import ProtogaLattice.Implementation.CCS.Computation.Poseidon2

/-!
# The memory transcript as a formal circuit

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. SuperNeo's memory
circuit hashes with nine sponge children on its own framework (`Lifecycle/Nebula/Sponge.lean` at
`4630ccf`). Here the same transcript runs on this project's formal circuit of the permutation,
`Circuit.permBlockFC` (DR-008's `Poseidon2.v1`, which is SuperNeo's), with the state's 16 lanes
as a block, the rate first.

* `stateValues env st`: a block of forms at `env` as the transcript's state.
* `absorbChunks st cs`: each rate chunk of `cs` added to the rate lanes, then the permutation, as
  `Poseidon2.absorbBlock` (`absorbChunks_sound`).
* `formBlocks bs`, `absorbedCircuit bs`: the framed blocks of forms, each its length and then its
  words, cut into padded chunks as `blockChunks` cuts their values, absorbed from the zero state.
  Its rows give `absorbed` of the blocks' values (`absorbedCircuit_sound`).
* `squeezeCircuit st k`: `k` lane-0 reads with a permutation between each two, as `squeezeF`
  reads them (`squeezeCircuit_sound`).
-/

namespace ProtogaLattice.Exec.Memory

open Circuit

local notation "Q" => fieldModulus

/-- A block of forms at `env` as the transcript's state: its 16 lanes, the rate first. -/
def stateValues (env : Circuit.Env Q) (st : LBlock Q) : Poseidon2.State :=
  Duplex.ofBlock (evalBlock env st)

/-- Every form of a block depends only on the columns below `n`. -/
def BlockBelow (st : LBlock Q) (n : ℕ) : Prop := ∀ f ∈ blockList st, f.DependsBelow n

theorem BlockBelow.mono {st : LBlock Q} {n m : ℕ} (h : BlockBelow st n) (le : n ≤ m) :
    BlockBelow st m := fun f hf => (h f hf).mono le

theorem blockBelow_iff {st : LBlock Q} {n : ℕ} :
    BlockBelow st n ↔ (∀ i, (st.1 i).DependsBelow n) ∧ ∀ j, (st.2 j).DependsBelow n := by
  constructor
  · intro h
    refine ⟨fun i => h _ (List.mem_ofFn.mpr ⟨⟨i.val, by omega⟩, ?_⟩),
      fun j => h _ (List.mem_ofFn.mpr ⟨⟨12 + j.val, by omega⟩, ?_⟩)⟩
    · exact dite_eq_left (show i.val < 12 from i.isLt)
    · simp only [show ¬ 12 + j.val < 12 by omega, dite_false]
      exact congrArg st.2 (Fin.ext (show 12 + j.val - 12 = j.val by omega))
  · rintro ⟨hr, hc⟩ f hf
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hf
    split
    · exact hr _
    · exact hc _

/-- The permutation's output block depends only on the columns below its end. -/
theorem permBlockFC_below {st : LBlock Q} {n : ℕ} (h : BlockBelow st n) :
    BlockBelow ((permBlockFC st).main.output n) ((permBlockFC st).main.next n) :=
  blockBelow_iff.mpr (permBlockFC_output_depends h)

theorem ofBlock_toBlock {l : List F} (length : l.length = 16) : Duplex.ofBlock (Duplex.toBlock l) = l := by
  apply List.ext_getElem (by simp [Duplex.ofBlock, length])
  intro i h₁ h₂
  simp only [Duplex.ofBlock, Duplex.toBlock, List.getElem_ofFn]
  split
  · exact List.getD_eq_getElem _ _ h₂
  · rw [List.getD_eq_getElem _ _ (by simp only [Duplex.rate] at *; omega)]
    congr 1
    simp only [Duplex.rate] at *
    omega

/-- One permutation of a block of forms is the transcript's permutation of its values. -/
theorem permBlockFC_values {st : LBlock Q} {n : ℕ} {env : Circuit.Env Q}
    (h : (permBlockFC st).Spec n env) :
    stateValues env ((permBlockFC st).main.output n) = Poseidon2.permute (stateValues env st) := by
  rw [stateValues, permBlockFC_spec h]
  show Duplex.ofBlock (Duplex.toBlock (Exec.Poseidon2.permute Exec.Poseidon2.v1
    (Duplex.ofBlock (evalBlock env st)))) = _
  rw [ofBlock_toBlock]
  · rfl
  · rw [Exec.Poseidon2.length_permute Exec.Poseidon2.v1 (by simp [Duplex.ofBlock])]
    simp [Duplex.ofBlock]

/-! ### Absorb -/

/-- A rate chunk added to the rate lanes. -/
def addChunk (st : LBlock Q) (c : Fin Poseidon2.rate → Lin Q) : LBlock Q :=
  (fun i => st.1 i + c i, st.2)

/-- The rate chunks of `cs` absorbed into `st`: each added to the rate lanes, then the permutation. -/
def absorbChunks : LBlock Q → List (Fin Poseidon2.rate → Lin Q) → FormalCircuit Q (LBlock Q)
  | st, [] => .pureFC st
  | st, c :: cs => (permBlockFC (addChunk st c)).andThen fun st' => absorbChunks st' cs

/-- A chunk of forms at `env`. -/
def chunkValues (env : Circuit.Env Q) (c : Fin Poseidon2.rate → Lin Q) : Fin Poseidon2.rate → F :=
  fun i => (c i).eval env

theorem stateValues_getD (env : Circuit.Env Q) (st : LBlock Q) {i : ℕ} (hi : i < 16) :
    (stateValues env st).getD i 0 =
      if h : i < 12 then (st.1 ⟨i, h⟩).eval env else (st.2 ⟨i - 12, by omega⟩).eval env := by
  rw [stateValues, List.getD_eq_getElem _ _ (by simp [Duplex.ofBlock]; omega)]
  simp only [Duplex.ofBlock, List.getElem_ofFn, evalBlock]

theorem addChunk_values (env : Circuit.Env Q) (st : LBlock Q) (c : Fin Poseidon2.rate → Lin Q) :
    Poseidon2.permute (stateValues env (addChunk st c)) =
      Poseidon2.absorbBlock (stateValues env st) (List.ofFn (chunkValues env c)) := by
  unfold Poseidon2.absorbBlock
  congr 1
  apply List.ext_getElem (by simp [stateValues, Duplex.ofBlock, Poseidon2.width])
  intro i h₁ h₂
  have hi : i < 16 := by simpa [Poseidon2.width] using h₂
  rw [← List.getD_eq_getElem _ 0 h₁, stateValues_getD env _ hi, List.getElem_map,
    List.getElem_range, stateValues_getD env _ hi]
  split
  · next h =>
    rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact h), List.getElem_ofFn]
    simp only [addChunk, Lin.eval_add, chunkValues]
    rfl
  · next h =>
    rw [List.getD_eq_default _ _ (by rw [List.length_ofFn]; simp only [Poseidon2.rate]; omega),
      add_zero]
    rfl

/-- The rows give the transcript state after absorbing the chunks' values. -/
theorem absorbChunks_sound : ∀ (cs : List (Fin Poseidon2.rate → Lin Q)) (st : LBlock Q) (n : ℕ)
    (env : Circuit.Env Q), (absorbChunks st cs).Spec n env →
      stateValues env ((absorbChunks st cs).main.output n) =
        (cs.map (chunkValues env)).foldl (fun s c => Poseidon2.absorbBlock s (List.ofFn c))
          (stateValues env st)
  | [], _, _, _, _ => rfl
  | c :: cs, st, n, env, h => by
    rw [absorbChunks] at h ⊢
    obtain ⟨hp, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, absorbChunks_sound cs _ _ env hrest, permBlockFC_values hp,
      addChunk_values]
    rfl

/-- With a state and chunks below `n`, the assumptions hold, and the result lies below the end. -/
theorem absorbChunks_assumptions : ∀ (cs : List (Fin Poseidon2.rate → Lin Q)) (st : LBlock Q)
    (n : ℕ), BlockBelow st n → (∀ c ∈ cs, ∀ i, (c i).DependsBelow n) →
      (absorbChunks st cs).Assumptions n ∧
        BlockBelow ((absorbChunks st cs).main.output n) ((absorbChunks st cs).main.next n)
  | [], _, _, hst, _ => ⟨trivial, hst⟩
  | c :: cs, st, n, hst, hcs => by
    rw [absorbChunks]
    have hadd : BlockBelow (addChunk st c) n := by
      obtain ⟨hr, hc⟩ := blockBelow_iff.mp hst
      exact blockBelow_iff.mpr ⟨fun i => (hr i).add (hcs c (List.mem_cons_self ..) i), hc⟩
    refine FormalCircuit.andThen_assume (D₁ := fun st' m => BlockBelow st' m)
      (D₂ := fun st' m => BlockBelow st' m) ⟨permBlockFC_assumptions.mpr hadd, permBlockFC_below hadd⟩
      fun st' m hm hst' => ?_
    exact absorbChunks_assumptions cs st' m hst' fun c' hc' i =>
      (hcs c' (List.mem_cons_of_mem _ hc') i).mono hm

theorem absorbChunks_noPre : ∀ (cs : List (Fin Poseidon2.rate → Lin Q)) (st : LBlock Q),
    (absorbChunks st cs).NoPre
  | [], _ => fun _ _ => trivial
  | c :: cs, st => by
    rw [absorbChunks]
    exact FormalCircuit.andThen_noPre (fun _ _ => permBlockFC_pre _ _ _) fun _ => absorbChunks_noPre cs _

/-! ### Framed blocks -/

/-- A list of forms as a list of words at `env`. -/
def wordValues (env : Circuit.Env Q) (xs : List (Lin Q)) : List F := xs.map (·.eval env)

/-- A framed block of forms: its length, then its forms. -/
def formBlock (xs : List (Lin Q)) : List (Lin Q) := .ofConst (natWord xs.length) :: xs

/-- One rate chunk of forms padded with zeros. -/
def formPad (c : List (Lin Q)) : Fin Poseidon2.rate → Lin Q := fun i => c.getD i 0

/-- The padded rate chunks of a list of forms, as `chunks` cuts their values. -/
def formChunks (xs : List (Lin Q)) : List (Fin Poseidon2.rate → Lin Q) :=
  (List.range ((xs.length + Poseidon2.rate - 1) / Poseidon2.rate)).map fun c =>
    formPad ((xs.drop (c * Poseidon2.rate)).take Poseidon2.rate)

/-- The padded chunks of framed blocks of forms, in absorb order. -/
def formBlocks (bs : List (List (Lin Q))) : List (Fin Poseidon2.rate → Lin Q) :=
  bs.flatMap fun b => formChunks (formBlock b)

theorem formChunks_values (env : Circuit.Env Q) (xs : List (Lin Q)) :
    (formChunks xs).map (chunkValues env) = chunks (wordValues env xs) := by
  simp only [formChunks, chunks, wordValues, List.map_map, List.length_map]
  apply List.map_congr_left
  intro c _
  funext i
  simp only [Function.comp_apply, chunkValues, formPad, pad, ← List.map_drop, ← List.map_take]
  exact (Poseidon2.getD_map_zero (e := fun f : Lin Q => f.eval env) (Lin.eval_zero env) _ _).symm

theorem formBlocks_values (env : Circuit.Env Q) (bs : List (List (Lin Q))) :
    (formBlocks bs).map (chunkValues env) = blockChunks (bs.map (wordValues env)) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    rw [formBlocks, List.flatMap_cons, List.map_append, ← formBlocks, ih, List.map_cons,
      blockChunks_cons, formChunks_values]
    congr 2
    simp [formBlock, wordValues, block]

/-- The zero state. -/
def zeroBlock : LBlock Q := (fun _ => 0, fun _ => 0)

theorem stateValues_zero (env : Circuit.Env Q) : stateValues env zeroBlock = Transcript.initialState := by
  apply List.ext_getElem (by simp [stateValues, Duplex.ofBlock, Transcript.initialState,
    Poseidon2.zeroState, Poseidon2.width])
  intro i _ _
  simp only [stateValues, Duplex.ofBlock, List.getElem_ofFn, evalBlock, zeroBlock, Lin.eval_zero,
    Transcript.initialState, Poseidon2.zeroState, List.getElem_replicate]
  split <;> rfl

/-- The framed blocks absorbed from the zero state. -/
def absorbedCircuit (bs : List (List (Lin Q))) : FormalCircuit Q (LBlock Q) :=
  absorbChunks zeroBlock (formBlocks bs)

/-- The rows give `absorbed` of the blocks' values. -/
theorem absorbedCircuit_sound (bs : List (List (Lin Q))) {n : ℕ} {env : Circuit.Env Q}
    (h : (absorbedCircuit bs).Spec n env) :
    stateValues env ((absorbedCircuit bs).main.output n) = absorbed (bs.map (wordValues env)) := by
  rw [absorbedCircuit, absorbChunks_sound _ _ n env h, formBlocks_values, stateValues_zero,
    absorbed, absorbBlocks_eq]

theorem absorbedCircuit_assumptions (bs : List (List (Lin Q))) {n : ℕ}
    (hbs : ∀ b ∈ bs, ∀ x ∈ b, x.DependsBelow n) :
    (absorbedCircuit bs).Assumptions n ∧
      BlockBelow ((absorbedCircuit bs).main.output n) ((absorbedCircuit bs).main.next n) := by
  refine absorbChunks_assumptions _ _ n (blockBelow_iff.mpr ⟨fun _ => Lin.dependsBelow_zero n,
    fun _ => Lin.dependsBelow_zero n⟩) fun c hc i => ?_
  simp only [formBlocks, List.mem_flatMap] at hc
  obtain ⟨b, hb, hc⟩ := hc
  simp only [formChunks, List.mem_map] at hc
  obtain ⟨k, -, rfl⟩ := hc
  simp only [formPad]
  by_cases hi : i.val < ((formBlock b).drop (k * Poseidon2.rate) |>.take Poseidon2.rate).length
  · rw [List.getD_eq_getElem _ _ hi]
    have mem := List.getElem_mem hi
    have : ∀ x ∈ formBlock b, x.DependsBelow n := by
      intro x hx
      simp only [formBlock, List.mem_cons] at hx
      rcases hx with rfl | hx
      · exact Lin.dependsBelow_ofConst _ n
      · exact hbs b hb x hx
    exact this _ (List.mem_of_mem_drop (List.mem_of_mem_take mem))
  · rw [List.getD_eq_default _ _ (by omega)]
    exact Lin.dependsBelow_zero n

/-! ### Squeeze -/

/-- `k` lane-0 reads of `st`, with a permutation between each two, as `squeezeF` reads them. -/
def squeezeCircuit : LBlock Q → ℕ → FormalCircuit Q (List (Lin Q))
  | _, 0 => .pureFC []
  | st, 1 => .pureFC [st.1 0]
  | st, k + 2 => (permBlockFC st).andThen fun st' => (squeezeCircuit st' (k + 1)).mapOut (st.1 0 :: ·)

/-- The `k` lane-0 words of the transcript from state `s`, a permutation between each two. -/
def laneReads (s : Poseidon2.State) : ℕ → List F
  | 0 => []
  | 1 => [s.getD 0 0]
  | k + 2 => s.getD 0 0 :: laneReads (Poseidon2.permute s) (k + 1)

theorem stateValues_lane (env : Circuit.Env Q) (st : LBlock Q) :
    (stateValues env st).getD 0 0 = (st.1 0).eval env := by
  simp [stateValues, Duplex.ofBlock, evalBlock]

theorem squeezeCircuit_sound : ∀ (k : ℕ) (st : LBlock Q) (n : ℕ) (env : Circuit.Env Q),
    (squeezeCircuit st k).Spec n env →
      wordValues env ((squeezeCircuit st k).main.output n) = laneReads (stateValues env st) k
  | 0, _, _, _, _ => rfl
  | 1, st, _, env, _ => by
    simp only [squeezeCircuit, wordValues, laneReads, stateValues_lane]
    rfl
  | k + 2, st, n, env, h => by
    rw [squeezeCircuit] at h ⊢
    obtain ⟨hp, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, wordValues, List.map_cons,
      ← wordValues, squeezeCircuit_sound (k + 1) _ _ env hrest, permBlockFC_values hp, laneReads,
      stateValues_lane]

theorem squeezeCircuit_assumptions : ∀ (k : ℕ) (st : LBlock Q) (n : ℕ), BlockBelow st n →
    (squeezeCircuit st k).Assumptions n ∧
      ∀ x ∈ (squeezeCircuit st k).main.output n, x.DependsBelow ((squeezeCircuit st k).main.next n)
  | 0, _, _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | 1, st, n, hst => ⟨trivial, fun x hx => by
      rw [List.mem_singleton.mp hx]
      exact (blockBelow_iff.mp hst).1 0⟩
  | k + 2, st, n, hst => by
    rw [squeezeCircuit]
    refine FormalCircuit.andThen_assume (D₁ := fun st' m => BlockBelow st' m)
      (D₂ := fun (xs : List (Lin Q)) m => ∀ x ∈ xs, x.DependsBelow m)
      ⟨permBlockFC_assumptions.mpr hst, permBlockFC_below hst⟩
      fun st' m hm hst' => ?_
    obtain ⟨hA, hD⟩ := squeezeCircuit_assumptions (k + 1) st' m hst'
    refine ⟨hA, fun x hx => ?_⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact ((blockBelow_iff.mp hst).1 0).mono (hm.trans ((squeezeCircuit st' (k + 1)).le_next m))
    · exact hD x hx

theorem squeezeCircuit_noPre : ∀ (k : ℕ) (st : LBlock Q), (squeezeCircuit st k).NoPre
  | 0, _ => fun _ _ => trivial
  | 1, _ => fun _ _ => trivial
  | k + 2, st => by
    rw [squeezeCircuit]
    exact FormalCircuit.andThen_noPre (fun _ _ => permBlockFC_pre _ _ _) fun _ =>
      squeezeCircuit_noPre (k + 1) _

end ProtogaLattice.Exec.Memory
