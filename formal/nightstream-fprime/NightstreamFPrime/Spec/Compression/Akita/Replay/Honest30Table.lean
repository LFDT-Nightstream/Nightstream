import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestPrefix
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Local
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundBase
import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30

/-! The table `T_code` of the model on the bytes of given wire messages of a row of `key30.aks`,
and its causality (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Section 10.3).

- `runFrom_bytesOf30`: two families of wire messages and nonces that agree at each stage up to `k`
  give the same run of the replay of their bytes before `c`, when each reading operation before
  `c` is in a stage up to `k` and the first family has `Fit30`: the same result and the same state
  (`runFrom_placed`). So the drawn fold challenges are the same (`stateBefore_bytesOf30_eq`), and
  the absence of a stop moves from the first family to the second (`ran_bytesOf30`).
- `limitAt ops k`: the index of the first reading operation of a stage after `k`. The state
  before it has the challenges that the code draws after the work of the stage `k`, and it reads
  only the data of the stages up to `k` (`limitAt_early`).
- `addressWire a`: the wire messages of an address, with the first message after its last message
  (`Prefix.wire`). `addressWire_wireAddress`: the address of the messages `0 … k` of a proof gives
  them back.
- `challengeAt30₀` to `challengeAt30L` and `weightsAt30`, `weightsAt30₁`: the fold challenges and the
  weights that the code drew, on a state (`challenge30₀_at` to `weights30₁_at`).
- `Stage30`, `stage30 k`: the kind of the stage `k` of the model: the weights of the stages 0 and
  86, the fold stage `starts30` of a level, the draw `j` of the path of a level, or another stage
  (`stage30_values`, `stage30_draw`).
- `drawView`, `foldView`, `workSlot30`, `view30`, `reply30 k s`: the answer of the stage `k` on the
  state `s`: the work slot `workSlot30` with 57 zero work bits, and a view whose `sample` is the
  weights or the draw of the path on `s`, or whose fold slots decode to the fold challenges on `s`.
- `codeTable30 … work respond a`: the table `T_code`. Its answer at an address `a` of the stage
  `k = a.rest.length` is `reply30 k` on the state before `limitAt k` of the replay of the bytes
  `bytesOf30` of `addressWire a`, with the work nonces `work` and the response nonces
  `respond j (wire j)`. Form A of the response admission takes `respond j _ = respondA j`, form B
  takes `respond _ wire = wire.nonce`.
- `codeTable30_wireAddress` (causality): at the address of the messages `0 … k ≤ total` of a proof
  whose family has `Fit30`, `T_code` is `reply30 k` on the state of the replay of the bytes of this
  proof. No stop condition is necessary.
- `codeTable30_none`, `reply30_weights`, `reply30_weights₁`, `reply30_fold₀` to `reply30_foldL`,
  `reply30_draw`: the work slot, the weights, the fold slots and the draws of the answer. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address view withWork workZeros wireAddress)

open Replayer

section Same

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {wires wires' : ℕ → Key30.Wire r E} {work work' respond respond' : ℕ → ℕ}

/-- Two families of wire messages and nonces that agree at each stage up to `k` give the same run
of the replay of their bytes before `c`, when each reading operation before `c` is in a stage up
to `k` and the first family has `Fit30`: the same result and the same state. -/
theorem runFrom_bytesOf30 (fit : Fit30 r pub wires work respond) {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j) {c : ℕ}
    (early : ∀ i < c, ∀ op, pub.ops[i]? = some op → op.reads = true →
      stageAt pub.ops.toList i ≤ k) :
    runFrom pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
        (pub.ops.zipIdx.toList.take c) (channelStart pub) =
      runFrom pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray
        (pub.ops.zipIdx.toList.take c) (channelStart pub) :=
  runFrom_placed pub (dataFit_bytesOf30 fit)
    (honestData_agree fun i lt op at_ reading => datum30_agree agree (early i lt op at_ reading) op)

/-- The state of `runFrom_bytesOf30`: the same state before `c` for both families, with the same
drawn fold challenges and the same recorded values. -/
theorem stateBefore_bytesOf30_eq (fit : Fit30 r pub wires work respond) {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j) {c : ℕ}
    (early : ∀ i < c, ∀ op, pub.ops[i]? = some op → op.reads = true →
      stageAt pub.ops.toList i ≤ k) :
    stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops c =
      stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray pub.ops c :=
  congrArg Prod.snd (runFrom_bytesOf30 fit agree early)

/-- The absence of a stop before `c` moves from the first family of `runFrom_bytesOf30` to the
second. -/
theorem ran_bytesOf30 (fit : Fit30 r pub wires work respond) {k : ℕ}
    (agree : ∀ j ≤ k, wires j = wires' j ∧ work j = work' j ∧ respond j = respond' j) {c : ℕ}
    (early : ∀ i < c, ∀ op, pub.ops[i]? = some op → op.reads = true →
      stageAt pub.ops.toList i ≤ k)
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires' work' respond')).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () := by
  rw [← runFrom_bytesOf30 fit agree early]
  exact ran

end Same

section Limit

/-- The index of the first reading operation of a stage after `k`, or the end of the script. -/
noncomputable def limitAt (ops : List Op) (k : ℕ) : ℕ :=
  @Nat.find (fun c => ops.length ≤ c ∨ ∃ op, ops[c]? = some op ∧ op.reads = true ∧
    k < stageAt ops c) (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩

/-- Each reading operation before `limitAt ops k` is in a stage up to `k`. -/
theorem limitAt_early (ops : List Op) (k : ℕ) {i : ℕ} (lt : i < limitAt ops k) {op : Op}
    (at_ : ops[i]? = some op) (reading : op.reads = true) : stageAt ops i ≤ k := by
  have outside := @Nat.find_min _ (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩ i lt
  by_contra late
  exact outside (Or.inr ⟨op, at_, reading, by omega⟩)

/-- The wire message `j` of an address: the message `j` of the address, and the first message
after its last message (`Extract.Prefix.wire`). -/
def addressWire {Wire : Type} {total : ℕ} (a : Address Wire total) : ℕ → Wire
  | 0 => a.first
  | j + 1 => (a.rest[j]?).getD a.first

/-- The address of the messages `0 … k` of a proof has `k` later messages for `k ≤ total`. -/
theorem length_wireAddress {Wire : Type} (proof : ℕ → Wire) {total k : ℕ} (inside : k ≤ total) :
    (wireAddress proof total k).rest.length = k := by
  simp [wireAddress, Nat.min_eq_left inside]

/-- The address of the messages `0 … k` of a proof gives them back. -/
theorem addressWire_wireAddress {Wire : Type} (proof : ℕ → Wire) {total k : ℕ}
    (inside : k ≤ total) {j : ℕ} (le : j ≤ k) :
    addressWire (wireAddress proof total k) j = proof j := by
  cases j with
  | zero => rfl
  | succ j =>
      simp only [addressWire, wireAddress, Nat.min_eq_left inside]
      rw [List.getElem?_map, List.getElem?_range (by omega)]
      rfl

end Limit

section Challenges

variable (r : Key30.Row) (s : Replayer)

/-- The fold challenges of the root fold that the code drew, on the state `s`. -/
noncomputable def challengeAt30₀ (b : (Key30.root r).Block) :
    Rq ((Key30.root r).carrierDegree b.1) :=
  Poly.toRq _ ((drawnCarrier (Key30.root r) s 0 ((groupOrder 3).symm b.1)).getD b.2
    (Poly.zero ((Key30.root r).carrierDegree b.1)))

/-- The fold challenges of level 1 that the code drew, on the state `s`. -/
noncomputable def challengeAt30₁ (b : (Key30.level₁ r).Block) :
    Rq ((Key30.level₁ r).carrierDegree b.1) :=
  Poly.toRq _ ((drawnCarrier (Key30.level₁ r) s 1 ((groupOrder 2).symm b.1)).getD b.2
    (Poly.zero ((Key30.level₁ r).carrierDegree b.1)))

/-- The fold challenges of the packing level `ℓ` of the shape `L` that the code drew, on `s`. -/
noncomputable def challengePackAt30 (ℓ : ℕ) (L : Common.Level) (i : Fin L.shape.blocks) :
    Rq L.opening.carrierDegree :=
  Poly.toRq _ (((drawnIn s ℓ 0).map fun c =>
    Poly.ofSparse L.opening.carrierDegree (c.map fun x =>
      (x.1 / (L.shape.innerDegree / L.opening.carrierDegree), x.2))).getD i
        (Poly.zero L.opening.carrierDegree))

/-- The fold challenges of the trace level `ℓ` of the shape `L` that the code drew, on `s`. -/
noncomputable def challengeTraceAt30 (ℓ : ℕ) (L : Common.Level) (i : Fin L.shape.blocks) :
    Rq L.shape.innerDegree :=
  Poly.toRq L.shape.innerDegree (((drawnIn s ℓ 0).map
    (Poly.ofSparse L.shape.innerDegree)).getD i (Poly.zero L.shape.innerDegree))

/-- The fold challenges of the terminal that the code drew, on `s`. -/
noncomputable def challengeAt30L : Fin Key30.terminal.blocks → Rq Key30.terminal.innerDegree :=
  challengesOf Key30.terminal (terminalChallengesIn s 7)

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The weights `ϑ` of the batching root that the code drew, on `s`. -/
noncomputable def weightsAt30 (g : Fin 3) : E :=
  ((recordedIn s ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into

/-- The weights `ϑ` of the batching stage of level 1 that the code drew, on `s`. -/
noncomputable def weightsAt30₁ (g : Fin 2) : E :=
  ((recordedIn s ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

theorem challenge30₀_at :
    challenge30₀ r pub proof messages = challengeAt30₀ r (fused30 pub proof messages 0) := rfl

theorem challenge30₁_at :
    challenge30₁ r pub proof messages = challengeAt30₁ r (fused30 pub proof messages 1) := rfl

theorem challengePack30_at (ℓ : ℕ) (L : Common.Level) :
    challengePack30 pub proof messages ℓ L = challengePackAt30 (fused30 pub proof messages ℓ) ℓ L :=
  rfl

theorem challengeTrace_at (ℓ : ℕ) (L : Common.Level) :
    challengeTrace pub proof messages ℓ L = challengeTraceAt30 (fused30 pub proof messages ℓ) ℓ L :=
  rfl

theorem challenge30L_at :
    challenge30L pub proof messages = challengeAt30L (terminalState30 pub proof messages) := rfl

theorem weights30_at [Fintype E] [DecidableEq E] :
    weights30 pub proof messages E = weightsAt30 (fused30 pub proof messages 0) E := rfl

theorem weights30₁_at [Fintype E] [DecidableEq E] :
    weights30₁ pub proof messages E = weightsAt30₁ (fused30 pub proof messages 1) E := rfl

end Challenges

section Stages

/-- The kind of a stage of the model of a row of `key30.aks`: the weights of the batching root
(stage 0) and of the batching stage of level 1 (stage 86), the fold stage of the level `ℓ`
(`starts30`; the terminal for `ℓ = 7`), the draw `j` of the path of the level `ℓ`, and the other
stages. -/
inductive Stage30 where
  | weights
  | weights₁
  | fold (ℓ : ℕ)
  | draw (ℓ : Fin 7) (j : ℕ)
  | other
deriving DecidableEq

/-- The stage after the last draw of the path of each level: the batching stage 86 of level 1
after the root, and the fold stage of the next level or of the terminal. -/
def ends30 : List ℕ := [86, 166, 236, 319, 398, 492, 586]

/-- The kind of the stage `k`: the draws of the level `ℓ` are the stages strictly between
`starts30` and `ends30` of `ℓ`, and the draw `j` is the stage `first30 ℓ + j`. -/
def stage30 (k : ℕ) : Stage30 :=
  if k = 0 then .weights else if k = 86 then .weights₁ else
    match (List.range 8).find? (fun ℓ => starts30.getD ℓ 0 == k) with
    | some ℓ => .fold ℓ
    | none =>
        match ((List.finRange 7).find? (fun ℓ : Fin 7 =>
            decide (starts30.getD ℓ 0 < k ∧ k < ends30.getD ℓ 0)) : Option (Fin 7)) with
        | some ℓ => .draw ℓ (k - first30 ℓ)
        | none => .other

/-- The kinds of the weights stages and of the fold stages. -/
theorem stage30_values : stage30 0 = .weights ∧ stage30 86 = .weights₁ ∧
    ∀ ℓ < 8, stage30 (starts30.getD ℓ 0) = .fold ℓ := by
  decide

/-- The stages strictly between `starts30` and `ends30` of the level `ℓ` are its draws. -/
theorem stage30_draw : ∀ k < 587, ∀ ℓ : Fin 7, starts30.getD ℓ 0 < k → k < ends30.getD ℓ 0 →
    stage30 k = .draw ℓ (k - first30 ℓ) := by
  decide +kernel

end Stages

section Views

variable {Reply : Type} [Fintype Reply] [Nonempty Reply]

/-- A view whose challenge `sample` of the type `C` is `c`, when one exists. -/
noncomputable def drawView (C : Type) [Fintype C] [Nonempty C] (c : C) : Reply :=
  Classical.epsilon fun reply => Extract.sample Reply C reply = c

/-- With a fair decoder, the challenge of `drawView` is `c` (`Extract.sample_surjective`). -/
theorem sample_drawView {C : Type} [Fintype C] [Nonempty C]
    (fair : ∃ decode : Reply → C, Extract.Fair decode) (c : C) :
    Extract.sample Reply C (drawView C c) = c :=
  Classical.epsilon_spec (Extract.sample_surjective fair c)

/-- A view whose slot at the coordinate `coordinate b` decodes to `c b`, when such a slot
exists. -/
noncomputable def foldView {Block Coord Slot : Type} {Ring : Block → Type} [Nonempty Slot]
    (coordinate : Block → Coord) (decode : (b : Block) → Slot → Option (Ring b))
    (c : (b : Block) → Ring b) : Coord → Slot :=
  Function.extend coordinate (fun b => Classical.epsilon fun slot => decode b slot = some (c b))
    fun _ => Classical.arbitrary Slot

/-- With injective coordinates and a slot for each challenge, the slots of `foldView` decode to
the challenges. -/
theorem foldView_decode {Block Coord Slot : Type} {Ring : Block → Type} [Nonempty Slot]
    {coordinate : Block → Coord} (decode : (b : Block) → Slot → Option (Ring b))
    {c : (b : Block) → Ring b} (injective : Function.Injective coordinate)
    (found : ∀ b, ∃ slot, decode b slot = some (c b)) (b : Block) :
    decode b (foldView coordinate decode c (coordinate b)) = some (c b) := by
  unfold foldView
  rw [injective.extend_apply]
  exact Classical.epsilon_spec (found b)

variable (E : Type) [Field E] [Fintype E]

/-- The work slot of each answer of `T_code`: a slot with 57 zero work bits. -/
noncomputable def workSlot30 : CodeSlot E :=
  Classical.epsilon (· ∈ workZeros (CodeSlot E) 57)

theorem workSlot30_mem : workSlot30 E ∈ workZeros (CodeSlot E) 57 :=
  Classical.epsilon_spec (Finset.card_pos.mp (by
    rw [Extract.workZeros_card]
    exact Nat.div_pos ((Nat.pow_le_pow_right (by decide) (by decide)).trans Common.card_codeSlot)
      (Nat.two_pow_pos _)))

/-- The finite challenge space of a draw. -/
@[reducible] noncomputable def spaceFintype (d : Draw) : Fintype (d.Space E) :=
  match d with
  | .one .. => (inferInstance : Fintype E)
  | .many _ count => (inferInstance : Fintype (Fin count → E))

omit [Fintype E] in
theorem spaceNonempty (d : Draw) : Nonempty (d.Space E) :=
  match d with
  | .one .. => (inferInstance : Nonempty E)
  | .many _ count => (inferInstance : Nonempty (Fin count → E))

end Views

section Table

variable (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] (r : Key30.Row)
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "codeL" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.terminal.innerDegree))

/-- The view of the fold stage of the level `ℓ` (the terminal for `ℓ = 7`) on the state `s`: the
slots at the coordinates of the level decode with the decoder of `tower30` to the fold challenges
that the code drew. -/
noncomputable def foldView30 (ℓ : ℕ) (s : Replayer) : Coord → CodeSlot E :=
  match ℓ with
  | 0 => foldView block (fun b => Key30.rootDecode E r b.1) (challengeAt30₀ r s)
  | 1 => foldView block₁ (fun b => Key30.decode₁ E r b.1) (challengeAt30₁ r s)
  | 2 => foldView block₂ (fun _ => code₂) (challengePackAt30 s 2 (Key30.level₂ r))
  | 3 => foldView block₃ (fun _ => code₃) (challengePackAt30 s 3 (Key30.level₃ r))
  | 4 => foldView block₄ (fun _ => code₄) (challengeTraceAt30 s 4 Key30.level₄)
  | 5 => foldView block₅ (fun _ => code₅) (challengeTraceAt30 s 5 Key30.level₅)
  | 6 => foldView block₆ (fun _ => code₆) (challengeTraceAt30 s 6 Key30.level₆)
  | 7 => foldView blockL (fun _ => codeL) (challengeAt30L s)
  | _ => fun _ => Classical.arbitrary (CodeSlot E)

/-- The view of the answer of the stage `k` on the state `s`: the weights of the stages 0 and 86,
the fold slots of a fold stage, and the draw of the path of a level, each from `s`. -/
noncomputable def view30 (k : ℕ) (s : Replayer) : Coord → CodeSlot E :=
  match stage30 k with
  | .weights => drawView (Fin 3 → E) (weightsAt30 s E)
  | .weights₁ => drawView (Fin 2 → E) (weightsAt30₁ s E)
  | .fold ℓ => foldView30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL ℓ s
  | .draw ℓ j =>
      match (draws30 r ℓ)[j]? with
      | some d => @drawView _ _ _ (d.Space E) (spaceFintype E d) (spaceNonempty E d) (d.value E s)
      | none => fun _ => Classical.arbitrary (CodeSlot E)
  | .other => fun _ => Classical.arbitrary (CodeSlot E)

/-- The answer of the stage `k` on the state `s`: the work slot `workSlot30` and the view
`view30`. -/
noncomputable def reply30 (k : ℕ) (s : Replayer) : Option Coord → CodeSlot E :=
  withWork (workSlot30 E) (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s)

variable (pub : Public)

/-- The state before the operation `c` of the replay of the bytes `bytesOf30` of the wire messages
`wires` with the nonces `work` and `respond`. -/
noncomputable def bytesState30 (wires : ℕ → Key30.Wire r E) (work respond : ℕ → ℕ) (c : ℕ) :
    Replayer :=
  stateBefore pub (encodeProof pub.ops
    (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
    (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops c

/-- The table `T_code` of the model: at an address `a` of the stage `k = a.rest.length`, the answer
`reply30 k` on the state before `limitAt k` of the replay of the bytes of the wire messages
`addressWire a`, with the work nonces `work` and the response nonce `respond j (wire j)` of each
stage `j`. -/
noncomputable def codeTable30 (work : ℕ → ℕ) (respond : ℕ → Key30.Wire r E → ℕ) {total : ℕ}
    (a : Address (Key30.Wire r E) total) : Option Coord → CodeSlot E :=
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL a.rest.length
    (bytesState30 E r pub (addressWire a) work (fun j => respond j (addressWire a j))
      (limitAt pub.ops.toList a.rest.length))

/-- Causality of `T_code`: at the address of the messages `0 … k` of a proof, for `k ≤ total`,
`T_code` is the answer `reply30 k` on the state before `limitAt k` of the replay of the bytes of
the proof, when the family of the proof has `Fit30`. -/
theorem codeTable30_wireAddress (work : ℕ → ℕ) (respond : ℕ → Key30.Wire r E → ℕ)
    {proof : ℕ → Key30.Wire r E} (fit : Fit30 r pub proof work fun j => respond j (proof j))
    {total k : ℕ} (inside : k ≤ total) :
    codeTable30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub work respond
        (wireAddress proof total k) =
      reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
        (bytesState30 E r pub proof work (fun j => respond j (proof j))
          (limitAt pub.ops.toList k)) := by
  unfold codeTable30
  rw [length_wireAddress proof inside]
  congr 1
  refine (stateBefore_bytesOf30_eq fit (k := k) (fun j le => ?_) fun i lt op at_ reading => ?_).symm
  · rw [addressWire_wireAddress proof inside le]
    exact ⟨rfl, rfl, rfl⟩
  · exact limitAt_early pub.ops.toList k lt (by rwa [Array.getElem?_toList]) reading

/-- The work slot of each answer of `T_code` has 57 zero work bits. -/
theorem codeTable30_none (work : ℕ → ℕ) (respond : ℕ → Key30.Wire r E → ℕ) {total : ℕ}
    (a : Address (Key30.Wire r E) total) :
    codeTable30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub work respond a none ∈
      workZeros (CodeSlot E) 57 :=
  workSlot30_mem E

variable {k : ℕ} (s : Replayer)

/-- At the stage 0 with a fair decoder, the weights of the answer are the weights that the code
drew on `s`. -/
theorem reply30_weights (stage : stage30 k = .weights)
    (fair : ∃ decode : (Coord → CodeSlot E) → Fin 3 → E, Extract.Fair decode) :
    Extract.sample (Coord → CodeSlot E) (Fin 3 → E)
      (view (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s)) =
        weightsAt30 s E := by
  show Extract.sample _ _ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s) = _
  simp only [view30, stage]
  exact sample_drawView fair _

/-- At the stage 86 with a fair decoder, the weights of the answer are the weights of level 1 that
the code drew on `s`. -/
theorem reply30_weights₁ (stage : stage30 k = .weights₁)
    (fair : ∃ decode : (Coord → CodeSlot E) → Fin 2 → E, Extract.Fair decode) :
    Extract.sample (Coord → CodeSlot E) (Fin 2 → E)
      (view (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s)) =
        weightsAt30₁ s E := by
  show Extract.sample _ _ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s) = _
  simp only [view30, stage]
  exact sample_drawView fair _

/-- At the draw `j` of the path of the level `ℓ` with a fair decoder, the challenge of the answer
for each finite form of its space is the draw on `s`. -/
theorem reply30_draw {ℓ : Fin 7} {j : ℕ} (stage : stage30 k = .draw ℓ j) {d : Draw}
    (found : (draws30 r ℓ)[j]? = some d)
    (fair : ∃ decode : (Coord → CodeSlot E) → d.Space E,
      @Extract.Fair _ _ _ (spaceFintype E d) decode)
    (finite : Fintype (d.Space E)) (nonempty : Nonempty (d.Space E)) :
    @Extract.sample (Coord → CodeSlot E) _ (d.Space E) finite nonempty
      (view (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s)) =
        d.value E s := by
  obtain rfl : finite = spaceFintype E d := Subsingleton.elim _ _
  show @Extract.sample _ _ _ (spaceFintype E d) nonempty
    (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s) = _
  simp only [view30, stage, found]
  exact @sample_drawView _ _ _ _ (spaceFintype E d) nonempty fair _

/-- At the fold stage of the root, the slots of the answer decode to the fold challenges that the
code drew on `s`, when the coordinates are injective and each challenge has a slot. -/
theorem reply30_fold₀ (stage : stage30 k = .fold 0) (injective : Function.Injective block)
    (found : ∀ b, ∃ slot, Key30.rootDecode E r b.1 slot = some (challengeAt30₀ r s b))
    (b : (Key30.root r).Block) :
    Key30.rootDecode E r b.1
        (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (some (block b))) =
      some (challengeAt30₀ r s b) := by
  show Key30.rootDecode E r b.1
    (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block b)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun b => Key30.rootDecode E r b.1) injective found b

/-- `reply30_fold₀` for level 1. -/
theorem reply30_fold₁ (stage : stage30 k = .fold 1) (injective : Function.Injective block₁)
    (found : ∀ b, ∃ slot, Key30.decode₁ E r b.1 slot = some (challengeAt30₁ r s b))
    (b : (Key30.level₁ r).Block) :
    Key30.decode₁ E r b.1
        (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (some (block₁ b))) =
      some (challengeAt30₁ r s b) := by
  show Key30.decode₁ E r b.1
    (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₁ b)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun b => Key30.decode₁ E r b.1) injective found b

/-- `reply30_fold₀` for level 2. -/
theorem reply30_fold₂ (stage : stage30 k = .fold 2) (injective : Function.Injective block₂)
    (found : ∀ i, ∃ slot, code₂ slot = some (challengePackAt30 s 2 (Key30.level₂ r) i))
    (i : Fin (Key30.level₂ r).shape.blocks) :
    code₂ (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (block₂ i))) = some (challengePackAt30 s 2 (Key30.level₂ r) i) := by
  show code₂ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₂ i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => code₂) injective found i

/-- `reply30_fold₀` for level 3. -/
theorem reply30_fold₃ (stage : stage30 k = .fold 3) (injective : Function.Injective block₃)
    (found : ∀ i, ∃ slot, code₃ slot = some (challengePackAt30 s 3 (Key30.level₃ r) i))
    (i : Fin (Key30.level₃ r).shape.blocks) :
    code₃ (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (block₃ i))) = some (challengePackAt30 s 3 (Key30.level₃ r) i) := by
  show code₃ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₃ i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => code₃) injective found i

/-- `reply30_fold₀` for level 4. -/
theorem reply30_fold₄ (stage : stage30 k = .fold 4) (injective : Function.Injective block₄)
    (found : ∀ i, ∃ slot, code₄ slot = some (challengeTraceAt30 s 4 Key30.level₄ i))
    (i : Fin Key30.level₄.shape.blocks) :
    code₄ (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (block₄ i))) = some (challengeTraceAt30 s 4 Key30.level₄ i) := by
  show code₄ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₄ i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => code₄) injective found i

/-- `reply30_fold₀` for level 5. -/
theorem reply30_fold₅ (stage : stage30 k = .fold 5) (injective : Function.Injective block₅)
    (found : ∀ i, ∃ slot, code₅ slot = some (challengeTraceAt30 s 5 Key30.level₅ i))
    (i : Fin Key30.level₅.shape.blocks) :
    code₅ (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (block₅ i))) = some (challengeTraceAt30 s 5 Key30.level₅ i) := by
  show code₅ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₅ i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => code₅) injective found i

/-- `reply30_fold₀` for level 6. -/
theorem reply30_fold₆ (stage : stage30 k = .fold 6) (injective : Function.Injective block₆)
    (found : ∀ i, ∃ slot, code₆ slot = some (challengeTraceAt30 s 6 Key30.level₆ i))
    (i : Fin Key30.level₆.shape.blocks) :
    code₆ (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (block₆ i))) = some (challengeTraceAt30 s 6 Key30.level₆ i) := by
  show code₆ (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (block₆ i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => code₆) injective found i

/-- `reply30_fold₀` for the terminal. -/
theorem reply30_foldL (stage : stage30 k = .fold 7) (injective : Function.Injective blockL)
    (found : ∀ i, ∃ slot, codeL slot = some (challengeAt30L s i)) (i : Fin Key30.terminal.blocks) :
    codeL (reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s
      (some (blockL i))) = some (challengeAt30L s i) := by
  show codeL (view30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k s (blockL i)) = _
  simp only [view30, stage, foldView30]
  exact foldView_decode (fun _ => codeL) injective found i

end Table

end NightstreamFPrime.Spec.Compression.Akita.Replay
