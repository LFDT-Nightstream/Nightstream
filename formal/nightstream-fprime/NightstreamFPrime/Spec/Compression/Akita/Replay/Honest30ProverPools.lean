import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Prover

/-! The probe transfer and the pools of the model honest prover with the response nonce search on
the table `codeTableB30` of a row of `key30.aks` (Akita revision `d50f700`,
`first_jointly_accepted_nonce`, `VerifierFoldDraw`; ePrint 2026/1983, revision of 2026-11-23,
Lemma 10.7, (150) and Section 10.3).

- `stepOk_of_ran`: a run with no stop before `m` gives `StepOk` at each `c < m`.
- `workAt30_eq`: the work of the stage `s < 587` of a script of `layout30` is the work of the stage
  table.
- `window30_of_probe`: when the wire messages `wires` agree with the candidate wire messages of
  the probe `codeProbe30` up to the stage `s` of the candidate, the probe moves to the bytes of
  `wires`: a run with no stop before the response nonce of the stage `s` has no stop before
  `limitAt s` (`runFrom_bytesOf30`, `workB30_agree` and the split of the run at the response
  nonce).
- `listWire_honest30`: the candidate wire messages of a prefix of the moves of `honest30` are the
  wire messages of `honest30` up to the length of the prefix. `windows30_honest`: under
  `Admitted30` with the probe `codeProbe30`, the window of each fold stage of the bytes of
  `honest30` has no stop.
- `isSqueezeOp`, `squeezeFits30` (kernel computation per row), `squeeze30_window`: each draw of
  fold challenges of a script of `layout30` is among the draws after the work of a fold stage.
- `pools30_honest`: with `PoolsField30`, the step of each pool of the bytes of `honest30` has no
  stop after a run with no stop before it. `pools30_of_ran`: `Pools` after a run with no stop
  before `limitAt 586`. `worked30_honest`: the step of each work of these bytes with `PowFound30`
  has no stop after a run with no stop before it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix Page wireAddress workZeros
  lastWire)

open Replayer

section Steps

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- A run with no stop before `m` has no stop at the step of each `c < m`. -/
theorem stepOk_of_ran {m c : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take m) (channelStart pub)).1 =
      .ok ())
    (lt : c < m) : StepOk pub proof messages c := by
  intro op at_
  have upto := runFrom_take_ok pub proof messages _ (c + 1) _ ran
  rw [List.take_take, Nat.min_eq_left lt] at upto
  exact (stateBefore_succ pub proof messages pub.ops at_ upto).1

variable {r : Key30.Row}

/-- The work of the stage `s < 587` of a script of `layout30 r` is the work of the stage table. -/
theorem workAt30_eq (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {s : ℕ} (inside : s < 587) :
    workAt pub.ops.toList s = (stageTable30 r).work s := by
  have erased := erased30 layout scripted
  have bits : (stageTable30 r).Bits pub :=
    (closed30 member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  obtain ⟨site, level, at_⟩ := bits s inside
  rw [(stageTable30 r).stageIndex_lt pub inside] at at_
  have back := workAt_stageAt (ops := pub.ops.toList) (by rwa [Array.getElem?_toList])
    (show isWork (Op.work site level ((stageTable30 r).bits s)) = true from rfl)
  rwa [stageAt_work30 member erased inside] at back

end Steps

section Squeezes

/-- The operation is a draw of the fold challenges of a group. -/
def isSqueezeOp : Op → Bool
  | .squeeze .. => true
  | _ => false

/-- Each draw of the fold challenges of a group in the skeleton of `layout30 r` is among the draws
after the work of a fold stage `starts30`. -/
def squeezeFits30 (r : Key30.Row) : Bool :=
  ((sk30 r).filter fun x => isSqueezeOp x.1).all fun x => (List.range 8).any fun ℓ =>
    decide ((stageTable30 r).work (starts30.getD ℓ 0) < x.2 ∧
      x.2 < drawEnd30 r (starts30.getD ℓ 0))

theorem squeezeFits30_w26 : squeezeFits30 Key30.w26 = true := by decide +kernel

theorem squeezeFits30_w27 : squeezeFits30 Key30.w27 = true := by decide +kernel

theorem squeezeFits30_of {r : Key30.Row} (member : r ∈ Key30.rows) : squeezeFits30 r = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact squeezeFits30_w26
  · exact squeezeFits30_w27

/-- The fold stages are stages of the script. -/
theorem starts30_lt : ∀ ℓ < 8, starts30.getD ℓ 0 < 587 := by decide

/-- Each draw of the fold challenges of a group in a script of `layout30 r` is among the draws
after the work of a fold stage `s = starts30.getD ℓ 0`: after the work of `s` and before
`drawEnd30 r s`. -/
theorem squeeze30_window {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c level group : ℕ} {G : FoldGroup}
    (at_ : pub.ops[c]? = some (.squeeze level group G)) :
    ∃ ℓ < 8, (stageTable30 r).work (starts30.getD ℓ 0) < c ∧
      c < drawEnd30 r (starts30.getD ℓ 0) := by
  have listed := mem30_of (erased30 layout scripted) (p := isSqueezeOp) at_ rfl
  obtain ⟨x, found, rfl⟩ := List.mem_map.mp listed
  obtain ⟨ℓ, range, holds⟩ :=
    List.any_eq_true.mp (List.all_eq_true.mp (squeezeFits30_of member) x found)
  exact ⟨ℓ, List.mem_range.mp range, of_decide_eq_true holds⟩

/-- `Pools` of a run with no stop before `limitAt 586` of a script of `layout30 r`, with the field
pools `PoolsField30`: each draw of fold challenges is before `limitAt` of its fold stage. -/
theorem pools30_of_ran {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {proof : ByteArray}
    {messages : Array Message} (fields : PoolsField30 pub proof messages)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList 586))
      (channelStart pub)).1 = .ok ()) :
    Pools pub proof messages := by
  intro c op at_ pool
  cases op with
  | challenge key count => exact fields c key count at_
  | squeeze level group G =>
      obtain ⟨ℓ, below, -, within⟩ := squeeze30_window member layout scripted at_
      have lower := drawEnd30_le member (erased30 layout scripted) (starts30_lt ℓ below)
      have mono := limitAt_mono pub.ops.toList (Nat.le_of_lt_succ (starts30_lt ℓ below))
      exact stepOk_of_ran ran (by omega)
  | _ => cases pool

end Squeezes

section Probe

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)
  {wires : ℕ → Key30.Wire r E}

local notation "dataOf" =>
  bytesOf30 r pub wires (workB30 E r pub wires) fun j => Fin.val (Extract.Page.nonce (wires j))

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 (dataOf)))

local notation "placedMsgs" => List.toArray (Encode.place pub.ops.toList 0 (dataOf))

/-- The probe `codeProbe30` of candidate wire messages moves to the bytes of wire messages
`wires` that agree with the candidates up to the stage `s` of the candidate: a run of the bytes of
`wires` with no stop before the response nonce of the stage (`workAt s - 1`) has no stop before
`limitAt s`. -/
theorem window30_of_probe (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) {first : Key30.Wire r E}
    {later : List (Key30.Wire r E)} (agree : ∀ j ≤ later.length, listWire first later j = wires j)
    (ordered : workAt pub.ops.toList later.length - 1 ≤ limitAt pub.ops.toList later.length)
    (ℓ : Fin 8) (probe : codeProbe30 E r pub ℓ first later)
    (before : (runFrom pub (placedProof) (placedMsgs)
      (pub.ops.zipIdx.toList.take (workAt pub.ops.toList later.length - 1))
      (channelStart pub)).1 = .ok ()) :
    (runFrom pub (placedProof) (placedMsgs)
      (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList later.length))
      (channelStart pub)).1 = .ok () := by
  have fit : Fit30 r pub wires (workB30 E r pub wires) fun j => Fin.val (Extract.Page.nonce (wires j)) :=
    fit30_of E r pub (fun _ _ _ _ at_ => workB30_lt E r pub _ at_) digests payload
  have same : ∀ j ≤ later.length, wires j = listWire first later j ∧
      workB30 E r pub wires j = workB30 E r pub (listWire first later) j ∧
      Fin.val (Extract.Page.nonce (wires j)) =
        Fin.val (Extract.Page.nonce (listWire first later j)) := by
    intro j le
    have wired := (agree j le).symm
    refine ⟨wired, workB30_agree E r pub digests payload (fun i le' => (agree i le').symm) j le, ?_⟩
    rw [wired]
  have early : ∀ {c : ℕ}, c ≤ limitAt pub.ops.toList later.length → ∀ i < c, ∀ op,
      pub.ops[i]? = some op → op.reads = true → stageAt pub.ops.toList i ≤ later.length :=
    fun le i lt op at_ reading =>
      limitAt_early pub.ops.toList later.length (by omega) (by rwa [Array.getElem?_toList]) reading
  rw [runFrom_bytesOf30 fit same (early le_rfl)]
  rw [runFrom_bytesOf30 fit same (early ordered)] at before
  have cut : pub.ops.zipIdx.toList.take (limitAt pub.ops.toList later.length) =
      pub.ops.zipIdx.toList.take (workAt pub.ops.toList later.length - 1) ++
        (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList later.length)).drop
          (workAt pub.ops.toList later.length - 1) := by
    conv_lhs => rw [← List.take_append_drop (workAt pub.ops.toList later.length - 1)
      (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList later.length))]
    rw [List.take_take, Nat.min_eq_left ordered]
  rw [cut, runFrom_append_fst]
  exact ⟨before, probe⟩

/-- On the bytes of wire messages `wires` with `PowFound30`, the step of each work has no stop
after a run with no stop before it: the work event in the form of a first stop. -/
theorem worked30_before (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : PayloadFit30 E r pub wires) (found : PowFound30 pub (placedProof) (placedMsgs)) :
    ∀ c site level bits, pub.ops[c]? = some (.work site level bits) →
      (runFrom pub (placedProof) (placedMsgs) (pub.ops.zipIdx.toList.take c)
        (channelStart pub)).1 = .ok () → StepOk pub (placedProof) (placedMsgs) c :=
  fun _ _ _ _ at_ before => stepOk_work30 E r pub digests payload found at_ before

end Probe

section Listed

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows} (I : Key30.Search30 r member E Coord total)
  (table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E)

/-- The candidate wire messages `listWire` of a prefix of the moves of `honest30` are the wire
messages of `honest30` up to the length of the prefix. -/
theorem listWire_honest30 {e : List ((Option Coord → CodeSlot E) × Key30.Wire r E)}
    (pre : e <+: Key30.early₉ I table ++ Key30.step₁₀ I table) :
    ∀ j ≤ (e.map Prod.snd).length, listWire I.first (e.map Prod.snd) j = Key30.honest30 I table j
  | 0, _ => (ite_eq_left rfl).symm
  | j + 1, le => by
      have lt : j < e.length := by simpa using le
      obtain ⟨rest, full⟩ := pre
      show ((e.map Prod.snd)[j]?).getD I.first = Key30.honest30 I table (j + 1)
      unfold Key30.honest30
      rw [ite_eq_right (Nat.succ_ne_zero j), Nat.add_sub_cancel, ← full,
        List.getElem?_append_left lt, List.getElem?_map]

end Listed

section Honest

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {r : Key30.Row}
  (member : r ∈ Key30.rows) (pub : Public) (block : (Key30.root r).Block → Coord)
  (block₁ : (Key30.level₁ r).Block → Coord) (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total : ℕ) {tables : Fin 3 → Table} {places : Fin 3 → List E}

local notation "searchOf" =>
  search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables places

local notation "tableOf" =>
  codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub

local notation "proofOf" => Key30.honest30 (searchOf) (tableOf)

local notation "dataOf" =>
  bytesOf30 r pub (proofOf) (workB30 E r pub (proofOf))
    fun j => Fin.val (Extract.Page.nonce ((proofOf) j))

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 (dataOf)))

local notation "placedMsgs" => List.toArray (Encode.place pub.ops.toList 0 (dataOf))

local notation "ranBefore" c =>
  Prod.fst (runFrom pub (placedProof) (placedMsgs) (pub.ops.zipIdx.toList.take c)
    (channelStart pub)) = Except.ok ()

/-- Under `Admitted30` on `codeTableB30` with the probe `codeProbe30`, the window of each fold
stage `s = starts30.getD ℓ 0` of the bytes of `honest30` has no stop: a run with no stop before the
response nonce of the stage (`workAt s - 1`) has no stop before `limitAt s`. The probe holds at the
searched nonce (`firstNonce_spec`) for the prefix of the stage, whose candidate wire messages are
the wire messages of `honest30` up to the stage. -/
theorem windows30_honest {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (small : zMax < 2 ^ 32)
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf)) :
    ∀ ℓ < 8, (ranBefore (workAt pub.ops.toList (starts30.getD ℓ 0) - 1)) →
      ranBefore (limitAt pub.ops.toList (starts30.getD ℓ 0)) := by
  obtain ⟨noted, staged⟩ := search30_noted E member pub block block₁ block₂ block₃ block₄ block₅
    block₆ blockL total (tables := tables) (places := places) injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside
  have worked : ∀ input : Address (Key30.Wire r E) total, (tableOf) input none ∈
      workZeros (CodeSlot E) 57 :=
    codeTableB30_none E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub
  have valued := base30_valued E pub (tables := tables) lengths
  have payload := payloadFit30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total layout scripted small injective injective₁ injective₂ injective₃ injective₄
    injective₅ injective₆ injectiveL inside live lengths admitted
  have transfer : ∀ {e : List ((Option Coord → CodeSlot E) × Key30.Wire r E)},
      e <+: Key30.early₉ (searchOf) (tableOf) ++ Key30.step₁₀ (searchOf) (tableOf) →
      e.length < 587 → ∀ ℓ : Fin 8, codeProbe30 E r pub ℓ (searchOf).first (e.map Prod.snd) →
      (ranBefore (workAt pub.ops.toList e.length - 1)) →
        ranBefore (limitAt pub.ops.toList e.length) := by
    intro e pre short ℓ probe before
    have ordered : workAt pub.ops.toList e.length - 1 ≤ limitAt pub.ops.toList e.length := by
      rw [workAt30_eq member layout scripted short]
      have lower := limitAt30_lower member (erased30 layout scripted) short
      omega
    have reached := window30_of_probe E r pub digests payload
      (later := e.map Prod.snd) (listWire_honest30 _ _ pre)
      (by rwa [List.length_map]) ℓ probe (by rwa [List.length_map])
    rwa [List.length_map] at reached
  obtain ⟨⟨f₁, -⟩, ⟨f₃, -⟩, ⟨f₄, -⟩, ⟨f₅, -⟩, ⟨f₆, -⟩, ⟨f₇, -⟩, ⟨f₈, -⟩, ⟨f₉, -⟩⟩ :=
    Key30.early_prefixes _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₃, -⟩ := Key30.reach₁ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₄, -⟩ := Key30.reach₂ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₅, -⟩ := Key30.reach₃ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₆, -⟩ := Key30.reach₄ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₇, -⟩ := Key30.reach₅ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₈, -⟩ := Key30.reach₆ _ noted staged worked rfl valued live admitted
  obtain ⟨-, l₉, -⟩ := Key30.reachL _ noted staged worked rfl valued live admitted
  obtain ⟨-, s₁, s₂, s₃, s₄, s₅, s₆, -⟩ := starts30_of (searchOf).o (searchOf).shared
  have e₁ := Key30.early₁_length (searchOf) (table := tableOf)
  have e₃ := l₃.trans s₁
  have e₄ := l₄.trans s₂
  have e₅ := l₅.trans s₃
  have e₆ := l₆.trans s₄
  have e₇ := l₇.trans s₅
  have e₈ := l₈.trans s₆
  have e₉ : (Key30.early₉ (searchOf) (tableOf)).length = 586 := l₉
  have p₀ : codeProbe30 E r pub 0 (searchOf).first
      ((Key30.early₁ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.1).1.2
  have p₁ : codeProbe30 E r pub 1 (searchOf).first
      ((Key30.early₃ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.1).1.2
  have p₂ : codeProbe30 E r pub 2 (searchOf).first
      ((Key30.early₄ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.1).1.2
  have p₃ : codeProbe30 E r pub 3 (searchOf).first
      ((Key30.early₅ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.2.1).1.2
  have p₄ : codeProbe30 E r pub 4 (searchOf).first
      ((Key30.early₆ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.2.2.1).1.2
  have p₅ : codeProbe30 E r pub 5 (searchOf).first
      ((Key30.early₇ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.2.2.2.1).1.2
  have p₆ : codeProbe30 E r pub 6 (searchOf).first
      ((Key30.early₈ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.2.2.2.2.1).1.2
  have p₇ : codeProbe30 E r pub 7 (searchOf).first
      ((Key30.early₉ (searchOf) (tableOf)).map Prod.snd) :=
    (Extract.firstNonce_spec admitted.2.2.2.2.2.2.2).1.2
  intro ℓ below
  match ℓ, below with
  | 0, _ =>
    rw [show starts30.getD 0 0 = (Key30.early₁ (searchOf) (tableOf)).length from e₁.symm]
    exact transfer f₁ (by omega) 0 p₀
  | 1, _ =>
    rw [show starts30.getD 1 0 = (Key30.early₃ (searchOf) (tableOf)).length from e₃.symm]
    exact transfer f₃ (by omega) 1 p₁
  | 2, _ =>
    rw [show starts30.getD 2 0 = (Key30.early₄ (searchOf) (tableOf)).length from e₄.symm]
    exact transfer f₄ (by omega) 2 p₂
  | 3, _ =>
    rw [show starts30.getD 3 0 = (Key30.early₅ (searchOf) (tableOf)).length from e₅.symm]
    exact transfer f₅ (by omega) 3 p₃
  | 4, _ =>
    rw [show starts30.getD 4 0 = (Key30.early₆ (searchOf) (tableOf)).length from e₆.symm]
    exact transfer f₆ (by omega) 4 p₄
  | 5, _ =>
    rw [show starts30.getD 5 0 = (Key30.early₇ (searchOf) (tableOf)).length from e₇.symm]
    exact transfer f₇ (by omega) 5 p₅
  | 6, _ =>
    rw [show starts30.getD 6 0 = (Key30.early₈ (searchOf) (tableOf)).length from e₈.symm]
    exact transfer f₈ (by omega) 6 p₆
  | 7, _ =>
    rw [show starts30.getD 7 0 = (Key30.early₉ (searchOf) (tableOf)).length from e₉.symm]
    exact transfer f₉ (by omega) 7 p₇
  | _ + 8, outside => exact absurd outside (by omega)

/-- With `PoolsField30`, the step of each pool of the bytes of `honest30` has no stop after a run
with no stop before it: a field pool by `PoolsField30`, and a draw of fold challenges at the fold
stage `s` by the window of `s` (`windows30_honest`), since it is after the response nonce of `s`
and before `limitAt s`. -/
theorem pools30_honest {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (small : zMax < 2 ^ 32)
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf))
    (fields : PoolsField30 pub (placedProof) (placedMsgs)) :
    ∀ c op, pub.ops[c]? = some op → isPool op = true → (ranBefore c) →
      StepOk pub (placedProof) (placedMsgs) c := by
  intro c op at_ pool before
  cases op with
  | challenge key count => exact fields c key count at_
  | squeeze level group G =>
      obtain ⟨ℓ, below, after, within⟩ := squeeze30_window member layout scripted at_
      have stage := starts30_lt ℓ below
      have work := workAt30_eq member layout scripted stage
      have lower := drawEnd30_le member (erased30 layout scripted) stage
      have start := runFrom_take_ok pub (placedProof) (placedMsgs) _
        (workAt pub.ops.toList (starts30.getD ℓ 0) - 1) _ before
      rw [List.take_take, Nat.min_eq_left (by omega)] at start
      exact stepOk_of_ran (windows30_honest E member pub block block₁ block₂ block₃ block₄ block₅
        block₆ blockL total layout scripted small digests injective injective₁ injective₂
        injective₃ injective₄ injective₅ injective₆ injectiveL inside live lengths admitted ℓ below
        start) (by omega)
  | _ => cases pool

/-- With `PowFound30`, the step of each work of the bytes of `honest30` has no stop after a run
with no stop before it (`step_work30`). -/
theorem worked30_honest {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (small : zMax < 2 ^ 32)
    (digests : ∀ bytes, (pub.digest bytes).size = 32) (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL) (inside : 586 < total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (admitted : Key30.Admitted30 (searchOf) (tableOf))
    (found : PowFound30 pub (placedProof) (placedMsgs)) :
    ∀ c site level bits, pub.ops[c]? = some (.work site level bits) → (ranBefore c) →
      StepOk pub (placedProof) (placedMsgs) c :=
  worked30_before E r pub digests (payloadFit30_honest E member pub block block₁ block₂ block₃
    block₄ block₅ block₆ blockL total layout scripted small injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL inside live lengths admitted) found

end Honest

end NightstreamFPrime.Spec.Compression.Akita.Replay
