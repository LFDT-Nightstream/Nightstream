import NightstreamFPrime.Spec.Compression.Akita.Key30SearchComplete

/-! Guards of the event `Admitted30` of the model honest prover with the response nonce search for
a row of `key30.aks` (Akita, ePrint 2026/1983, revision of 2026-11-23, Definition 10.5 and
Lemma 10.7).

- `FitChain I last` is the chain of the fit conditions of `Key30.Fit` for the data `I.o`, with the
  decoders of the code and the condition `last` on the table of the terminal (`fit₁` to `fit₆`
  are its tails).
- `chain₀` to `chain₆`, `chainL`: along the honest prover `honest30`, the chain gives the
  admission of the response of each level at nonce 0 and the tail of the chain for the next
  witness.
- `admitted30_of_fit`: the chain with `admitsL` at each fold challenge of the terminal (the fit
  conditions of `Key30.Fit` and `Golomb.Fits`) gives `Admitted30` at nonce 0 for each table of the
  oracle, when the probe holds. So the event of form B is not stronger than the fit conditions of
  form A with the payload condition of `z`.
- `fitChain_zero`, `admitted30_zero`: for the zero setup prefix and the zero tables of the data
  `noteTower`, the chain holds for each `last` with `last 0`, so `Admitted30` holds for each table
  of the oracle when `Golomb.Fits` holds for the zero response. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

namespace Key30

open Extract

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Row} {member : r ∈ rows}
  (I : Search30 r member E Coord total)
  {table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E}

local notation "code₂" =>
  (Replay.CodeSlot.open Common.open64 Common.open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₂ r)))))

local notation "code₃" =>
  (Replay.CodeSlot.open Common.open64 Common.open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₃ r)))))

local notation "code₄" =>
  (Replay.CodeSlot.open Common.open128 Common.open128_fits :
    Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree))

local notation "code₅" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree))

local notation "code₆" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree))

local notation "zeroth" =>
  offBatch I.o.β I.o.key I.o.openKey I.o.claim rootVars (And.left (root_sized r member)) 8
    quotientDigits₀ (And.left (And.right (root_sized r member))) rootBatch
    (And.left (And.right (And.right (root_sized r member)))) I.o.block (rootDecode E r) Page.read
    mass (0 + 1) setupVars I.o.flat (Tower.scan I.shared)

local notation "first" =>
  Tier.pinned (liftBatch I.o.β₁ I.o.key₁ I.o.openKey₁ I.o.claim₁ vars₁
    (And.left (level₁_sized r member)) 16 quotientDigits
    (And.left (And.right (level₁_sized r member))) batch₁
    (And.left (And.right (And.right (level₁_sized r member)))) I.o.block₁ (decode₁ E r) Page.read
    mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 I.o.registry I.o.flat)
    (fun ω _ => Batch.pinBreak I.o.key₁ I.o.openKey₁ _ 0 I.o.reference ω)

local notation "second" =>
  liftFold I.o.β₂ I.o.key₂ I.o.openKey₂ I.o.claim₂ (Common.Level.vars (level₂ r))
    (And.left (level₂_sized r member)) quotientDigits
    (And.left (And.right (level₂_sized r member))) (Common.Level.batch (level₂ r))
    (And.left (And.right (And.right (level₂_sized r member)))) I.o.block₂ code₂ Page.read 51
    (Tier.finish first)

local notation "base₃" =>
  liftFold I.o.β₃ I.o.key₃ I.o.openKey₃ I.o.claim₃ (Common.Level.vars (level₃ r))
    (And.left (level₃_sized r member)) quotientDigits
    (And.left (And.right (level₃_sized r member))) (Common.Level.batch (level₃ r))
    (And.left (And.right (And.right (level₃_sized r member)))) I.o.block₃ code₃ Page.read 51
    (Tier.finish second)

local notation "third" => Tier.tensored base₃ (Common.Level.tail (level₃ r))

local notation "base₄" =>
  committedTrace (fold := level₄.fold) I.o.key₄ I.o.openKey₄ I.o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) I.o.block₄ code₄
    Page.read 31 (Tier.finish third)

local notation "fourth" => Tier.tensored base₄ level₄.tail

local notation "base₅" =>
  committedTraceSq (fold := level₅.fold) I.o.key₅ I.o.openKey₅ I.o.claim₅ level₅.vars
    (And.left (tails_sized level₅ (List.mem_cons_self ..))) level₅.batch
    (And.left (And.right (tails_sized level₅ (List.mem_cons_self ..)))) I.o.block₅ code₅
    Page.read 53 (Common.Squared.operator (norm₅ r)) (Common.Squared.limit (norm₅ r))
    (Tier.finish fourth)

local notation "fifth" => Tier.tensored base₅ level₅.tail

local notation "base₆" =>
  committedTraceSq (fold := level₆.fold) I.o.key₆ I.o.openKey₆ I.o.claim₆ level₆.vars
    (And.left (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))) level₆.batch
    (And.left (And.right (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    I.o.block₆ code₆ Page.read 53 norm₆.operator norm₆.limit (Tier.finish fifth)

local notation "sixth" => Tier.tensored base₆ level₆.tail


/-- The tail of `FitChain` from level 6: `TraceFit` of level 6 for the table `w₅`. -/
def fit₆ (last : Table → Prop) (w₅ : Table) : Prop :=
  TraceFit (E := E) (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆ level₆.fold
    (fun _ => code₆) (fun z => vecNormSq z ≤ norm₆.limit) (packed w₅) last

/-- The tail of `FitChain` from level 5. -/
def fit₅ (last : Table → Prop) (w₄ : Table) : Prop :=
  TraceFit (E := E) (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅ level₅.fold
    (fun _ => code₅) (fun z => vecNormSq z ≤ (norm₅ r).limit) (packed w₄) (fit₆ I last)

/-- The tail of `FitChain` from level 4. -/
def fit₄ (last : Table → Prop) (w₃ : Table) : Prop :=
  TraceFit (E := E) (And.left quarters) I.o.key₄ I.o.openKey₄ level₄.fold (fun _ => code₄)
    (fun _ => True) (packed w₃) (fit₅ I last)

/-- The tail of `FitChain` from level 3. -/
def fit₃ (last : Table → Prop) (w₂ : Table) : Prop :=
  LiftFit I.o.β₃ I.o.key₃ I.o.openKey₃ (level₃ r).fold (level₃ r).vars
    (And.left (level₃_sized r member)) quotientDigits code₃
    (fun i => (level₃ r).shape.embed ((level₃ r).shape.pack w₂ i)) (fit₄ I last)

/-- The tail of `FitChain` from level 2. -/
def fit₂ (last : Table → Prop) (w₁ : Table) : Prop :=
  LiftFit I.o.β₂ I.o.key₂ I.o.openKey₂ (level₂ r).fold (level₂ r).vars
    (And.left (level₂_sized r member)) quotientDigits code₂
    (fun i => (level₂ r).shape.embed ((level₂ r).shape.pack w₁ i)) (fit₃ I last)

/-- The tail of `FitChain` from level 1. -/
def fit₁ (last : Table → Prop) (w₀ : Table) : Prop :=
  StateFit I.o.β₁ I.o.key₁ I.o.openKey₁ vars₁ (And.left (level₁_sized r member)) 16 quotientDigits
    (decode₁ E r) (offState (I.o.key₁ 1) I.o.registry I.o.reference w₀) (fit₂ I last)

/-- The chain of the fit conditions of `Key30.Fit` for the data `I.o` with the decoders of the
code, and the condition `last` on the table `w₆` of the terminal. -/
def FitChain (last : Table → Prop) : Prop :=
  BatchFit I.o.β I.o.key I.o.openKey rootVars (And.left (root_sized r member)) 8 quotientDigits₀
    (rootDecode E r) I.tables (fit₁ I last)

variable {I}

theorem chain₀ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : FitChain I last) :
    admits₀ I (Tier.drawn zeroth (onPrefix table) I.first (setLastNonce (moves₁ I table) 0)) ∧
      fit₁ I last (witness₀ I table) := by
  have decoded := staged_decodes I staged
  exact ⟨(fit (points₀ I) (step₁ I table).1
      (fun g i => Tier.drawn zeroth (onPrefix table) I.first (setLastNonce (moves₁ I table) 0)
        ⟨g, i⟩) fun g i => ⟨answer (onPrefix table) I.first (setLastNonce (moves₁ I table) 0)
          (some (I.o.block ⟨g, i⟩)), Extract.decoded ((decoded _).1 g)⟩).1,
    (fit (points₀ I) (step₁ I table).1
      (fun g i => Tier.drawn zeroth (onPrefix table) I.first (early₁ I table) ⟨g, i⟩)
        fun g i => ⟨answer (onPrefix table) I.first (early₁ I table) (some (I.o.block ⟨g, i⟩)),
          Extract.decoded ((decoded _).1 g)⟩).2⟩

theorem chain₁ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₁ I last (witness₀ I table)) :
    admits₁ I (witness₀ I table)
        (Tier.drawn first (onPrefix table) I.first (setLastNonce (moves₃ I table) 0)) ∧
      fit₂ I last (witness₁ I table) := by
  have decoded := staged_decodes I staged
  exact ⟨(fit (points₁ I table) (step₃ I table).1
      (fun g i => Tier.drawn first (onPrefix table) I.first (setLastNonce (moves₃ I table) 0)
        ⟨g, i⟩) fun g i => ⟨answer (onPrefix table) I.first (setLastNonce (moves₃ I table) 0)
          (some (I.o.block₁ ⟨g, i⟩)), Extract.decoded ((decoded _).2.1 g)⟩).1,
    (fit (points₁ I table) (step₃ I table).1
      (fun g i => Tier.drawn first (onPrefix table) I.first (early₃ I table) ⟨g, i⟩)
        fun g i => ⟨answer (onPrefix table) I.first (early₃ I table) (some (I.o.block₁ ⟨g, i⟩)),
          Extract.decoded ((decoded _).2.1 g)⟩).2⟩

theorem chain₂ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₂ I last (witness₁ I table)) :
    admits₂ (witness₁ I table)
        (Tier.drawn second (onPrefix table) I.first (setLastNonce (moves₄ I table) 0)) ∧
      fit₃ I last (witness₂ I table) := by
  have decoded := staged_decodes I staged
  exact ⟨(fit (step₄ I table).2
      (Tier.drawn second (onPrefix table) I.first (setLastNonce (moves₄ I table) 0)) fun i =>
        ⟨answer (onPrefix table) I.first (setLastNonce (moves₄ I table) 0) (some (I.o.block₂ i)),
          Extract.decoded (decoded _).2.2.1⟩).1,
    (fit (step₄ I table).2 (Tier.drawn second (onPrefix table) I.first (early₄ I table)) fun i =>
      ⟨answer (onPrefix table) I.first (early₄ I table) (some (I.o.block₂ i)),
        Extract.decoded (decoded _).2.2.1⟩).2⟩

theorem chain₃ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₃ I last (witness₂ I table)) :
    admits₃ (witness₂ I table)
        (Tier.drawn base₃ (onPrefix table) I.first (setLastNonce (moves₅ I table) 0)) ∧
      fit₄ I last (witness₃ I table) := by
  have decoded := staged_decodes I staged
  exact ⟨(fit (step₅ I table).2
      (Tier.drawn base₃ (onPrefix table) I.first (setLastNonce (moves₅ I table) 0)) fun i =>
        ⟨answer (onPrefix table) I.first (setLastNonce (moves₅ I table) 0) (some (I.o.block₃ i)),
          Extract.decoded (decoded _).2.2.2.1⟩).1,
    (fit (step₅ I table).2 (Tier.drawn base₃ (onPrefix table) I.first (early₅ I table)) fun i =>
      ⟨answer (onPrefix table) I.first (early₅ I table) (some (I.o.block₃ i)),
        Extract.decoded (decoded _).2.2.2.1⟩).2⟩

theorem chain₄ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₄ I last (witness₃ I table)) :
    admits₄ (E := E) (witness₃ I table)
        (Tier.drawn base₄ (onPrefix table) I.first (setLastNonce (moves₆ I table) 0)) ∧
      fit₅ I last (witness₄ I table) := by
  have decoded := staged_decodes I staged
  exact ⟨(fit (step₆ I table).2.2.1
      (Tier.drawn base₄ (onPrefix table) I.first (setLastNonce (moves₆ I table) 0)) fun i =>
        ⟨answer (onPrefix table) I.first (setLastNonce (moves₆ I table) 0) (some (I.o.block₄ i)),
          Extract.decoded (decoded _).2.2.2.2.1⟩).1,
    (fit (step₆ I table).2.2.1 (Tier.drawn base₄ (onPrefix table) I.first (early₆ I table))
      fun i => ⟨answer (onPrefix table) I.first (early₆ I table) (some (I.o.block₄ i)),
        Extract.decoded (decoded _).2.2.2.2.1⟩).2.2⟩

omit [Fintype Coord] [DecidableEq Coord] in
theorem fit₅_at (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop} {w : Table}
    (fit : fit₅ I last w) (e : List ((Option Coord → Replay.CodeSlot E) × Wire r E))
    (position : List E) :
    admits₅ (E := E) (r := r) w (Tier.drawn base₅ (onPrefix table) I.first e) ∧
      fit₆ I last (traceNext (And.left (And.right quarters)) I.o.key₅ I.o.openKey₅ level₅.fold
        (packed w) position (Tier.drawn base₅ (onPrefix table) I.first e)) := by
  have decoded := staged_decodes I staged
  have now := fit position (Tier.drawn base₅ (onPrefix table) I.first e) fun i =>
    ⟨answer (onPrefix table) I.first e (some (I.o.block₅ i)),
      Extract.decoded (decoded _).2.2.2.2.2.1⟩
  exact ⟨⟨now.1, now.2.1⟩, now.2.2⟩

theorem chain₅ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₅ I last (witness₄ I table)) :
    admits₅ (E := E) (r := r) (witness₄ I table)
        (Tier.drawn base₅ (onPrefix table) I.first (setLastNonce (moves₇ I table) 0)) ∧
      fit₆ I last (witness₅ I table) :=
  ⟨(fit₅_at staged fit _ []).1, (fit₅_at staged fit (early₇ I table) (step₇ I table).2.2.1).2⟩

omit [Fintype Coord] [DecidableEq Coord] in
theorem fit₆_at (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop} {w : Table}
    (fit : fit₆ I last w) (e : List ((Option Coord → Replay.CodeSlot E) × Wire r E))
    (position : List E) :
    admits₆ (E := E) w (Tier.drawn base₆ (onPrefix table) I.first e) ∧
      last (traceNext (And.left (And.right (And.right quarters))) I.o.key₆ I.o.openKey₆
        level₆.fold (packed w) position (Tier.drawn base₆ (onPrefix table) I.first e)) := by
  have decoded := staged_decodes I staged
  have now := fit position (Tier.drawn base₆ (onPrefix table) I.first e) fun i =>
    ⟨answer (onPrefix table) I.first e (some (I.o.block₆ i)),
      Extract.decoded (decoded _).2.2.2.2.2.2.1⟩
  exact ⟨⟨now.1, now.2.1⟩, now.2.2⟩

theorem chain₆ (staged : I.o.Staged I.shared Page.read 0) {last : Table → Prop}
    (fit : fit₆ I last (witness₅ I table)) :
    admits₆ (E := E) (witness₅ I table)
        (Tier.drawn base₆ (onPrefix table) I.first (setLastNonce (moves₈ I table) 0)) ∧
      last (witness₆ I table) :=
  ⟨(fit₆_at staged fit _ []).1, (fit₆_at staged fit (early₈ I table) (step₈ I table).2.2.1).2⟩

/-- The condition of `FitChain` at the terminal for the event `Admitted30`: `admitsL` (the norm
limit `S_max,term` and `Golomb.Fits`) at each fold challenge vector of the terminal. -/
def lastAdmitted (w₆ : Table) : Prop :=
  ∀ c : Fin terminal.blocks → Rq terminal.innerDegree,
    (∀ i, ∃ slot, I.o.terminal.decode slot = some (c i)) → admitsL I w₆ c

/-- The fit conditions of `Key30.Fit` along the honest prover, with `Golomb.Fits` at the
terminal (`lastAdmitted`), give the event `Admitted30` at nonce 0 at each fold stage for each
table of the oracle, when the probe holds. -/
theorem admitted30_of_fit (staged : I.o.Staged I.shared Page.read 0)
    (quiet : ∀ ℓ w ws, I.probe ℓ w ws) (fit : FitChain I (lastAdmitted (I := I))) :
    Admitted30 I table := by
  have decoded := staged_decodes I staged
  obtain ⟨admits₀', fit₁'⟩ := chain₀ (table := table) staged fit
  obtain ⟨admits₁', fit₂'⟩ := chain₁ staged fit₁'
  obtain ⟨admits₂', fit₃'⟩ := chain₂ staged fit₂'
  obtain ⟨admits₃', fit₄'⟩ := chain₃ staged fit₃'
  obtain ⟨admits₄', fit₅'⟩ := chain₄ staged fit₄'
  obtain ⟨admits₅', fit₆'⟩ := chain₅ staged fit₅'
  obtain ⟨admits₆', lastL⟩ := chain₆ staged fit₆'
  have zero : 0 < responseTries := Nat.two_pow_pos 12
  exact ⟨⟨0, zero, admits₀', quiet _ _ _⟩, ⟨0, zero, admits₁', quiet _ _ _⟩,
    ⟨0, zero, admits₂', quiet _ _ _⟩, ⟨0, zero, admits₃', quiet _ _ _⟩,
    ⟨0, zero, admits₄', quiet _ _ _⟩, ⟨0, zero, admits₅', quiet _ _ _⟩,
    ⟨0, zero, admits₆', quiet _ _ _⟩, ⟨0, zero, lastL _ fun i =>
      ⟨answer (onPrefix table) I.first (setLastNonce (moves₉ I table) 0) (I.o.terminal.slot i),
        Extract.decoded (decoded _).2.2.2.2.2.2.2⟩, quiet _ _ _⟩⟩

section Zero

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total stage : ℕ} {r : Row}
  {member : r ∈ rows}
  {β : ∀ g, Module.Basis (Fin ((root r).planes g)) Zq E}
  {key : (g : Fin 3) → Key ((root r).shape g)} {openKey : (root r).OpenKey}
  {block : (root r).Block → Coord}
  {β₁ : ∀ g, Module.Basis (Fin ((level₁ r).planes g)) Zq E}
  {key₁ : (g : Fin 2) → Key ((level₁ r).shape g)} {openKey₁ : (level₁ r).OpenKey}
  {block₁ : (level₁ r).Block → Coord}
  {β₂ : Module.Basis (Fin (level₂ r).opening.planes) Zq E} {key₂ : Key (level₂ r).shape}
  {openKey₂ : OpeningKey (level₂ r).opening} {block₂ : Fin (level₂ r).shape.blocks → Coord}
  {β₃ : Module.Basis (Fin (level₃ r).opening.planes) Zq E} {key₃ : Key (level₃ r).shape}
  {openKey₃ : OpeningKey (level₃ r).opening} {block₃ : Fin (level₃ r).shape.blocks → Coord}
  {key₄ : Key level₄.shape} {openKey₄ : OpeningKey level₄.opening}
  {block₄ : Fin level₄.shape.blocks → Coord}
  {key₅ : Key level₅.shape} {openKey₅ : OpeningKey level₅.opening}
  {block₅ : Fin level₅.shape.blocks → Coord}
  {key₆ : Key level₆.shape} {openKey₆ : OpeningKey level₆.opening}
  {block₆ : Fin level₆.shape.blocks → Coord}
  {matrix : Matrix (Fin terminal.innerRank) (Fin terminal.blockLength × Fin terminal.sourceDigits)
    (Rq terminal.innerDegree)}
  {blockL : Fin terminal.blocks → Coord}

local notation "notes₀" =>
  noteTower member 0 β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂ block₂ β₃
    key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆ matrix
    blockL total stage

omit [Fintype Coord] [DecidableEq Coord] in
/-- For the zero setup prefix and the zero tables of the data `noteTower`, the chain `FitChain`
holds for each condition `last` with `last 0`: each response and each witness is 0 (as
`fit_zero`). -/
theorem fitChain_zero (shared : (notes₀).Shared) (wire₀ : Wire r E)
    (probe : Fin 8 → Wire r E → List (Wire r E) → Prop) (params : Replay.Golomb.Params)
    {last : Table → Prop} (holds : last 0) :
    FitChain (⟨notes₀, shared, fun _ => 0, wire₀, probe, params⟩ :
      Search30 r member E Coord total) last := by
  have openings := level₁_openings r member
  have opens : ∀ g, ∃ table, (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0
      g).2.Opens (key₁ g) (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0 g).1
      table := Fin.forall_fin_two.mpr
    ⟨⟨_, commit_opens honest.2 (key₁ 0) 0⟩,
      ⟨_, commitSource_opens (level₁_bounded r member) (key₁ 1) _⟩⟩
  have zero : ∀ g, (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0
        g).2.source = 0 ∧
      (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0 g).2.inner = 0 ∧
      PathDigits.firstTable ((level₁ r).shape g).chain
        (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0 g).2.chain = 0 ∧
      PathDigits.secondTable ((level₁ r).shape g).chain
        (offState (key₁ 1) (commit (key₁ 0) 0).1 (commit (key₁ 0) 0).2 0 g).2.chain = 0 := by
    refine Fin.forall_fin_two.mpr ⟨commit_zero (by decide : 2 ≤ 2 ^ 8) (by decide : 2 ≤ 16)
      (key₁ 0), ?_⟩
    dsimp only [offState, Batch.pairOf_one]
    rw [Shape.embed_pack_zero]
    exact ⟨rfl, commitSource_zero (by decide : 2 ≤ 16) (key₁ 1)⟩
  exact batchFit_zero (honest.1 r member) (fun g => (root_folds r member g).1)
    (fun g => (root_folds r member g).2) (root_path r member) (by decide)
    (stateFit_zero (fun g => (openings g).1) (fun g => (openings g).2)
      (fun g => (level₁_folds r member g).1) (fun g => (level₁_folds r member g).2)
      (level₁_path r member) opens zero (by decide)
      (liftFit_zero (lifts r member).1.1 (lifts r member).1.2.1 (lifts r member).1.2.2.1
        (lifts r member).1.2.2.2 (by decide : 2 ≤ 16)
        (liftFit_zero (lifts r member).2.1 (lifts r member).2.2.1 (lifts r member).2.2.2.1
          (lifts r member).2.2.2.2 (by decide : 2 ≤ 16)
          (traceFit_zero quarters.1 (by decide) (by decide) trivial
            (traceFit_zero quarters.2.1 (by decide) (by decide)
              (by rw [vecNormSq_zero]; exact Nat.zero_le _)
              (traceFit_zero quarters.2.2.1 (by decide) (by decide)
                (by rw [vecNormSq_zero]; exact Nat.zero_le _) holds))))))

/-- Vacuity guard of `Admitted30`: for the zero setup prefix and the zero tables of the data
`noteTower` with `Tower.Staged`, the probe that holds for each nonce, and numbers `params` with
`Golomb.Fits` for the zero response of the terminal, the event `Admitted30` holds at nonce 0 for
each table of the oracle. -/
theorem admitted30_zero (shared : (notes₀).Shared) (staged : (notes₀).Staged shared Page.read 0)
    (table : Address (Wire r E) total → Option Coord → Replay.CodeSlot E) (wire₀ : Wire r E)
    {params : Replay.Golomb.Params} (small : Replay.Golomb.Fits params (zCentered30 0) = true) :
    Admitted30 (⟨notes₀, shared, fun _ => 0, wire₀, fun _ _ _ => True, params⟩ :
      Search30 r member E Coord total) table :=
  admitted30_of_fit staged (fun _ _ _ => trivial) (fitChain_zero shared wire₀ _ params
    fun c _ => by
      unfold admitsL
      rw [packed_zero, traceSource_zero, traceResponse_zero, vecNormSq_zero]
      exact ⟨Nat.zero_le _, small⟩)

end Zero

end Key30

end NightstreamFPrime.Spec.Compression.Akita
