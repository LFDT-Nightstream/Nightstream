import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaim

/-!
# Variant R: the compact compression game of the direct close

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9. The game of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression` with fewer bytes outside the opening. It
shows the same five parts of the same two tables, so the reduction to the clear final verifier
`DirectCloseAccepts` is `directCloseAccepts_of_checks` unchanged.

**The opened positions here are the sponge's over the accumulator's whole message**
(`CompactView.of`, through `spotPlaces`). A verifier that holds a commitment and not the
message cannot compute them. `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` has the game in which
the verifier draws the positions as coins after the first message, with the relaxed predicate
`DirectCloseRelaxed` as its conclusion, and `DirectCloseCoin.toCompact` gives a setup of this
game from a setup of that one. This game is that of a verifier that is given the sponge's
positions.

What changes in the messages:

* **One sum-check before the main one.** All lanes are one batch, and both kinds'
  bundled-system claims ride on it as a side claim (`DirectFresh.sharedGame`). The bundled
  claims are over `K`. Their coordinates over `E` are mixed by one challenge `ζ`, so the round
  polynomials are over `E`.
* **Encoded rounds.** Each round sends the message of a `RoundCodec`, and the main sum-check
  sends two elements a round.
* **The verifier reads less of an accumulator's instance.** Its view holds the evaluation point
  `α`, the bundling point `τ` and the claimed `η` (`AccShown`). The root, the claimed evaluation
  `µ` and the public input `x` stay in the first table.
* **The prover's messages are cells.** The prover names a first and a main message of the
  setup's types, and the two tables of the clear claim are read from them (`opening`, `body`).
  A register can then bind a claim that its cells determine.

* `AccShown`, `CompactView`, `CompactView.of`: **what the verifier reads.**
* `kindPointExceptions`, `pointExceptions`, `kindBatchExceptions`, `batchExceptions`: the bad
  sets of the consistency point and the batching challenge for a generator of the code's points.
* `DirectCloseCompact`: **the setup.**
* `DirectCloseCompact.mix`, `mixBad`, `side`, `finish`, `argument`, `game`: **the game.**
* `DirectCloseCompact.argument_avoids`, `game_avoids`, `game_densityLe`, `sound`,
  `sound_forged`, `real_sound`: knowledge with ideal openings and under `OpeningKnowledge`.
* `DirectCloseCompact.composed`, `composed_real`: composition with a bound for the clear
  verifier.
* `DirectCloseCompact.honest_complete`, `bad_of_no_accumulator`: completeness at the level of
  the claims, and no bad challenge with no hash accumulator.
* `DirectCloseCompact.Fits`, `Fits.of_sizes`: the sizes of the draws.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp)

/-- **What the verifier reads of an accumulator's instance**: the evaluation point, the bundling
point and the claimed bundled value. -/
structure AccShown (K : Type) (m ν : ℕ) where
  α : Fin ν → K
  τ : Fin m → K
  η : K

/-- **What the verifier of the compact game reads**: the statement, the shown part of each
accumulator's instance, the values `shown` that the prover sends in the clear, the opened
positions and the two challenges. It has no field for a cell of a table. In `CompactView.of`
the positions are `spotPlaces`, a function of the accumulator's whole message; in
`CompactView.at` of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` they are given. -/
structure CompactView (Shown E : Type) where
  steps : ℕ
  z0 : R.types.State
  zn : R.types.State
  accs : CircuitKind → Option (AccShown K (ℓ₀ + ℓ₁) ν)
  shown : Shown
  places : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool
  point : Fin ℓz → E
  batch : E

variable {R Ds} {E : Type}

/-- **The verifier's view** on `O` of a first table, the shown values and the two challenges. -/
def CompactView.of {Shown : Type} (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (shown : Shown) (point : Fin ℓz → E) (batch : E) :
    R.CompactView Ds Shown E where
  steps := o.steps
  z0 := o.z0
  zn := o.zn
  accs kind := (o.first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩
  shown := shown
  places kind j := match o.first kind with
    | none => fun _ => false
    | some f => R.spotPlaces Ds O kind f.1 f.2.1 j
  point := point
  batch := batch

section Exceptions

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E]

open Classical in
/-- The points at which a kind's message that is not the systematic message of its coefficients
passes the consistency check. -/
noncomputable def kindPointExceptions (g : K) (o : R.CloseOpening) (kind : CircuitKind) :
    Finset (Fin ℓz → E) :=
  univ.filter fun point => ∃ a w c, o.first kind = some (a, w, c) ∧
    w ≠ sysMessage g c ∧ point ∈ consistencyHolds g w c

/-- **The bad set of the consistency point**, fixed by the first table. -/
noncomputable def pointExceptions (g : K) (o : R.CloseOpening) : Finset (Fin ℓz → E) :=
  kindPointExceptions g o .light ∪ kindPointExceptions g o .refresh

open Classical in
/-- The batching challenges at which a kind's false claim on its two tables is accepted, for a
consistency point outside that kind's bad set. -/
noncomputable def kindBatchExceptions (g : K) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) (kind : CircuitKind) :
    Finset E :=
  univ.filter fun batch => ∃ a w c, o.first kind = some (a, w, c) ∧
    ¬ JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ
        (R.spotPlaces Ds O kind a w) (b.symbols kind) ∧
      (w ≠ sysMessage g c → point ∉ consistencyHolds g w c) ∧
      jointAccepts g w c a.claim.α a.claim.μ (R.spotPlaces Ds O kind a w)
        (b.symbols kind) point batch

/-- **The bad set of the batching challenge**, fixed by both tables and the point. -/
noncomputable def batchExceptions (g : K) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) : Finset E :=
  kindBatchExceptions g O o point b .light ∪ kindBatchExceptions g O o point b .refresh

omit [NeZero q] [DecidableEq E] in
/-- A kind's bad points number at most `ℓz · |E|^(ℓz − 1)`. -/
theorem card_kindPointExceptions_le (g : K) (o : R.CloseOpening) (kind : CircuitKind) :
    (kindPointExceptions (E := E) g o kind).card ≤ ℓz * Fintype.card E ^ (ℓz - 1) := by
  classical
  unfold kindPointExceptions
  rcases hfirst : o.first kind with _ | ⟨a, w, c⟩
  · rw [filter_false_of_mem fun point _ ⟨_, _, _, h, _⟩ => nomatch h]
    exact Nat.zero_le _
  · by_cases hw : w = sysMessage g c
    · rw [filter_false_of_mem fun point _ ⟨a', w', c', h, hne, _⟩ => by
        obtain ⟨-, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
          simpa using Option.some.inj h
        exact hne hw]
      exact Nat.zero_le _
    · refine (card_le_card fun point hpoint => ?_).trans (card_consistencyHolds_le (E := E) hw)
      obtain ⟨a', w', c', h, -, inside⟩ := (mem_filter.mp hpoint).2
      obtain ⟨-, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by simpa using Option.some.inj h
      exact inside

omit [NeZero q] in
/-- The consistency point's bad set has density at most `2 ℓz / |E|`. -/
theorem pointExceptions_density (g : K) (o : R.CloseOpening) :
    ((pointExceptions (E := E) g o).card : ℝ) / Fintype.card (Fin ℓz → E) ≤
      ((2 * ℓz : ℕ) : ℝ) / Fintype.card E := by
  have card : (pointExceptions (E := E) g o).card ≤ 2 * (ℓz * Fintype.card E ^ (ℓz - 1)) := by
    refine (card_union_le _ _).trans ?_
    have light := card_kindPointExceptions_le (E := E) g o .light
    have refresh := card_kindPointExceptions_le (E := E) g o .refresh
    omega
  have hE : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  rw [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, div_le_div_iff₀ (by positivity) hE]
  have scaled : (pointExceptions (E := E) g o).card * Fintype.card E ≤
      2 * ℓz * Fintype.card E ^ ℓz := by
    rcases Nat.eq_zero_or_pos ℓz with rfl | pos
    · have : (pointExceptions (E := E) g o).card = 0 := by simpa using card
      simp [this]
    · calc (pointExceptions (E := E) g o).card * Fintype.card E
          ≤ 2 * (ℓz * Fintype.card E ^ (ℓz - 1)) * Fintype.card E :=
            Nat.mul_le_mul_right _ card
        _ = 2 * ℓz * Fintype.card E ^ ℓz := by
            rw [mul_assoc, mul_assoc, ← pow_succ, Nat.sub_add_cancel pos, mul_assoc]
  exact_mod_cast scaled

omit [NeZero q] in
/-- A kind's bad batching challenges number at most its positions and one. -/
theorem card_kindBatchExceptions_le {g : K} (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) (kind : CircuitKind)
    (evaluates : EvaluatesOn g (R.steps kind).step.code) :
    (kindBatchExceptions g O o point b kind).card ≤ (Ds kind).queries + 1 := by
  classical
  unfold kindBatchExceptions
  rcases hfirst : o.first kind with _ | ⟨a, w, c⟩
  · rw [filter_false_of_mem fun batch _ ⟨_, _, _, h, _⟩ => nomatch h]
    exact Nat.zero_le _
  · by_cases claim : JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ
        (R.spotPlaces Ds O kind a w) (b.symbols kind) ∨
        ¬ (w ≠ sysMessage g c → point ∉ consistencyHolds g w c)
    · rw [filter_false_of_mem fun batch _ ⟨a', w', c', h, false_claim, good, _⟩ => by
        obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
          simpa using Option.some.inj h
        rcases claim with holds | bad
        · exact false_claim holds
        · exact bad good]
      exact Nat.zero_le _
    · rw [not_or, not_not] at claim
      refine (card_le_card fun batch hbatch => ?_).trans
        (card_batch_bad_le (E := E) (exists_jointForm_ne evaluates claim.1 claim.2))
      obtain ⟨a', w', c', h, -, -, accepted⟩ := (mem_filter.mp hbatch).2
      obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by simpa using Option.some.inj h
      unfold batchHolds
      exact mem_filter.mpr ⟨mem_univ _, accepted⟩

omit [NeZero q] in
/-- The batching challenge's bad set has density at most the two kinds' positions and two, over
`|E|`. -/
theorem batchExceptions_density {g : K} (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds)
    (evaluates : ∀ kind, EvaluatesOn g (R.steps kind).step.code) :
    ((batchExceptions g O o point b).card : ℝ) / Fintype.card E ≤
      (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E := by
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have card : (batchExceptions g O o point b).card ≤
      (Ds .light).queries + (Ds .refresh).queries + 2 := by
    refine (card_union_le _ _).trans ?_
    have light := card_kindBatchExceptions_le O o point b .light (evaluates .light)
    have refresh := card_kindBatchExceptions_le O o point b .refresh (evaluates .refresh)
    omega
  exact_mod_cast card

end Exceptions

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

variable (R Ds) in
/-- **The setup of the compact compression game of the direct close** on the permutation `O`,
with challenges in `E` and the prover's clear values in `Shown`.

* `First`, `Main`, `opening`, `body`, `shown`, `table`: the prover's two messages, the two
  tables of the clear claim that they hold, the values that the prover sends in the clear with
  the main message, and the packed table of `2^wVars` cells over `E`.
* `generator`, `evaluates`: as in `DirectCloseCompression`.
* `coords`, `coord`, `coord_faithful`: coordinates of `K` over `E`: linear forms that vanish
  together only at zero.
* `degree`, `bundleTruth`, `bundleRound`, `bundle_rounds`, `bundle_start`, `bundleEnd`,
  `bundle_end`: a kind's bundled-system sum over `K`, with its true rounds; it starts at the
  bundled sum on the message, and at the sum-check's point it is `bundleEnd` of the named
  values.
* `batch`, `weights`, `codec`, `degrees`, `fits`, `positive`, `rounds`: the one batch of all
  lanes, a function of the verifier's view, with the encoding of its sum-check's rounds.
* `forms`, `forms_lanes`, `Named`, `named`: the weights of every named value at the sum-check's
  point, which for a lane of the batch are its weights' extension, and the message that the
  verifier decodes to the named values. A claim that is linear in the table is a named value
  that the decoding fixes.
* `binds`: **what the register binds.** When every residual of the batch vanishes on the packed
  table and the named values are those of the table at some point, the uncertified steps' and
  the closing lane's checks hold of the two tables (`LaneChecked`, `Paths`), and the check
  on each accumulator's two tables accepts (`JointAccepted`).
* `Paths`: what the register binds of the paths. By default it is `PathsOpen O`. -/
structure DirectCloseCompact (Shown : Type)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (E : Type)
    [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
    (Paths : R.CloseTranscript Ds E → Prop := fun T => PathsOpen O T) where
  First : Type
  Main : Type
  opening : First → R.CloseOpening
  body : First → Main → R.CloseBody Ds
  shown : First → Main → Shown
  table : First → Main → ℕ → E
  generator : K
  evaluates : ∀ kind, EvaluatesOn generator (R.steps kind).step.code
  coords : ℕ
  coord : Fin coords → K →ₗ[E] E
  coord_faithful : ∀ x : K, (∀ i, coord i x = 0) → x = 0
  two : (2 : E) ≠ 0
  degree : ℕ
  positive : 1 ≤ degree
  bundleTruth : R.CloseTranscript Ds E → CircuitKind → List K → K
  bundleRound : R.CloseTranscript Ds E → CircuitKind → List K → Polynomial K
  bundle_rounds : ∀ T kind,
    RoundTruth degree (ℓ₀ + ℓ₁) (bundleTruth T kind) (bundleRound T kind)
  bundle_start : ∀ T kind a w c, T.opening.first kind = some (a, w, c) →
    bundleTruth T kind [] = (R.steps kind).step.system.bundle a.claim.τ a.claim.x w
  wVars : ℕ
  lanes : ℕ
  values : ℕ
  batch : R.CompactView Ds Shown E → DirectBatch E lanes values
  weights : R.CompactView Ds Shown E → Fin lanes → Fin values → ℕ → ℕ → E
  codec : ∀ V, (Fin (batch V).n → E) → RoundCodec E degree
  degrees : ∀ V, (batch V).Degree
  fits : ∀ V, (batch V).d ≤ degree
  rounds : ∀ V, ℓ₀ + ℓ₁ ≤ (batch V).n
  forms : R.CompactView Ds Shown E → List E → Fin lanes → Fin values → ℕ → E
  forms_lanes : ∀ V point j e x, forms V point ((batch V).run j) e x =
    mle point fun i => weights V ((batch V).run j) e i x
  Named : Type
  named_nonempty : Nonempty Named
  named : R.CompactView Ds Shown E → Named → Fin lanes → Fin values → E
  bundleEnd : R.CompactView Ds Shown E → CircuitKind → List E → (Fin lanes → Fin values → E) → K
  bundle_end : ∀ f point m batch' kind (at' : List E),
    at'.length = (batch (CompactView.of O (opening f) (shown f m) point batch')).n →
    ((opening f).first kind).isSome →
    bundleTruth ⟨opening f, point, body f m, batch'⟩ kind (embed (at'.take (ℓ₀ + ℓ₁))) =
      bundleEnd (CompactView.of O (opening f) (shown f m) point batch') kind at'
        fun c e => cubeSum wVars fun x => table f m x *
          forms (CompactView.of O (opening f) (shown f m) point batch') at' c e x
  binds : ∀ f point m batch',
    (∀ j, (∀ i < 2 ^ (batch (CompactView.of O (opening f) (shown f m) point batch')).n,
        (batch (CompactView.of O (opening f) (shown f m) point batch')).residual
          ((batch (CompactView.of O (opening f) (shown f m) point batch')).lane j)
          ((batch (CompactView.of O (opening f) (shown f m) point batch')).columns wVars
            (table f m) (weights (CompactView.of O (opening f) (shown f m) point batch'))) i = 0) ∧
      ∀ i < 2 ^ (batch (CompactView.of O (opening f) (shown f m) point batch')).n,
        (batch (CompactView.of O (opening f) (shown f m) point batch')).residual
          ((batch (CompactView.of O (opening f) (shown f m) point batch')).ccs j)
          ((batch (CompactView.of O (opening f) (shown f m) point batch')).columns wVars
            (table f m) (weights (CompactView.of O (opening f) (shown f m) point batch'))) i = 0) →
    (∃ at' : List E, ∃ msg : Named,
      at'.length = (batch (CompactView.of O (opening f) (shown f m) point batch')).n ∧
      ∀ c e, cubeSum wVars (fun x => table f m x *
          forms (CompactView.of O (opening f) (shown f m) point batch') at' c e x) =
        named (CompactView.of O (opening f) (shown f m) point batch') msg c e) →
    LaneChecked (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      Paths (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      JointAccepted generator O (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E)

/-- A kind's claimed bundled value, and zero for a kind with no hash accumulator. -/
def claimedOf (T : R.CloseTranscript Ds E) (kind : CircuitKind) : K :=
  match T.opening.first kind with
  | none => 0
  | some f => f.1.claim.η

namespace DirectCloseCompact

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : R.CloseTranscript Ds E → Prop} (S : R.DirectCloseCompact Ds Shown O E Paths)

instance : Nonempty S.Named := S.named_nonempty

/-- The transcript of two messages and two challenges: the two tables that the messages hold. -/
abbrev transcript (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    R.CloseTranscript Ds E :=
  ⟨S.opening f, point, S.body f m, batch⟩

/-- The verifier's view of two messages and two challenges. -/
abbrev view (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    R.CompactView Ds Shown E :=
  CompactView.of O (S.opening f) (S.shown f m) point batch

/-- The kind and the coordinate of each of the `2 · coords` coordinate claims. -/
def slot : Fin (S.coords + S.coords) → CircuitKind × Fin S.coords :=
  Fin.append (fun i => (CircuitKind.light, i)) (fun i => (CircuitKind.refresh, i))

/-- **The mix of both kinds' values of `K`**: their coordinates over `E` with the powers of
`ζ`. -/
noncomputable def mix (ζ : E) (v : CircuitKind → K) : E :=
  ∑ j : Fin (S.coords + S.coords), ζ ^ (j : ℕ) * S.coord (S.slot j).2 (v (S.slot j).1)

/-- A kind's bundled sum, and the zero sum for a kind with no hash accumulator. -/
noncomputable def truthOf (T : R.CloseTranscript Ds E) (kind : CircuitKind) : List K → K :=
  match T.opening.first kind with
  | none => fun _ => 0
  | some _ => S.bundleTruth T kind

/-- A kind's true round polynomials, and zero for a kind with no hash accumulator. -/
noncomputable def roundOf (T : R.CloseTranscript Ds E) (kind : CircuitKind) :
    List K → Polynomial K :=
  match T.opening.first kind with
  | none => fun _ => 0
  | some _ => S.bundleRound T kind

omit [DecidableEq K] in
theorem roundTruth_of (T : R.CloseTranscript Ds E) (kind : CircuitKind) :
    RoundTruth S.degree (ℓ₀ + ℓ₁) (S.truthOf T kind) (S.roundOf T kind) := by
  unfold truthOf roundOf
  rcases T.opening.first kind with _ | f
  · exact RoundTruth.zero _ _
  · exact S.bundle_rounds T kind

/-- **The bad set of the mixing challenge `ζ`**: the roots of the polynomial of the coordinate
claims' errors. -/
noncomputable def mixBad (T : R.CloseTranscript Ds E) : Finset E :=
  zeros (Lib.coeffPoly fun j : Fin (S.coords + S.coords) =>
    S.coord (S.slot j).2 (claimedOf T (S.slot j).1 - S.truthOf T (S.slot j).1 []))

/-- **The side claim of the lanes' sum-check**: both kinds' bundled-system claims, mixed. -/
noncomputable def side (T : R.CloseTranscript Ds E) (ζ : E) : SideClaim E where
  rounds := ℓ₀ + ℓ₁
  claim := S.mix ζ (claimedOf T)
  truth point := S.mix ζ fun kind => S.truthOf T kind (embed point)
  round point := ∑ j : Fin (S.coords + S.coords),
    C (ζ ^ (j : ℕ)) * mapCoeffs (S.coord (S.slot j).2) (S.roundOf T (S.slot j).1 (embed point))

omit [DecidableEq K] in
theorem side_truth (T : R.CloseTranscript Ds E) (ζ : E) :
    RoundTruth S.degree (S.side T ζ).rounds (S.side T ζ).truth (S.side T ζ).round :=
  RoundTruth.sum univ fun j _ =>
    ((S.roundTruth_of T (S.slot j).1).restrict (S.coord (S.slot j).2)).const_mul _

/-- **What the side claim ends in**: the mix of each kind's `bundleEnd` of the named values. -/
noncomputable def finish (V : R.CompactView Ds Shown E) (ζ : E) (point : List E)
    (v : Fin S.lanes → Fin S.values → E) : E :=
  S.mix ζ fun kind => match V.accs kind with
    | none => 0
    | some _ => S.bundleEnd V kind point v

/-- **The argument on the two tables**: the mixing challenge, then one sum-check for all lanes
and both bundled claims, the named values, and the scalar main sum-check. -/
noncomputable def argument (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    Game Bool :=
  .draw E (S.mixBad (S.transcript f point m batch)) fun ζ =>
    sharedGame (S.batch (S.view f point m batch)) (S.weights (S.view f point m batch))
      (S.table f m) S.wVars (S.codec (S.view f point m batch))
      (S.side (S.transcript f point m batch) ζ) (S.forms (S.view f point m batch))
      (S.finish (S.view f point m batch) ζ) S.Named (S.named (S.view f point m batch))

/-- **The compact compression game of the direct close.** -/
noncomputable def game : Game (Option (R.CloseTranscript Ds E)) :=
  .recv (Option S.First) fun
    | none => .pure none
    | some f => .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
      .recv (Option S.Main) fun
        | none => .pure none
        | some m =>
          .draw E (batchExceptions S.generator O (S.opening f) point (S.body f m)) fun batch =>
            Game.bind (S.argument f point m batch) fun ok =>
              .pure (if ok then some (S.transcript f point m batch) else none)

/-- **The sizes of the game's draws**, each at most `ε`: the consistency point, the batching
challenge, the mixing challenge, a draw of the lanes' sum-check, and a draw of the scalar main
sum-check. -/
structure Fits (ε : ℝ) : Prop where
  nonneg : 0 ≤ ε
  point : ((2 * ℓz : ℕ) : ℝ) / Fintype.card E ≤ ε
  batch : (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε
  mix : ((S.coords + S.coords : ℕ) : ℝ) / Fintype.card E ≤ ε
  shared : ∀ V, (((S.batch V).n + S.degree + (S.batch V).members : ℕ) : ℝ) /
    Fintype.card E ≤ ε
  main : ((S.lanes + S.values + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε

omit [DecidableEq K] in
theorem mix_sub (ζ : E) (v v' : CircuitKind → K) :
    S.mix ζ v - S.mix ζ v' = S.mix ζ fun kind => v kind - v' kind := by
  unfold mix
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [map_sub, mul_sub]

omit [DecidableEq K] in
/-- Outside the bad set of the mixing challenge, a true mixed claim has each kind's claim
true. -/
theorem claimed_of_mix (T : R.CloseTranscript Ds E) {ζ : E} (good : ζ ∉ S.mixBad T)
    (same : S.mix ζ (claimedOf T) = S.mix ζ fun kind => S.truthOf T kind []) (kind : CircuitKind) :
    claimedOf T kind = S.truthOf T kind [] := by
  by_contra differ
  apply good
  obtain ⟨i, nonzero⟩ : ∃ i, S.coord i (claimedOf T kind - S.truthOf T kind []) ≠ 0 := by
    by_contra none
    push Not at none
    exact differ (sub_eq_zero.mp (S.coord_faithful _ none))
  have slotted : ∃ j, S.slot j = (kind, i) := by
    cases kind
    · exact ⟨Fin.castAdd _ i, Fin.append_left _ _ i⟩
    · exact ⟨Fin.natAdd _ i, Fin.append_right _ _ i⟩
  obtain ⟨j, hj⟩ := slotted
  have hpoly := coeffPoly_ne_zero_of_exists (c := fun j : Fin (S.coords + S.coords) =>
    S.coord (S.slot j).2 (claimedOf T (S.slot j).1 - S.truthOf T (S.slot j).1 []))
    ⟨j, by rw [hj]; exact nonzero⟩
  rw [mixBad, zeros, ite_eq_right hpoly]
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  rw [Lib.coeffPoly_eval]
  have zero := sub_eq_zero.mpr same
  rw [S.mix_sub] at zero
  rw [← zero]
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

omit [DecidableEq K] in
/-- **What an accepted argument shows of the two tables**, on a path that avoids the bad sets:
the lanes' checks, the paths, the check on each accumulator's two tables, and each bundled
claim. -/
theorem argument_avoids (S : R.DirectCloseCompact Ds Shown O E) (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (S.argument f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧ PathsOpen O (S.transcript f point m batch) ∧
        JointAccepted S.generator O (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) := by
  intro ζ ζgood
  have ends : ∀ at' : List E, at'.length = (S.batch (S.view f point m batch)).n →
      (S.side (S.transcript f point m batch) ζ).truth
          (at'.take (S.side (S.transcript f point m batch) ζ).rounds) =
        S.finish (S.view f point m batch) ζ at' fun c e =>
          cubeSum S.wVars fun x => S.table f m x * S.forms (S.view f point m batch) at' c e x := by
    intro at' full
    unfold finish side
    dsimp only
    congr 1
    funext kind
    have ended := S.bundle_end f point m batch kind at' full
    have accs : (S.view f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
        (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
    rw [accs]
    change (match (S.opening f).first kind with
      | none => fun _ => (0 : K)
      | some _ => S.bundleTruth (S.transcript f point m batch) kind) _ = _
    rcases h : (S.opening f).first kind with _ | a
    · rfl
    · exact ended (by rw [h]; rfl)
  refine (sharedGame_avoids (S.degrees _) (S.fits _) (S.side_truth _ ζ) (S.rounds _) S.two
    (S.forms_lanes _) ends).mono fun ok shown accept => ?_
  obtain ⟨rows, sideTrue, named⟩ := shown accept
  obtain ⟨lanes, paths, joint⟩ := S.binds f point m batch rows named
  refine ⟨lanes, paths, joint, fun kind a w c h => ?_⟩
  have each := S.claimed_of_mix (S.transcript f point m batch) ζgood sideTrue kind
  unfold claimedOf truthOf at each
  rw [h] at each
  rw [← S.bundle_start _ kind a w c h]
  exact each.symm

omit [DecidableEq K] in
/-- Each draw of the argument has density at most `ε`. -/
theorem argument_densityLe {ε : ℝ} (fits : S.Fits ε) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (S.argument f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact sharedGame_densityLe (S.degrees _) (S.fits _) S.positive (S.side_truth _ ζ)
      (fits.shared _) fits.main

omit [DecidableEq K] in
/-- **On each path of the game that avoids the bad sets, the clear final verifier accepts the
clear claim of an accepted transcript's two tables** on `O`. -/
theorem game_avoids (S : R.DirectCloseCompact Ds Shown O E) :
    S.game.Avoids fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds O T.claim := by
  classical
  rintro (_ | f)
  · intro T h
    cases h
  intro point point_good
  rintro (_ | m)
  · intro T h
    cases h
  intro batch batch_good
  dsimp only
  rw [avoids_bind]
  refine (S.argument_avoids f point m batch).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, joint, bundled⟩ := shown accepted
  refine directCloseAccepts_of_checks (g := S.generator) lanes paths bundled
    fun kind a w c h => ?_
  by_contra false_claim
  have consistent : w ≠ sysMessage S.generator c →
      point ∉ consistencyHolds S.generator w c := fun differs inside => by
    apply point_good
    have member : point ∈ kindPointExceptions S.generator (S.opening f) kind :=
      mem_filter.mpr ⟨mem_univ _, a, w, c, h, differs, inside⟩
    cases kind
    · exact mem_union_left _ member
    · exact mem_union_right _ member
  apply batch_good
  have member : batch ∈ kindBatchExceptions S.generator O (S.opening f) point (S.body f m) kind :=
    mem_filter.mpr ⟨mem_univ _, a, w, c, h, false_claim, consistent, joint kind a w c h⟩
  cases kind
  · exact mem_union_left _ member
  · exact mem_union_right _ member

omit [DecidableEq K] in
/-- **Each draw of the game has density at most `ε`.** -/
theorem game_densityLe {ε : ℝ} (fits : S.Fits ε) : S.game.DensityLe ε := by
  rintro (_ | f)
  · trivial
  refine ⟨(pointExceptions_density S.generator (S.opening f)).trans fits.point, fun point => ?_⟩
  rintro (_ | m)
  · trivial
  refine ⟨(batchExceptions_density O (S.opening f) point (S.body f m) S.evaluates).trans
    fits.batch, fun batch => ?_⟩
  exact densityLe_bind (S.argument_densityLe fits f point m batch)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

omit [DecidableEq K] in
/-- **Knowledge of the compact game with ideal openings.** In the state-restoration experiment
with `Q` queries, the verifier accepts two tables whose clear claim the clear final verifier
`DirectCloseAccepts` rejects on `O` with probability at most `Q · ε`. The extractor reads the
two tables off the prover's messages and does not rewind. -/
theorem sound (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ} (fits : S.Fits ε) (st : Strategy (Option (Option (R.CloseTranscript Ds E))))
    (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.claim) ≤ Q * ε :=
  restore_sound S.game st (fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds O T.claim) ε
    S.game_avoids (S.game_densityLe fits) fits.nonneg Q

omit [DecidableEq K] in
/-- With ideal openings, the verifier accepts a statement with no accepted clear claim with
probability at most `Q · ε`. -/
theorem sound_forged (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (CloseForged O) ≤ Q * ε :=
  (prob_mono st _ fun _ forged clear =>
    forged fun a ha T hT => ⟨T.claim, rfl, clear a ha T hT⟩).trans (S.sound fits st Q)

omit [DecidableEq K] in
/-- **Knowledge of the compact game with Akita's openings.** Under DR-028's opening knowledge
for this game and the event `CloseForged`, with the error `εAkita`, each prover with Akita's
openings makes the verifier accept a statement with no accepted clear claim with probability at
most `Q · ε + εAkita`. -/
theorem real_sound (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ} (fits : S.Fits ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ)
    (εAkita : ℝ) (akita : OpeningKnowledge S.game winsOf (CloseForged O) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound_forged fits st Q) real

omit [DecidableEq K] in
/-- **Composition with ideal openings.** For every property `Fails` of a clear claim, the
verifier of the game accepts two tables whose clear claim fails with probability at most
`Q · ε` more than the probability that the clear verifier accepts that claim on `O` and it
fails. -/
theorem composed (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (DirectCloseCompression.AcceptsFailing Fails) ≤
      Q * ε + prob st (restore S.game Q [])
        (DirectCloseCompression.ClearAcceptsFailing O Fails) := by
  classical
  refine (prob_mono st _ (E' := fun res =>
    (¬ ∀ a, res = some a → ∀ T, a = some T → R.DirectCloseAccepts Ds O T.claim) ∨
      DirectCloseCompression.ClearAcceptsFailing O Fails res) fun res ⟨T, hres, fails⟩ => ?_).trans
    ((prob_or_le st _ _ _).trans (add_le_add_left (S.sound fits st Q) _))
  by_cases clear : R.DirectCloseAccepts Ds O T.claim
  · exact Or.inr ⟨T, hres, clear, fails⟩
  · exact Or.inl fun all => clear (all _ hres T rfl)

omit [DecidableEq K] in
/-- **Composition with Akita's openings.** With a bound `δ` on the probability that the clear
verifier accepts on `O` a failing clear claim of the game's two tables, each prover with
Akita's openings makes the verifier accept a failing claim with probability at most
`Q · ε + δ + εAkita`. -/
theorem composed_real (S : R.DirectCloseCompact Ds Shown O E) {ε δ : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    {Real : Type} (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (DirectCloseCompression.AcceptsFailing Fails) Q
      εAkita)
    (clear : ∀ st, prob st (restore S.game Q [])
      (DirectCloseCompression.ClearAcceptsFailing O Fails) ≤ δ)
    (real : Real) : winsOf real ≤ Q * ε + δ + εAkita :=
  OpeningKnowledge.transfer akita
    (fun st => (S.composed fits Fails st Q).trans (add_le_add_right (clear st) _)) real

omit [DecidableEq K] in
/-- **Completeness at the level of the claims.** For a clear claim that the clear final verifier
accepts on `O`, coefficients of which each accumulator's message is the systematic message, and
messages that hold the honest two tables: the transcript holds the claim, has the five parts at
every challenge, and no challenge of the game before the sum-check is bad. -/
theorem honest_complete {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestBody O p) (point : Fin ℓz → E) (batch : E) :
    (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (S.transcript f point m batch) ∧ PathsOpen O (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) ∧
        JointClaimed S.generator O (S.transcript f point m batch) ∧
        JointAccepted S.generator O (S.transcript f point m batch)) ∧
      pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptions S.generator O (S.opening f) point (S.body f m) = ∅ ∧
      S.mixBad (S.transcript f point m batch) = ∅ := by
  classical
  have same : S.transcript f point m batch = honest O p coeffs steps z0 zn point batch := by
    unfold transcript honest
    rw [first, main]
  have parts := honest_checks (E := E) S.evaluates accepts systematic point batch
  rw [← same] at parts
  have claimed := parts.2.2.2.1
  have held : (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ := by
    rw [same]
    exact honest_claim O p coeffs steps z0 zn point batch
  refine ⟨held, parts, ?_, ?_, ?_⟩
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, differs, _⟩ => differs ?_
      exact (claimed _ a w c h).1
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, false_claim, _⟩ => false_claim ?_
      exact claimed _ a w c h
  · have zero : (fun j : Fin (S.coords + S.coords) => S.coord (S.slot j).2
        (claimedOf (S.transcript f point m batch) (S.slot j).1 -
          S.truthOf (S.transcript f point m batch) (S.slot j).1 [])) = fun _ => 0 := by
      funext j
      have none : claimedOf (S.transcript f point m batch) (S.slot j).1 -
          S.truthOf (S.transcript f point m batch) (S.slot j).1 [] = 0 := by
        unfold claimedOf truthOf
        rcases h : (S.transcript f point m batch).opening.first (S.slot j).1 with _ | ⟨a, w, c⟩
        · simp
        · dsimp only
          rw [S.bundle_start _ _ a w c h, parts.2.2.1 _ a w c h, sub_self]
      rw [none, map_zero]
    rw [mixBad, zero]
    have : Lib.coeffPoly (fun _ : Fin (S.coords + S.coords) => (0 : E)) = 0 := by
      simp [Lib.coeffPoly]
    rw [this, zeros, ite_eq_left rfl]

omit [DecidableEq K] in
/-- **With no hash accumulator no challenge before the sum-check has a bad value**, and the
side claim of the sum-check is the zero sum from the claim zero: the argument is the lanes'
sum-check and the scalar main sum-check. -/
theorem bad_of_no_accumulator (f : S.First) (absent : ∀ kind, (S.opening f).first kind = none)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (ζ : E) :
    pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptions S.generator O (S.opening f) point (S.body f m) = ∅ ∧
      S.mixBad (S.transcript f point m batch) = ∅ ∧
      (S.side (S.transcript f point m batch) ζ).claim = 0 ∧
      ∀ at', (S.side (S.transcript f point m batch) ζ).truth at' = 0 := by
  classical
  have claimedZero : ∀ kind, claimedOf (S.transcript f point m batch) kind = 0 := fun kind => by
    unfold claimedOf
    change (match (S.opening f).first kind with
      | none => (0 : K)
      | some a => a.1.claim.η) = 0
    rw [absent]
  have truthZero : ∀ kind at', S.truthOf (S.transcript f point m batch) kind at' = 0 :=
    fun kind at' => by
      unfold truthOf
      change (match (S.opening f).first kind with
        | none => fun _ => (0 : K)
        | some _ => S.bundleTruth (S.transcript f point m batch) kind) at' = 0
      rw [absent]
  refine ⟨?_, ?_, ?_, ?_, fun at' => ?_⟩
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
      exact filter_false_of_mem fun candidate _ ⟨a, w, c, h, _⟩ => by
        rw [absent] at h
        cases h
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
      exact filter_false_of_mem fun candidate _ ⟨a, w, c, h, _⟩ => by
        rw [absent] at h
        cases h
  · have zero : (fun j : Fin (S.coords + S.coords) => S.coord (S.slot j).2
        (claimedOf (S.transcript f point m batch) (S.slot j).1 -
          S.truthOf (S.transcript f point m batch) (S.slot j).1 [])) = fun _ => 0 := by
      funext j
      rw [claimedZero, truthZero, sub_self, map_zero]
    rw [mixBad, zero]
    have : Lib.coeffPoly (fun _ : Fin (S.coords + S.coords) => (0 : E)) = 0 := by
      simp [Lib.coeffPoly]
    rw [this, zeros, ite_eq_left rfl]
  · unfold side mix
    dsimp only
    exact Finset.sum_eq_zero fun j _ => by rw [claimedZero, map_zero, mul_zero]
  · unfold side mix
    dsimp only
    exact Finset.sum_eq_zero fun j _ => by rw [truthZero, map_zero, mul_zero]

omit [DecidableEq K] in
/-- **The draws fit when every size is at most `bound`** and `bound / |E| ≤ ε`. -/
theorem Fits.of_sizes {bound : ℕ} {ε : ℝ} (size : (bound : ℝ) / Fintype.card E ≤ ε)
    (point : 2 * ℓz ≤ bound)
    (batch : (Ds .light).queries + (Ds .refresh).queries + 2 ≤ bound)
    (mix : S.coords + S.coords ≤ bound)
    (shared : ∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ bound)
    (main : S.lanes + S.values + 2 ≤ bound) : S.Fits ε := by
  have under {x : ℕ} (le : x ≤ bound) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) (Nat.cast_nonneg _)).trans size
  exact ⟨le_trans (by positivity) size, under point, under batch, under mix,
    fun V => under (shared V), under main⟩

end DirectCloseCompact

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
