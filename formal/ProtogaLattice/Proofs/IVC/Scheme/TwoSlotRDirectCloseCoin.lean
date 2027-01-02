import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Coins

/-!
# Variant R: the compact game of the direct close with drawn positions

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

In `Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact` the opened positions are those that the clear
spot-check decider's sponge gives the accumulator's root, its claim and the whole accumulated
message. A verifier that holds no cell of the first table cannot compute them, and they are not
its draw. Here the positions are the verifier's coins: field elements that it draws after the
first table is fixed, as it draws the consistency point and the batching challenge. The
verifier's view then holds no cell of a table.

What changes against the compact game:

* **The positions are a draw.** After the first message the verifier draws `SpotCoins`, one
  field element a position and kind. Its bad set `spotExceptions` is a count for one word: the
  draws at whose every position the codeword of a far message agrees with the word that the
  first message declares under the root (`DirectCloseCoin.word`). No sponge and no query
  enters.
* **The setup binds at every position.** `DirectCloseCoin.binds` and `bundle_end` hold for
  every choice of positions, since the positions are an input of the verifier's view.
* **The conclusion is the relaxed predicate.** An accepted transcript off the bad sets has
  `DirectCloseRelaxed` at the drawn elements and `SpotChecked`. It does not have
  `DirectCloseAccepts`, whose decider draws its positions from a sponge over the message.
  `DirectCloseAccepts` stays the statement of the uncompressed scheme.

Use `DirectCloseCoin.game_avoids` and `game_densityLe` for the game,
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed` for the extractor in one experiment over the
permutation and the coins, and `DirectCloseCoin.toCompact` for the compact game of a setup.

* `SpotCoins`, `SpotCoins.of`, `SpotCoins.lists`, `placesAt`: **the drawn elements** and the
  positions that they name.
* `DirectCloseRelaxed`, `directCloseAccepts_iff_at`: **the relaxed predicate**: every check of
  the clear final verifier with the decider's checks at the positions of given lists; the clear
  verifier is the relaxed predicate at the lists that its sponge squeezes.
* `CompactView.at`, `spongePlaces`, `CompactView.of_eq_at`: the verifier's view at given
  positions.
* `PathsOpenAt`, `JointClaimedAt`, `JointAcceptedAt`, `directCloseRelaxed_of_checks`: the parts
  at given positions, and **the reduction to the relaxed predicate**.
* `PathsShapedAt`, `PathsHashOn`, `pathsOpenAt_iff`: `PathsOpenAt` as the part that reads no
  permutation and the part that reads it.
* `kindBatchExceptionsAt`, `batchExceptionsAt` with their counts.
* `DirectCloseCoin`, `DirectCloseCoin.toCompact`: **the setup**, and the compact game's setup
  that it gives.
* `CoinTranscript`, `SpotChecked`, `DirectCloseCoin.spotExceptions`, `argument`, `game`: **the
  game.**
* `DirectCloseCoin.Fits`, `argument_avoids`, `game_avoids`, `spotExceptions_density`,
  `game_densityLe`, `sound`, `real_sound`, `composed`, `composed_real`: knowledge with ideal
  openings and under `OpeningKnowledge`.
* `honestCoinBody`, `honestAt`, `honestAt_claim`, `honest_checks_at`,
  `DirectCloseCoin.honest_complete`, `bad_of_no_accumulator`: **completeness at the level of the
  claims**, and no bad challenge with no hash accumulator. `spotAcceptsAt_coinOpen` gives the
  relaxed predicate of an honest accumulator at every draw.
* `DirectCloseCoin.Fits.of_sizes`: the sizes of the draws.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp)

omit [NeZero q] [Fact q.Prime] in
/-- **The verifier's draw of the positions**: for each kind, one field element a position. -/
abbrev SpotCoins : Type :=
  (Fin (Ds .light).queries → ZMod q) × (Fin (Ds .refresh).queries → ZMod q)

variable {Ds} in
omit [NeZero q] [Fact q.Prime] in
/-- A kind's drawn elements. -/
def SpotCoins.of (x : SpotCoins Ds) : ∀ kind, Fin (Ds kind).queries → ZMod q
  | .light => x.1
  | .refresh => x.2

variable {Ds} in
omit [NeZero q] [Fact q.Prime] in
/-- A kind's drawn elements as a list. -/
def SpotCoins.lists (x : SpotCoins Ds) (kind : CircuitKind) : List (ZMod q) :=
  List.ofFn (x.of kind)

/-- **The positions that lists of elements name**, as the clear decider reads a squeezed
element. -/
def placesAt (l : CircuitKind → List (ZMod q)) (kind : CircuitKind)
    (j : Fin (Ds kind).queries) : Fin ν → Bool :=
  (R.steps kind).spotPositions (Ds kind) (l kind) j

section Relaxed

variable [Fact (NonSquare q r)] [NeZero N]

/-- **The relaxed final predicate of the direct close**, on the permutation `O` and at the
elements `l`: every check of the clear final verifier `DirectCloseAccepts` that reads no
sponge, and for each kind's accumulator the decider's checks at the positions that `l` names:
each path has the tree's height, runs to its position and opens the accumulator's root to the
symbol of the message's codeword there, and the accumulator's claim holds of that codeword.

It is the target of the game with drawn positions. It is weaker than `DirectCloseAccepts` as a
statement about one claim, because nothing in it says how `l` was chosen: the game draws `l`
after the first table, and `SpotChecked` records what the draw shows. -/
def DirectCloseRelaxed (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (l : CircuitKind → List (ZMod q)) (claim : R.DirectCloseClaim Ds) : Prop :=
  claim.Checks R.state (fun kind x w => (R.steps kind).step.system.Sat x w)
      (fun U => U.1.schedule.within X.cap) q ∧
    ∀ p, claim.proof = some p →
      (∀ kind a W, p.close.acc kind = some (a, W) →
        (R.steps kind).SpotAcceptsAt (Ds kind) O a W (l kind)) ∧
      DirectClose.Short (R := R) (Ds := Ds) p.close

/-- **The clear final verifier is the relaxed predicate at the elements that its sponge
squeezes** for each accumulator and its message. -/
theorem directCloseAccepts_iff_at (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseAccepts Ds O claim ↔
      claim.Checks R.state (fun kind x w => (R.steps kind).step.system.Sat x w)
          (fun U => U.1.schedule.within X.cap) q ∧
        ∀ p, claim.proof = some p →
          (∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAcceptsAt (Ds kind) O a W
              ((R.steps kind).spotSqueezeOn (Ds kind) O a W.msg)) ∧
          DirectClose.Short (R := R) (Ds := Ds) p.close := by
  rw [R.directCloseAccepts_iff]
  refine and_congr Iff.rfl (forall₂_congr fun p _ => and_congr ?_ Iff.rfl)
  exact forall₄_congr fun kind a W _ => CompiledStep.run_spotDecideM _ _ _ _ _

end Relaxed

variable {R Ds} {E : Type}

/-- **The verifier's view at given positions**: the statement, the shown part of each
accumulator's instance, the prover's clear values, the positions and the two challenges. -/
def CompactView.at {Shown : Type} (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (o : R.CloseOpening) (shown : Shown) (point : Fin ℓz → E) (batch : E) :
    R.CompactView Ds Shown E where
  steps := o.steps
  z0 := o.z0
  zn := o.zn
  accs kind := (o.first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩
  shown := shown
  places := pl
  point := point
  batch := batch

/-- The positions that the clear decider's sponge on `O` gives the accumulators of a first
table. -/
def spongePlaces (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (o : R.CloseOpening)
    (kind : CircuitKind) (j : Fin (Ds kind).queries) : Fin ν → Bool :=
  match o.first kind with
  | none => fun _ => false
  | some f => R.spotPlaces Ds O kind f.1 f.2.1 j

omit [NeZero q] in
/-- The view of the compact game is the view at the sponge's positions. -/
theorem CompactView.of_eq_at {Shown : Type} (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (o : R.CloseOpening) (shown : Shown) (point : Fin ℓz → E) (batch : E) :
    CompactView.of O o shown point batch =
      CompactView.at (Ds := Ds) (spongePlaces O o) o shown point batch :=
  rfl

/-- **Each accumulator's paths open its root at the positions `pl`** on `O`: every path has the
tree's height, opens the leaf of its opened symbol under the accumulator's root, and runs to
its position. -/
def PathsOpenAt (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    (∀ j, (T.body.paths kind j).length = (R.steps kind).accHeight) ∧
    (∀ j, (R.steps kind).acc.VerifiesOn O a.root
      ((R.steps kind).coords (T.body.symbols kind j)) (T.body.paths kind j)) ∧
    ∀ j, (T.body.paths kind j).map Prod.fst =
      digits (R.steps kind).acc.arity (R.steps kind).accHeight (binEquiv ν (pl kind j))

/-- **The part of `PathsOpenAt` that reads no permutation**: each path has the tree's height and
runs to its position. -/
def PathsShapedAt (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    (∀ j, (T.body.paths kind j).length = (R.steps kind).accHeight) ∧
    ∀ j, (T.body.paths kind j).map Prod.fst =
      digits (R.steps kind).acc.arity (R.steps kind).accHeight (binEquiv ν (pl kind j))

/-- **The part of `PathsOpenAt` that reads the permutation**: each path opens the leaf of its
opened symbol under the accumulator's root on `O`. It reads the two tables and no position, so
a verifier that holds the two tables checks it with the tree's calls to `O`. -/
def PathsHashOn (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    ∀ j, (R.steps kind).acc.VerifiesOn O a.root
      ((R.steps kind).coords (T.body.symbols kind j)) (T.body.paths kind j)

omit [NeZero q] in
/-- **`PathsOpenAt` is the shape of the paths and their hashes.** -/
theorem pathsOpenAt_iff {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {T : R.CloseTranscript Ds E} :
    PathsOpenAt O pl T ↔ PathsShapedAt pl T ∧ PathsHashOn O T :=
  ⟨fun opened => ⟨fun kind a w c h => ⟨(opened kind a w c h).1, (opened kind a w c h).2.2⟩,
      fun kind a w c h => (opened kind a w c h).2.1⟩,
    fun both kind a w c h =>
      ⟨(both.1 kind a w c h).1, both.2 kind a w c h, (both.1 kind a w c h).2⟩⟩

/-- **The claim on each accumulator's two tables at the positions `pl`.** -/
def JointClaimedAt (g : K) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ (pl kind)
      (T.body.symbols kind)

variable [Field E] [Algebra E K]

/-- **The check on each accumulator's two tables at the positions `pl`** and the transcript's
challenges. -/
def JointAcceptedAt (g : K) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    jointAccepts g w c a.claim.α a.claim.μ (pl kind) (T.body.symbols kind) T.point T.batch

omit [NeZero q] [Field E] [Algebra E K] in
theorem pathsOpen_of_at {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {T : R.CloseTranscript Ds E} (paths : PathsOpenAt O (spongePlaces O T.opening) T) :
    PathsOpen O T := fun kind a w c h => by
  have opened := paths kind a w c h
  simp only [spongePlaces, h] at opened
  exact opened

omit [NeZero q] in
theorem jointAccepted_of_at {g : K} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {T : R.CloseTranscript Ds E} (joint : JointAcceptedAt g (spongePlaces O T.opening) T) :
    JointAccepted g O T := fun kind a w c h => by
  have accepted := joint kind a w c h
  have places : spongePlaces O T.opening kind = R.spotPlaces Ds O kind a w := by
    funext j
    simp only [spongePlaces, h]
  rw [places] at accepted
  exact accepted

variable [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

omit [Field E] [Algebra E K] [DecidableEq K] in
/-- **The reduction to the relaxed predicate, check by check.** For a transcript on `O` and
elements `l`, the parts at the positions that `l` names give `DirectCloseRelaxed` on `O` at `l`
for the clear claim of the two tables. Each conjunct comes from one part, as in
`directCloseAccepts_of_checks`, and no part reads a sponge. -/
theorem directCloseRelaxed_of_checks {g : K}
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {l : CircuitKind → List (ZMod q)}
    {T : R.CloseTranscript Ds E} (lanes : LaneChecked T)
    (paths : PathsOpenAt O (R.placesAt Ds l) T) (bundled : Bundled T)
    (joint : JointClaimedAt g (R.placesAt Ds l) T) : R.DirectCloseRelaxed Ds O l T.claim := by
  refine ⟨lanes.1, fun p hp => ?_⟩
  obtain rfl : _ = p := Option.some.inj hp
  refine ⟨fun kind a W hacc => ?_, lanes.2⟩
  change (T.opening.first kind).map (fun f => (f.1, (⟨f.2.1, T.body.paths kind⟩ :
    (R.steps kind).SpotOpening (Ds kind)))) = some (a, W) at hacc
  rcases hfirst : T.opening.first kind with _ | ⟨a', w, c⟩
  · rw [hfirst] at hacc
    cases hacc
  · rw [hfirst] at hacc
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hacc)
    obtain ⟨heights, verifies, directions⟩ := paths kind a' w c hfirst
    obtain ⟨-, evaluation, symbols⟩ := joint kind a' w c hfirst
    refine ⟨heights, fun j => ?_, directions, w, rfl, fun _ => evaluation,
      bundled kind a' w c hfirst⟩
    have opened := verifies j
    rw [← symbols j] at opened
    exact opened

/-! ## Completeness at the level of the claims -/

section Honest

variable (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds))
  (coeffs : CircuitKind → Fin (2 ^ ℓz) → K)
  (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)

omit [Fact q.Prime] in
/-- **The honest main table at the positions `pl`**: the proof's running instance and
uncertified steps, each accumulator's paths, and the symbols of each message's codeword at
`pl`. -/
def honestCoinBody : R.CloseBody Ds :=
  ⟨p.running, p.close.pending, p.close.last,
    fun kind j => match p.close.acc kind with
      | some aW => aW.2.paths j
      | none => [],
    fun kind j => match p.close.acc kind with
      | some aW => (R.steps kind).step.code.encode aW.2.msg (pl kind j)
      | none => 0⟩

/-- The honest transcript at the positions `pl`, a consistency point and a batching
challenge. -/
def honestAt (steps : ℕ) (z0 zn : R.types.State) (point : Fin ℓz → E) (batch : E) :
    R.CloseTranscript Ds E :=
  ⟨honestOpening p coeffs steps z0 zn, point, honestCoinBody p pl, batch⟩

omit [NeZero q] [Field E] [Algebra E K] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The honest transcript's clear claim is the claim. -/
theorem honestAt_claim (steps : ℕ) (z0 zn : R.types.State) (point : Fin ℓz → E) (batch : E) :
    (honestAt p coeffs pl steps z0 zn point batch).claim = ⟨steps, z0, zn, some p⟩ := by
  obtain ⟨running, pending, last, acc⟩ := p
  unfold honestAt honestOpening honestCoinBody CloseTranscript.claim
  dsimp only
  refine congrArg (fun acc' => (⟨steps, z0, zn, some ⟨running, ⟨pending, last, acc'⟩⟩⟩ :
    R.DirectCloseClaim Ds)) (funext fun kind => ?_)
  generalize acc kind = x
  rcases x with _ | ⟨a, W⟩ <;> rfl

variable {p coeffs}

omit [DecidableEq K] in
/-- **Completeness at the level of the claims.** For a claim with the relaxed predicate on `O`
at the elements `l`, and coefficients of which each accumulator's message is the systematic
message, the honest transcript at the positions that `l` names has, at every consistency point
and batching challenge, the parts that the argument shows, and the check on each accumulator's
two tables accepts. -/
theorem honest_checks_at {g : K} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (evaluates : ∀ kind, EvaluatesOn g (R.steps kind).step.code)
    {l : CircuitKind → List (ZMod q)} {steps : ℕ} {z0 zn : R.types.State}
    (relaxed : R.DirectCloseRelaxed Ds O l ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage g (coeffs kind)) (point : Fin ℓz → E) (batch : E) :
    LaneChecked (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) ∧
      PathsOpenAt O (R.placesAt Ds l)
        (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) ∧
      Bundled (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) ∧
      JointClaimedAt g (R.placesAt Ds l)
        (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) ∧
      JointAcceptedAt g (R.placesAt Ds l)
        (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) := by
  obtain ⟨checks, decided⟩ := relaxed
  obtain ⟨accepted, short⟩ := decided p rfl
  have each : ∀ kind a w c,
      (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch).opening.first kind =
        some (a, w, c) →
      ∃ W, p.close.acc kind = some (a, W) ∧ W.msg = w ∧ c = coeffs kind := by
    intro kind a w c h
    change (p.close.acc kind).map (fun aW => (aW.1, aW.2.msg, coeffs kind)) = some (a, w, c) at h
    rcases hacc : p.close.acc kind with _ | ⟨a', W⟩
    · rw [hacc] at h
      cases h
    · rw [hacc] at h
      obtain ⟨rfl, rfl, rfl⟩ : a' = a ∧ W.msg = w ∧ coeffs kind = c := by
        simpa using Option.some.inj h
      exact ⟨W, rfl, rfl, rfl⟩
  have paths_eq : ∀ kind a W, p.close.acc kind = some (a, W) → ∀ j,
      (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch).body.paths kind j =
        W.paths j := by
    intro kind a W hacc j
    change (match p.close.acc kind with
      | some aW => aW.2.paths j
      | none => []) = _
    rw [hacc]
  have symbols_eq : ∀ kind a W, p.close.acc kind = some (a, W) → ∀ j,
      (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch).body.symbols kind j =
        (R.steps kind).step.code.encode W.msg (R.placesAt Ds l kind j) := by
    intro kind a W hacc j
    change (match p.close.acc kind with
      | some aW => (R.steps kind).step.code.encode aW.2.msg (R.placesAt Ds l kind j)
      | none => 0) = _
    rw [hacc]
  have claimed : JointClaimedAt g (R.placesAt Ds l)
      (honestAt p coeffs (R.placesAt Ds l) steps z0 zn point batch) := by
    intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨-, -, -, w', encoded, evaluation, -⟩ := accepted kind a W hacc
    obtain rfl := (R.steps kind).step.code.injective encoded
    exact ⟨systematic kind a W hacc, evaluation 0, fun j => (symbols_eq kind a W hacc j).symm⟩
  refine ⟨⟨?_, short⟩, ?_, ?_, claimed, fun kind a w c h =>
    jointAccepts_of_claim (evaluates kind) (claimed kind a w c h) point batch⟩
  · rw [honestAt_claim]
    exact checks
  · intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨heights, verifies, directions, -⟩ := accepted kind a W hacc
    refine ⟨fun j => ?_, fun j => ?_, fun j => ?_⟩
    · rw [paths_eq kind a W hacc]
      exact heights j
    · rw [paths_eq kind a W hacc, symbols_eq kind a W hacc]
      exact verifies j
    · rw [paths_eq kind a W hacc]
      exact directions j
  · intro kind a w c h
    obtain ⟨W, hacc, rfl, rfl⟩ := each kind a _ c h
    obtain ⟨-, -, -, w', encoded, -, bundled⟩ := accepted kind a W hacc
    obtain rfl := (R.steps kind).step.code.injective encoded
    exact bundled

end Honest

section Exceptions

variable [Fintype E] [DecidableEq E]

open Classical in
/-- The batching challenges at which a kind's false claim on its two tables at the positions
`pl` is accepted, for a consistency point outside that kind's bad set. -/
noncomputable def kindBatchExceptionsAt (g : K)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (o : R.CloseOpening)
    (point : Fin ℓz → E) (b : R.CloseBody Ds) (kind : CircuitKind) : Finset E :=
  univ.filter fun batch => ∃ a w c, o.first kind = some (a, w, c) ∧
    ¬ JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ (pl kind)
        (b.symbols kind) ∧
      (w ≠ sysMessage g c → point ∉ consistencyHolds g w c) ∧
      jointAccepts g w c a.claim.α a.claim.μ (pl kind) (b.symbols kind) point batch

/-- **The bad set of the batching challenge at the positions `pl`**, fixed by both tables, the
positions and the point. -/
noncomputable def batchExceptionsAt (g : K) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds) : Finset E :=
  kindBatchExceptionsAt g pl o point b .light ∪ kindBatchExceptionsAt g pl o point b .refresh

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- A kind's bad batching challenges number at most its positions and one. -/
theorem card_kindBatchExceptionsAt_le {g : K}
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (o : R.CloseOpening)
    (point : Fin ℓz → E) (b : R.CloseBody Ds) (kind : CircuitKind)
    (evaluates : EvaluatesOn g (R.steps kind).step.code) :
    (kindBatchExceptionsAt g pl o point b kind).card ≤ (Ds kind).queries + 1 := by
  classical
  unfold kindBatchExceptionsAt
  rcases hfirst : o.first kind with _ | ⟨a, w, c⟩
  · rw [filter_false_of_mem fun batch _ ⟨_, _, _, h, _⟩ => nomatch h]
    exact Nat.zero_le _
  · by_cases claim : JointClaim g (R.steps kind).step.code w c a.claim.α a.claim.μ (pl kind)
        (b.symbols kind) ∨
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

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The batching challenge's bad set has density at most the two kinds' positions and two, over
`|E|`. -/
theorem batchExceptionsAt_density {g : K} (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (o : R.CloseOpening) (point : Fin ℓz → E) (b : R.CloseBody Ds)
    (evaluates : ∀ kind, EvaluatesOn g (R.steps kind).step.code) :
    ((batchExceptionsAt g pl o point b).card : ℝ) / Fintype.card E ≤
      (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E := by
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have card : (batchExceptionsAt g pl o point b).card ≤
      (Ds .light).queries + (Ds .refresh).queries + 2 := by
    refine (card_union_le _ _).trans ?_
    have light := card_kindBatchExceptionsAt_le pl o point b .light (evaluates .light)
    have refresh := card_kindBatchExceptionsAt_le pl o point b .refresh (evaluates .refresh)
    omega
  exact_mod_cast card

end Exceptions

variable [Fintype E] [DecidableEq E]

variable (R Ds) in
/-- **The setup of the compact game of the direct close with drawn positions** on the
permutation `O`, with challenges in `E` and the prover's clear values in `Shown`.

The fields are those of `DirectCloseCompact`, with two differences.

* `word`: **the word that the first message declares under each accumulator's root.** It is no
  cell of a table that the verifier opens. The bad set of the positions' draw is counted
  against it, so it is fixed before the draw. The experiment over the permutation relates it to
  the prover's queries (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed`).
* `bundle_end`, `binds`: at every choice `pl` of positions in the verifier's view, where
  `DirectCloseCompact` asks them at the positions of the clear decider's sponge. A register
  takes the positions as an input, so its binding does not depend on how they were drawn.
  `binds` gives `PathsOpenAt` and `JointAcceptedAt` at `pl`.
* `Paths`: **what the register binds of the paths.** By default it is `PathsOpenAt O`: the
  register's rows hash each path on `O`. A register with no row for a path's hashes has
  `PathsShapedAt` here, and then `O` is read by no field: its final verifier checks
  `PathsHashOn` in the clear (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal`). The game, the
  sizes of its draws and the provers of a setup do not depend on `Paths`. -/
structure DirectCloseCoin (Shown : Type)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (E : Type)
    [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
    (Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop :=
      fun pl T => PathsOpenAt O pl T) where
  First : Type
  Main : Type
  opening : First → R.CloseOpening
  word : First → CircuitKind → (Fin ν → Bool) → K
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
  bundle_end : ∀ pl f point m batch' kind (at' : List E),
    at'.length = (batch (CompactView.at pl (opening f) (shown f m) point batch')).n →
    ((opening f).first kind).isSome →
    bundleTruth ⟨opening f, point, body f m, batch'⟩ kind (embed (at'.take (ℓ₀ + ℓ₁))) =
      bundleEnd (CompactView.at pl (opening f) (shown f m) point batch') kind at'
        fun c e => cubeSum wVars fun x => table f m x *
          forms (CompactView.at pl (opening f) (shown f m) point batch') at' c e x
  binds : ∀ pl f point m batch',
    (∀ j, (∀ i < 2 ^ (batch (CompactView.at pl (opening f) (shown f m) point batch')).n,
        (batch (CompactView.at pl (opening f) (shown f m) point batch')).residual
          ((batch (CompactView.at pl (opening f) (shown f m) point batch')).lane j)
          ((batch (CompactView.at pl (opening f) (shown f m) point batch')).columns wVars
            (table f m) (weights (CompactView.at pl (opening f) (shown f m) point batch'))) i =
          0) ∧
      ∀ i < 2 ^ (batch (CompactView.at pl (opening f) (shown f m) point batch')).n,
        (batch (CompactView.at pl (opening f) (shown f m) point batch')).residual
          ((batch (CompactView.at pl (opening f) (shown f m) point batch')).ccs j)
          ((batch (CompactView.at pl (opening f) (shown f m) point batch')).columns wVars
            (table f m) (weights (CompactView.at pl (opening f) (shown f m) point batch'))) i =
          0) →
    (∃ at' : List E, ∃ msg : Named,
      at'.length = (batch (CompactView.at pl (opening f) (shown f m) point batch')).n ∧
      ∀ c e, cubeSum wVars (fun x => table f m x *
          forms (CompactView.at pl (opening f) (shown f m) point batch') at' c e x) =
        named (CompactView.at pl (opening f) (shown f m) point batch') msg c e) →
    LaneChecked (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      Paths pl (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      JointAcceptedAt generator pl (⟨opening f, point, body f m, batch'⟩ : R.CloseTranscript Ds E)

variable (R Ds) in
/-- **An accepted transcript of the game with drawn positions**: the two tables with the two
challenges, the drawn elements, and the word that the first message declares under each
root. -/
structure CoinTranscript (E : Type) where
  close : R.CloseTranscript Ds E
  coins : SpotCoins Ds
  word : CircuitKind → (Fin ν → Bool) → K

omit [NeZero q] [Fact q.Prime] [Field E] [Algebra E K] [Fact (NonSquare q r)] [NeZero N]
  [Fintype E] [DecidableEq E] in
/-- **What the draw of the positions shows**: an accumulator's message whose codeword is
farther than the radius from the declared word differs from it at a drawn position. -/
def SpotChecked (T : R.CoinTranscript Ds E) : Prop :=
  ∀ kind a w c, T.close.opening.first kind = some (a, w, c) →
    (R.steps kind).step.radius <
        hammingDist (T.word kind) ((R.steps kind).step.code.encode w) →
      ∃ j, T.word kind (R.placesAt Ds T.coins.lists kind j) ≠
        (R.steps kind).step.code.encode w (R.placesAt Ds T.coins.lists kind j)

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

instance : Nonempty S.Named := S.named_nonempty

/-- **The setup of the compact game that a setup with drawn positions gives**: its fields at
the positions of the clear decider's sponge. A register that binds at every position binds
there. -/
def toCompact :
    R.DirectCloseCompact Ds Shown O E fun T => Paths (spongePlaces O T.opening) T where
  First := S.First
  Main := S.Main
  opening := S.opening
  body := S.body
  shown := S.shown
  table := S.table
  generator := S.generator
  evaluates := S.evaluates
  coords := S.coords
  coord := S.coord
  coord_faithful := S.coord_faithful
  two := S.two
  degree := S.degree
  positive := S.positive
  bundleTruth := S.bundleTruth
  bundleRound := S.bundleRound
  bundle_rounds := S.bundle_rounds
  bundle_start := S.bundle_start
  wVars := S.wVars
  lanes := S.lanes
  values := S.values
  batch := S.batch
  weights := S.weights
  codec := S.codec
  degrees := S.degrees
  fits := S.fits
  rounds := S.rounds
  forms := S.forms
  forms_lanes := S.forms_lanes
  Named := S.Named
  named_nonempty := S.named_nonempty
  named := S.named
  bundleEnd := S.bundleEnd
  bundle_end f point m batch' kind at' := S.bundle_end (spongePlaces O (S.opening f)) f point m
    batch' kind at'
  binds f point m batch' rows named := by
    obtain ⟨lanes, paths, joint⟩ :=
      S.binds (spongePlaces O (S.opening f)) f point m batch' rows named
    exact ⟨lanes, paths, jointAccepted_of_at joint⟩

/-- The transcript of two messages and two challenges: the two tables that the messages hold. -/
abbrev transcript (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    R.CloseTranscript Ds E :=
  ⟨S.opening f, point, S.body f m, batch⟩

/-- The verifier's view of two messages, the positions and two challenges. -/
abbrev view (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) : R.CompactView Ds Shown E :=
  CompactView.at pl (S.opening f) (S.shown f m) point batch

/-- A kind's bad draws of positions: none for a kind with no hash accumulator, and otherwise
those of the declared word and the codeword of the accumulator's message. -/
noncomputable def kindSpotExceptions (f : S.First) (kind : CircuitKind) :
    Finset (Fin (Ds kind).queries → ZMod q) :=
  match (S.opening f).first kind with
  | none => ∅
  | some a => (R.steps kind).coinBad (Ds kind) (S.word f kind)
      ((R.steps kind).step.code.encode a.2.1)

open Classical in
/-- **The bad set of the positions' draw**, fixed by the first message: the draws whose
elements of some kind are bad for that kind's declared word. -/
noncomputable def spotExceptions (f : S.First) : Finset (SpotCoins Ds) :=
  univ.filter fun x => x.1 ∈ S.kindSpotExceptions f .light ∨
    x.2 ∈ S.kindSpotExceptions f .refresh

/-- **What the side claim ends in**: the mix of each kind's `bundleEnd` of the named values. -/
noncomputable def finish (V : R.CompactView Ds Shown E) (ζ : E) (point : List E)
    (v : Fin S.lanes → Fin S.values → E) : E :=
  S.toCompact.mix ζ fun kind => match V.accs kind with
    | none => 0
    | some _ => S.bundleEnd V kind point v

/-- **The argument on the two tables at the positions `pl`**: the mixing challenge, then one
sum-check for all lanes and both bundled claims, the named values, and the scalar main
sum-check. -/
noncomputable def argument (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) : Game Bool :=
  .draw E (S.toCompact.mixBad (S.transcript f point m batch)) fun ζ =>
    sharedGame (S.batch (S.view pl f point m batch)) (S.weights (S.view pl f point m batch))
      (S.table f m) S.wVars (S.codec (S.view pl f point m batch))
      (S.toCompact.side (S.transcript f point m batch) ζ) (S.forms (S.view pl f point m batch))
      (S.finish (S.view pl f point m batch) ζ) S.Named (S.named (S.view pl f point m batch))

/-- **The compact game of the direct close with drawn positions.** The prover sends the first
message. The verifier draws the positions and the consistency point. The prover sends the main
message, with the paths and the symbols at the drawn positions. The verifier draws the batching
challenge, and the argument runs at the drawn positions. -/
noncomputable def game : Game (Option (R.CoinTranscript Ds E)) :=
  .recv (Option S.First) fun
    | none => .pure none
    | some f => .draw (SpotCoins Ds) (S.spotExceptions f) fun x =>
      .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
        .recv (Option S.Main) fun
          | none => .pure none
          | some m =>
            .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
                (S.body f m)) fun batch =>
              Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
                .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

/-- **The sizes of the game's draws**, each at most `ε`: the positions, the consistency point,
the batching challenge, the mixing challenge, a draw of the lanes' sum-check, and a draw of the
scalar main sum-check. The positions' size is the two kinds' `spotShare`: it is the one draw
whose size does not fall with `|E|`. -/
structure Fits (ε : ℝ) : Prop where
  nonneg : 0 ≤ ε
  spot : (R.steps .light).spotShare (Ds .light) + (R.steps .refresh).spotShare (Ds .refresh) ≤ ε
  point : ((2 * ℓz : ℕ) : ℝ) / Fintype.card E ≤ ε
  batch : (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε
  mix : ((S.coords + S.coords : ℕ) : ℝ) / Fintype.card E ≤ ε
  shared : ∀ V, (((S.batch V).n + S.degree + (S.batch V).members : ℕ) : ℝ) /
    Fintype.card E ≤ ε
  main : ((S.lanes + S.values + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- **The setup's register binds on `σ`**: the field `binds`, read on the function `σ` in place
of the setup's own. Residuals that vanish, with a named message that agrees with the table,
give the lanes' checks, the paths on `σ`, and the check on each accumulator's two tables. -/
def BindsOn (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) : Prop :=
  ∀ pl f point m batch',
    (∀ j, (∀ i < 2 ^ (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n,
        (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).residual
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).lane j)
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).columns S.wVars
            (S.table f m)
            (S.weights (CompactView.at pl (S.opening f) (S.shown f m) point batch'))) i = 0) ∧
      ∀ i < 2 ^ (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n,
        (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).residual
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).ccs j)
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).columns S.wVars
            (S.table f m)
            (S.weights (CompactView.at pl (S.opening f) (S.shown f m) point batch'))) i = 0) →
    (∃ at' : List E, ∃ msg : S.Named,
      at'.length = (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n ∧
      ∀ c e, cubeSum S.wVars (fun x => S.table f m x *
          S.forms (CompactView.at pl (S.opening f) (S.shown f m) point batch') at' c e x) =
        S.named (CompactView.at pl (S.opening f) (S.shown f m) point batch') msg c e) →
    LaneChecked (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      PathsOpenAt σ pl (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      JointAcceptedAt S.generator pl
        (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E)

omit [DecidableEq K] in
/-- **What an accepted argument shows of the two tables at the positions `pl`, on a function
`σ` on which the register binds**, on a path that avoids the bad sets: the lanes' checks, the
paths on `σ`, the check on each accumulator's two tables, and each bundled claim. -/
theorem argument_avoids_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (binds : S.BindsOn σ) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (S.argument pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt σ pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) := by
  intro ζ ζgood
  have ends : ∀ at' : List E, at'.length = (S.batch (S.view pl f point m batch)).n →
      (S.toCompact.side (S.transcript f point m batch) ζ).truth
          (at'.take (S.toCompact.side (S.transcript f point m batch) ζ).rounds) =
        S.finish (S.view pl f point m batch) ζ at' fun c e =>
          cubeSum S.wVars fun x =>
            S.table f m x * S.forms (S.view pl f point m batch) at' c e x := by
    intro at' full
    unfold finish DirectCloseCompact.side
    dsimp only
    congr 1
    funext kind
    have ended := S.bundle_end pl f point m batch kind at' full
    have accs : (S.view pl f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
        (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
    rw [accs]
    change (match (S.opening f).first kind with
      | none => fun _ => (0 : K)
      | some _ => S.bundleTruth (S.transcript f point m batch) kind) _ = _
    rcases h : (S.opening f).first kind with _ | a
    · rfl
    · exact ended (by rw [h]; rfl)
  refine (sharedGame_avoids (S.degrees _) (S.fits _)
    (S.toCompact.side_truth (S.transcript f point m batch) ζ) (S.rounds _) S.two
    (S.forms_lanes _) ends).mono fun ok shown accept => ?_
  obtain ⟨rows, sideTrue, named⟩ := shown accept
  obtain ⟨lanes, paths, joint⟩ := binds pl f point m batch rows named
  refine ⟨lanes, paths, joint, fun kind a w c h => ?_⟩
  have each := S.toCompact.claimed_of_mix (S.transcript f point m batch) ζgood sideTrue kind
  unfold claimedOf DirectCloseCompact.truthOf at each
  rw [h] at each
  rw [← S.bundle_start _ kind a w c h]
  exact each.symm

omit [DecidableEq K] in
/-- **What an accepted argument shows of the two tables at the positions `pl`**, on a path that
avoids the bad sets: the lanes' checks, the paths, the check on each accumulator's two tables,
and each bundled claim. -/
theorem argument_avoids (S : R.DirectCloseCoin Ds Shown O E) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (S.argument pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt O pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) :=
  S.argument_avoids_on S.binds pl f point m batch

omit [DecidableEq K] in
/-- Each draw of the argument has density at most `ε`. -/
theorem argument_densityLe {ε : ℝ} (fits : S.Fits ε)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (S.argument pl f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact sharedGame_densityLe (S.degrees _) (S.fits _) S.positive
      (S.toCompact.side_truth (S.transcript f point m batch) ζ) (fits.shared _) fits.main

/-- **The same on a function `σ` on which the register binds**: on each path of the game that
avoids the bad sets, an accepted transcript has `DirectCloseRelaxed` on `σ` at the drawn
elements and is spot-checked against the declared word. The game is the setup's, which does
not read the function. -/
theorem game_avoids_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (binds : S.BindsOn σ) :
    S.game.Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T := by
  classical
  rintro (_ | f)
  · intro T h
    cases h
  intro x spot_good point point_good
  rintro (_ | m)
  · intro T h
    cases h
  intro batch batch_good
  dsimp only
  rw [avoids_bind]
  refine (S.argument_avoids_on binds (R.placesAt Ds x.lists) f point m batch).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, joint, bundled⟩ := shown accepted
  refine ⟨directCloseRelaxed_of_checks (g := S.generator) lanes paths bundled
    fun kind a w c h => ?_, fun kind a w c h far => ?_⟩
  · by_contra false_claim
    have consistent : w ≠ sysMessage S.generator c →
        point ∉ consistencyHolds S.generator w c := fun differs inside => by
      apply point_good
      have member : point ∈ kindPointExceptions S.generator (S.opening f) kind :=
        mem_filter.mpr ⟨mem_univ _, a, w, c, h, differs, inside⟩
      cases kind
      · exact mem_union_left _ member
      · exact mem_union_right _ member
    apply batch_good
    have member : batch ∈ kindBatchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f)
        point (S.body f m) kind :=
      mem_filter.mpr ⟨mem_univ _, a, w, c, h, false_claim, consistent, joint kind a w c h⟩
    cases kind
    · exact mem_union_left _ member
    · exact mem_union_right _ member
  · by_contra agree
    push Not at agree
    apply spot_good
    have member : x.of kind ∈ S.kindSpotExceptions f kind := by
      unfold kindSpotExceptions
      rw [show (S.opening f).first kind = some (a, w, c) from h]
      exact mem_filter.mpr ⟨mem_univ _, far, agree⟩
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    cases kind
    · exact Or.inl member
    · exact Or.inr member

/-- **On each path of the game that avoids the bad sets, an accepted transcript has the relaxed
predicate at the drawn elements and is spot-checked against the declared word.** The clear
claim of its two tables has `DirectCloseRelaxed` on `O`, and each accumulator's message whose
codeword is far from the declared word differs from it at a drawn position. -/
theorem game_avoids (S : R.DirectCloseCoin Ds Shown O E) :
    S.game.Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T :=
  S.game_avoids_on S.binds

/-- A kind's bad draws of positions have density at most the kind's `spotShare`. -/
theorem kindSpotExceptions_density (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) (f : S.First)
    (kind : CircuitKind) :
    ((S.kindSpotExceptions f kind).card : ℝ) /
        Fintype.card (Fin (Ds kind).queries → ZMod q) ≤
      (R.steps kind).spotShare (Ds kind) := by
  unfold kindSpotExceptions
  rcases (S.opening f).first kind with _ | a
  · rw [card_empty, Nat.cast_zero, zero_div]
    unfold spotShare
    positivity
  · exact coinBad_density_le (hval kind) (hlt kind) _ _

/-- **The positions' draw has density at most the two kinds' `spotShare`**, for values that are
distinct and below `q`. It is a count for the declared words. -/
theorem spotExceptions_density (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) (f : S.First) :
    ((S.spotExceptions f).card : ℝ) / Fintype.card (SpotCoins Ds) ≤
      (R.steps .light).spotShare (Ds .light) + (R.steps .refresh).spotShare (Ds .refresh) := by
  classical
  have light := S.kindSpotExceptions_density hval hlt f .light
  have refresh := S.kindSpotExceptions_density hval hlt f .refresh
  have hl : (0 : ℝ) < Fintype.card (Fin (Ds .light).queries → ZMod q) := by
    exact_mod_cast Fintype.card_pos
  have hr : (0 : ℝ) < Fintype.card (Fin (Ds .refresh).queries → ZMod q) := by
    exact_mod_cast Fintype.card_pos
  have split : S.spotExceptions f ⊆
      (S.kindSpotExceptions f .light ×ˢ univ) ∪ (univ ×ˢ S.kindSpotExceptions f .refresh) := by
    intro x hx
    rcases (mem_filter.mp hx).2 with inside | inside
    · exact mem_union_left _ (mem_product.mpr ⟨inside, mem_univ _⟩)
    · exact mem_union_right _ (mem_product.mpr ⟨mem_univ _, inside⟩)
  have card : ((S.spotExceptions f).card : ℝ) ≤
      (S.kindSpotExceptions f .light).card * Fintype.card (Fin (Ds .refresh).queries → ZMod q) +
        Fintype.card (Fin (Ds .light).queries → ZMod q) *
          (S.kindSpotExceptions f .refresh).card := by
    have := (card_le_card split).trans (card_union_le _ _)
    rw [card_product, card_product, card_univ, card_univ] at this
    exact_mod_cast this
  rw [Fintype.card_prod, Nat.cast_mul, div_le_iff₀ (mul_pos hl hr)]
  rw [div_le_iff₀ hl] at light
  rw [div_le_iff₀ hr] at refresh
  nlinarith [mul_le_mul_of_nonneg_right light hr.le, mul_le_mul_of_nonneg_left refresh hl.le]

/-- **Each draw of the game has density at most `ε`**, for values that are distinct and below
`q`. -/
theorem game_densityLe {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) : S.game.DensityLe ε := by
  rintro (_ | f)
  · trivial
  refine ⟨(S.spotExceptions_density hval hlt f).trans fits.spot, fun x => ?_⟩
  refine ⟨(pointExceptions_density S.generator (S.opening f)).trans fits.point, fun point => ?_⟩
  rintro (_ | m)
  · trivial
  refine ⟨(batchExceptionsAt_density _ (S.opening f) point (S.body f m) S.evaluates).trans
    fits.batch, fun batch => ?_⟩
  exact densityLe_bind (S.argument_densityLe fits _ f point m batch)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **Knowledge of the game with drawn positions, with ideal openings.** In the
state-restoration experiment with `Q` queries, the verifier accepts a transcript that does not
have the relaxed predicate at its drawn elements, or is not spot-checked against the declared
word, with probability at most `Q · ε`. Each restoration at the node of the positions draws
them again, so the positions' size is among the `Q · ε`. -/
theorem sound (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  restore_sound S.game st (fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ε
    S.game_avoids (S.game_densityLe fits hval hlt) fits.nonneg Q

/-- **The verifier accepts a transcript whose clear claim fails**: a result of the game's
experiment with an accepted transcript that has the property `Fails`. -/
def AcceptsFailing (Fails : R.CoinTranscript Ds E → Prop)
    (res : Option (Option (R.CoinTranscript Ds E))) : Prop :=
  ∃ T, res = some (some T) ∧ Fails T

/-- **A transcript with the relaxed predicate that is spot-checked fails**: as
`AcceptsFailing`, with what the game shows of the transcript on `O`. -/
def RelaxedFailing (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (Fails : R.CoinTranscript Ds E → Prop)
    (res : Option (Option (R.CoinTranscript Ds E))) : Prop :=
  ∃ T, res = some (some T) ∧
    (R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ∧ Fails T

/-- **Knowledge with Akita's openings.** Under DR-028's opening knowledge for this game and the
event that an accepted transcript lacks what the game shows, with the error `εAkita`, each
prover with Akita's openings has that event with probability at most `Q · ε + εAkita`. -/
theorem real_sound (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound fits hval hlt st Q) real

/-- **Composition with ideal openings.** For every property `Fails` of a transcript, the
verifier accepts a failing transcript with probability at most `Q · ε` more than the
probability that a failing transcript has the relaxed predicate and is spot-checked. -/
theorem composed (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (Fails : R.CoinTranscript Ds E → Prop)
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (AcceptsFailing Fails) ≤
      Q * ε + prob st (restore S.game Q []) (RelaxedFailing O Fails) := by
  classical
  refine (prob_mono st _ (E' := fun res =>
    (¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ∨
      RelaxedFailing O Fails res) fun res ⟨T, hres, fails⟩ => ?_).trans
    ((prob_or_le st _ _ _).trans (add_le_add_left (S.sound fits hval hlt st Q) _))
  by_cases shown : R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T
  · exact Or.inr ⟨T, hres, shown, fails⟩
  · exact Or.inl fun all => shown (all _ hres T rfl)

/-- **Composition with Akita's openings.** With a bound `δ` on the probability that a failing
transcript of the game has the relaxed predicate and is spot-checked, each prover with Akita's
openings makes the verifier accept a failing transcript with probability at most
`Q · ε + δ + εAkita`. -/
theorem composed_real (S : R.DirectCloseCoin Ds Shown O E) {ε δ : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (Fails : R.CoinTranscript Ds E → Prop) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ)
    (εAkita : ℝ) (akita : OpeningKnowledge S.game winsOf (AcceptsFailing Fails) Q εAkita)
    (relaxed : ∀ st, prob st (restore S.game Q []) (RelaxedFailing O Fails) ≤ δ)
    (real : Real) : winsOf real ≤ Q * ε + δ + εAkita :=
  OpeningKnowledge.transfer akita
    (fun st => (S.composed fits hval hlt Fails st Q).trans (add_le_add_right (relaxed st) _)) real

/-- **Completeness at the level of the claims.** For a clear claim with the relaxed predicate at
the drawn elements, coefficients of which each accumulator's message is the systematic message,
messages that hold the honest two tables at the drawn positions, and a first message that
declares each accumulator's codeword: the transcript holds the claim, has the parts that the
argument shows, and no challenge of the game before the sum-check is bad. -/
theorem honest_complete {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    {x : SpotCoins Ds} (relaxed : R.DirectCloseRelaxed Ds O x.lists ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestCoinBody p (R.placesAt Ds x.lists))
    (declared : ∀ kind a W, p.close.acc kind = some (a, W) →
      S.word f kind = (R.steps kind).step.code.encode W.msg)
    (point : Fin ℓz → E) (batch : E) :
    (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt O (R.placesAt Ds x.lists) (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) ∧
        JointClaimedAt S.generator (R.placesAt Ds x.lists) (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator (R.placesAt Ds x.lists) (S.transcript f point m batch)) ∧
      S.spotExceptions f = ∅ ∧
      pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point (S.body f m) = ∅ ∧
      S.toCompact.mixBad (S.transcript f point m batch) = ∅ := by
  classical
  have same : S.transcript f point m batch =
      honestAt p coeffs (R.placesAt Ds x.lists) steps z0 zn point batch := by
    unfold transcript honestAt
    rw [first, main]
  have parts := honest_checks_at (E := E) S.evaluates relaxed systematic point batch
  rw [← same] at parts
  have claimed := parts.2.2.2.1
  have held : (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ := by
    rw [same]
    exact honestAt_claim p coeffs _ steps z0 zn point batch
  have kinds : ∀ kind, S.kindSpotExceptions f kind = ∅ := fun kind => by
    unfold kindSpotExceptions
    rw [first]
    change (match (p.close.acc kind).map fun aW => (aW.1, aW.2.msg, coeffs kind) with
      | none => ∅
      | some a => (R.steps kind).coinBad (Ds kind) (S.word f kind)
          ((R.steps kind).step.code.encode a.2.1)) = ∅
    rcases hacc : p.close.acc kind with _ | ⟨a, W⟩
    · rfl
    · change (R.steps kind).coinBad (Ds kind) (S.word f kind)
        ((R.steps kind).step.code.encode W.msg) = ∅
      rw [declared kind a W hacc]
      refine filter_false_of_mem fun candidate _ ⟨far, _⟩ => ?_
      rw [hammingDist_self] at far
      exact absurd far (Nat.not_lt_zero _)
  refine ⟨held, parts, ?_, ?_, ?_, ?_⟩
  · refine filter_false_of_mem fun candidate _ inside => ?_
    rw [kinds, kinds] at inside
    rcases inside with inside | inside <;> exact notMem_empty _ inside
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, differs, _⟩ => differs ?_
      exact (claimed _ a w c h).1
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
    · refine filter_false_of_mem fun candidate _ ⟨a, w, c, h, false_claim, _⟩ => false_claim ?_
      exact claimed _ a w c h
  · have zero : (fun j : Fin (S.toCompact.coords + S.toCompact.coords) =>
        S.toCompact.coord (S.toCompact.slot j).2
        (claimedOf (S.transcript f point m batch) (S.toCompact.slot j).1 -
          S.toCompact.truthOf (S.transcript f point m batch) (S.toCompact.slot j).1 [])) =
        fun _ => 0 := by
      funext j
      have none : claimedOf (S.transcript f point m batch) (S.toCompact.slot j).1 -
          S.toCompact.truthOf (S.transcript f point m batch) (S.toCompact.slot j).1 [] = 0 := by
        unfold claimedOf DirectCloseCompact.truthOf
        rcases h : (S.transcript f point m batch).opening.first (S.toCompact.slot j).1 with
          _ | ⟨a, w, c⟩
        · simp
        · dsimp only
          rw [S.toCompact.bundle_start _ _ a w c h, parts.2.2.1 _ a w c h, sub_self]
      rw [none, map_zero]
    have poly : Lib.coeffPoly
        (fun _ : Fin (S.toCompact.coords + S.toCompact.coords) => (0 : E)) = 0 := by
      simp [Lib.coeffPoly]
    change zeros (Lib.coeffPoly _) = ∅
    rw [zero, poly, zeros, ite_eq_left rfl]

/-- **With no hash accumulator no challenge before the sum-check has a bad value**: the
positions' draw, the consistency point, the batching challenge and the mixing challenge. -/
theorem bad_of_no_accumulator (f : S.First) (absent : ∀ kind, (S.opening f).first kind = none)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (point : Fin ℓz → E) (m : S.Main)
    (batch : E) :
    S.spotExceptions f = ∅ ∧
      pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptionsAt S.generator pl (S.opening f) point (S.body f m) = ∅ ∧
      S.toCompact.mixBad (S.transcript f point m batch) = ∅ := by
  classical
  have kinds : ∀ kind, S.kindSpotExceptions f kind = ∅ := fun kind => by
    unfold kindSpotExceptions
    rw [absent]
  refine ⟨?_, ?_, ?_, (S.toCompact.bad_of_no_accumulator f absent point m batch 0).2.2.1⟩
  · refine filter_false_of_mem fun candidate _ inside => ?_
    rw [kinds, kinds] at inside
    rcases inside with inside | inside <;> exact notMem_empty _ inside
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
      exact filter_false_of_mem fun candidate _ ⟨a, w, c, h, _⟩ => by
        rw [absent] at h
        cases h
  · refine union_eq_empty.mpr ⟨?_, ?_⟩ <;>
      exact filter_false_of_mem fun candidate _ ⟨a, w, c, h, _⟩ => by
        rw [absent] at h
        cases h

omit [DecidableEq K] in
/-- **The draws fit when the positions' size is at most `ε` and every other size is at most
`bound`** with `bound / |E| ≤ ε`. -/
theorem Fits.of_sizes {bound : ℕ} {ε : ℝ} (size : (bound : ℝ) / Fintype.card E ≤ ε)
    (spot : (R.steps .light).spotShare (Ds .light) +
      (R.steps .refresh).spotShare (Ds .refresh) ≤ ε)
    (point : 2 * ℓz ≤ bound)
    (batch : (Ds .light).queries + (Ds .refresh).queries + 2 ≤ bound)
    (mix : S.coords + S.coords ≤ bound)
    (shared : ∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ bound)
    (main : S.lanes + S.values + 2 ≤ bound) : S.Fits ε := by
  have under {x : ℕ} (le : x ≤ bound) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) (Nat.cast_nonneg _)).trans size
  exact ⟨le_trans (by positivity) size, spot, under point, under batch, under mix,
    fun V => under (shared V), under main⟩

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
