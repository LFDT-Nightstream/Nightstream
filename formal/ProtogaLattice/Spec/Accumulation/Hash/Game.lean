import ProtogaLattice.Spec.Accumulation.Hash.Verifier
import ProtogaLattice.Spec.Accumulation.Hash.PartialFold
import ProtogaLattice.Spec.Accumulation.Hash.ClaimGap
import ProtogaLattice.Proofs.Compression.Game.SumCheck

/-!
# One step of hash-based accumulation as a public-coin game

Paper: ePrint 2025/753, Construction 9.4 run on the claims of Construction 10.4, with the
knowledge states of Lemmas 5.11, 6.6, 7.3 and 8.4 read as bad sets of the draws. The game is in
the frame of `Spec.Compression.Game.Game`: a draw names its bad set from the earlier messages and
challenges. Definitions only. `Proofs.Accumulation.Hash.Game` bounds each bad set and shows that
the honest prover of `accumulate` wins.

The words are named in the clear: the prover's first message is the `StepInput`, and the new word
is a later message. A verifier that reads the words through a commitment is a later unit.

## The order of the game (`stepGame`)

1. `recv` the `StepInput`: public inputs, fresh words, old claims, old words.
2. `recv` the fresh targets `µ_i`. For each fresh instance, in order, `draw` `τ_i`, one
   coordinate per draw (`drawPoints`).
3. `draw` `τ`, one coordinate per draw (`drawPoint`), then `draw` `ω`.
4. `λ` rounds of the first sum-check (`firstRounds`): `recv` the round's coefficients, check the
   two halves against the running claim, `draw` one coordinate of `γ`.
5. `recv` the new word with `ν₀` and `η`. Check the first sum-check's last claim.
6. `draw` the `t` shift queries in one draw. Then `draw` `ξ`, one coordinate per draw.
7. `ν` rounds of the second sum-check (`Compression.Game.sumcheck` at degree `2`), `recv` `µ`,
   check the last claim, and end in the `Outcome`.

A failed check ends the game in `none`. A vector of field challenges is drawn from coordinate `0`
up, and its point is `Fin.cons` of the first draw and the rest.

## The bad sets

A bad set reads the words through their candidates. `Near C e f w` says that the codewords of the
messages `w` agree with the words `f` on one set that misses at most `e` positions, and
`candidate C e f` is such a family of messages if there is one, and the zero messages if not.
`nearest C e f` is the candidate of one word. Within unique decoding the candidate is the only
such family (`Proofs.Accumulation.Hash.Game`, `candidate_eq`).

* A coordinate of a zerocheck point (`collapseSet T`): the challenges `c` at which a table `T`
  that is not zero folds to the zero table. The table of `τ_i` is the fresh instance's rows
  `p̂_b(x_i, w_i)` at the candidate `w_i` of its word (Lemma 5.11). The table of `τ` is `claimGap`,
  the two gaps of each claim at the candidate of the `2^λ` words (`codeWitnesses`), and `ω`'s
  bad set is `pairBad` of its fold (Lemma 6.6's zerocheck round). The table of `ξ` is the gap of
  each evaluation claim at the candidate of the new word (Lemma 8.4).
* A round of the first sum-check (`firstBad`): the challenges at which the prover's round function
  has the value of the true one of the candidate of the current words, when the two differ
  (Claim 6.7), and the challenges at which a pair of the current words has the event of
  Definition 3.15 (Claim 6.8). The game carries the current `Level`: the words and the public
  families folded by the challenges so far, the coordinates of `τ` that are left, and the product
  of the factors `eq(τ_j, γ_j)` so far.
* The shift queries (`shiftBad`): every query lands where the candidate of the new word agrees
  with the fold of the words, when the two differ at more than `e` positions (Lemma 7.3).
* A round of the second sum-check: the zeros of the prover's round polynomial minus the true one
  of the candidate of the new word (Lemma 8.4), as `Compression.Game.sumcheck` has them.

`GoodAt` is the invariant that a round of the first sum-check carries back one level.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ r n : ℕ}

section Candidates

/-- The codewords of the messages `w` agree with the words `f` on one set that misses at most `e`
positions: the family of codewords is within `e` of the family of words, as columns. -/
def Near (C : LinearCode K k ν) (e : ℕ) {I : Type*} (f : I → (Fin ν → Bool) → K)
    (w : I → Fin k → K) : Prop :=
  ∃ T : Finset (Fin ν → Bool), #Tᶜ ≤ e ∧ ∀ i, ∀ x ∈ T, C.encode (w i) x = f i x

open Classical in
/-- Messages whose codewords are `Near` the words `f`, if there are any, and the zero messages if
not. -/
noncomputable def candidate (C : LinearCode K k ν) (e : ℕ) {I : Type*}
    (f : I → (Fin ν → Bool) → K) : I → Fin k → K :=
  if h : ∃ w, Near C e f w then h.choose else 0

/-- The `candidate` of one word. -/
noncomputable def nearest (C : LinearCode K k ν) (e : ℕ) (f : (Fin ν → Bool) → K) : Fin k → K :=
  candidate C e (fun _ : Unit => f) ()

end Candidates

section Points

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]

/-- The bad set of the draw of one coordinate of a zerocheck point: the challenges at which the
table `T`, not zero, folds to the zero table. It is empty for the zero table. -/
noncomputable def collapseSet (T : (Fin (n + 1) → Bool) → V) : Finset K :=
  if T = 0 then ∅ else univ.filter fun c => foldHead c T = 0

/-- Draw a point of `K^n` one coordinate at a time, from coordinate `0` up, against the table `T`.
The bad set of a draw is `collapseSet` of the table folded by the earlier draws. -/
noncomputable def drawPoint {α : Type} :
    (n : ℕ) → ((Fin n → Bool) → V) → ((Fin n → K) → Game α) → Game α
  | 0, _, next => next Fin.elim0
  | n + 1, T, next =>
      .draw K (collapseSet T) fun c => drawPoint n (foldHead c T) fun γ => next (Fin.cons c γ)

/-- Draw `l` points of `K^n` in order, point `j` against the table `T j`. -/
noncomputable def drawPoints {α : Type} :
    (l : ℕ) → (Fin l → (Fin n → Bool) → V) → ((Fin l → Fin n → K) → Game α) → Game α
  | 0, _, next => next Fin.elim0
  | l + 1, T, next =>
      drawPoint n (T 0) fun τ => drawPoints l (Fin.tail T) fun τs => next (Fin.cons τ τs)

/-- The bad set of the draw of `ω`: the challenges at which `a + ω b` is zero, for a pair
`(a, b)` that is not zero. -/
noncomputable def pairBad (p : K × K) : Finset K :=
  if p = 0 then ∅ else univ.filter fun ω => p.1 + ω * p.2 = 0

end Points

section First

/-- The state of the first sum-check with `r` rounds left: the words, the evaluation points and
the two parts of the circuit evaluation points, each folded by the challenges so far; the
coordinates of `τ` that are left; `ω`; and the product of the factors `eq(τ_j, γ_j)` so far. -/
structure Level (K : Type) (m κ ν r : ℕ) where
  words : (Fin r → Bool) → (Fin ν → Bool) → K
  points : (Fin r → Bool) → Fin ν → K
  circuitτ : (Fin r → Bool) → Fin m → K
  circuitX : (Fin r → Bool) → Fin κ → K
  τ : Fin r → K
  ω : K
  factor : K

/-- The level before the first round: the claims' points, the words, and the factor `1`. -/
def Level.start (cs : (Fin lam → Bool) → Claim K m κ ν)
    (fs : (Fin lam → Bool) → (Fin ν → Bool) → K) (τ : Fin lam → K) (ω : K) : Level K m κ ν lam :=
  ⟨fs, fun i => (cs i).α, fun i => (cs i).τ, fun i => (cs i).x, τ, ω, 1⟩

/-- The level after the challenge `c`: each family with its first coordinate folded by `c`
(`foldHead`), the tail of `τ`, and the factor times `eq(τ₀, c)`. -/
def Level.fold (c : K) (L : Level K m κ ν (r + 1)) : Level K m κ ν r :=
  ⟨foldHead c L.words, foldHead c L.points, foldHead c L.circuitτ, foldHead c L.circuitX,
    Fin.tail L.τ, L.ω, L.factor * (L.τ 0 * c + (1 - L.τ 0) * (1 - c))⟩

/-- The true claim of the level for the messages `w` (the `Sum_j[u]` of ePrint 2025/753, proof of
Lemma 6.6, at the codewords `u` of `w`): the factor times the sum of the level's summand over the
cube. -/
noncomputable def Level.sum (S : EquationSystem F m κ k) [Algebra F K] (C : LinearCode K k ν)
    (L : Level K m κ ν r) (w : (Fin r → Bool) → Fin k → K) : K :=
  L.factor * ∑ i, levelSummand S L.ω (fun i => C.encode (w i)) w L.points L.circuitτ L.circuitX
    L.τ (cube i)

/-- The true round function of the level for the messages `w`: the factor times the summand with
its first coordinate at `c`, summed over the others. -/
noncomputable def Level.round (S : EquationSystem F m κ k) [Algebra F K] (C : LinearCode K k ν)
    (L : Level K m κ ν (r + 1)) (w : (Fin (r + 1) → Bool) → Fin k → K) (c : K) : K :=
  L.factor * headRound (levelSummand S L.ω (fun i => C.encode (w i)) w L.points L.circuitτ
    L.circuitX L.τ) c

variable [Algebra F K] [Fintype K] [DecidableEq K]

open Classical in
/-- The bad set of the draw of a round of the first sum-check at the level `L` after the message
`msg`: the challenges at which the message has the value of the true round function of the
candidate of the level's words, when the two differ (ePrint 2025/753, Claim 6.7), and the
challenges at which a pair of the level's words has the event of Definition 3.15 (Claim 6.8). -/
noncomputable def firstBad (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (L : Level K m κ ν (r + 1)) (msg : Fin (P.roundDegree + 1) → K) : Finset K :=
  agreeSet (fun c => (coeffPoly msg).eval c)
      (L.round P.system P.code (candidate P.code P.radius L.words)) ∪
    univ.filter fun c => ∃ i,
      AgreementFails (Set.range P.code.encode) (headPair L.words i) P.radius (pairGen c)

/-- The rounds of the first sum-check from the level `L` and the running claim `claim`. A round
receives the coefficients of a polynomial of degree at most `P.roundDegree`, ends in `none` unless
its values at `0` and `1` add to the claim, and draws one coordinate of `γ` with the bad set
`firstBad`. After the last round the game goes on with `γ` and the last claim. -/
noncomputable def firstRounds {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    (r : ℕ) → Level K m κ ν r → K → ((Fin r → K) → K → Game (Option β)) → Game (Option β)
  | 0, _, claim, next => next Fin.elim0 claim
  | r + 1, L, claim, next =>
      .recv (Fin (P.roundDegree + 1) → K) fun msg =>
        if (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim then
          .draw K (firstBad P L msg) fun c =>
            firstRounds P r (L.fold c) ((coeffPoly msg).eval c) fun γ final =>
              next (Fin.cons c γ) final
        else .pure none

/-- The invariant of a level of the first sum-check, for a set `S₀` of positions: the codewords
of the messages `w` agree with the level's words on `S₀`, and the running claim is the level's
true claim for `w`. A challenge outside `firstBad` carries it from the folded level back to the
level. -/
def GoodAt (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (S₀ : Finset (Fin ν → Bool))
    (L : Level K m κ ν r) (claim : K) (w : (Fin r → Bool) → Fin k → K) : Prop :=
  (∀ i, ∀ x ∈ S₀, P.code.encode (w i) x = L.words i x) ∧ claim = L.sum P.system P.code w

end First

section Step

variable [Algebra F K] [Fintype K] [DecidableEq K]

/-- The messages `w` with their codewords, as the witnesses that `claimGap` reads. -/
def codeWitnesses (C : LinearCode K k ν) {I : Type*} (w : I → Fin k → K) (i : I) :
    AccWitness K k ν :=
  ⟨C.encode (w i), w i⟩

/-- The bad set of the draw of the `t` shift queries: `u` and `g` have the same symbol at every
query, when they differ at more than `e` positions. It is empty when they differ at no more. -/
def shiftBad (e t : ℕ) (u g : (Fin ν → Bool) → K) : Finset (Fin t → Fin ν → Bool) :=
  if e < hammingDist u g then univ.filter fun xs => ∀ j, u (xs j) = g (xs j) else ∅

instance : Nonempty (Claim K m κ ν) := ⟨⟨0, 0, 0, 0, 0⟩⟩

instance : Nonempty (StepInput F K m κ ν l₁ l₂) :=
  ⟨⟨fun _ => 0, fun _ => 0, fun _ => ⟨0, 0, 0, 0, 0⟩, fun _ => 0⟩⟩

/-- After the second sum-check: `recv` `µ`, check the last claim against `µ eq⋆(α)`, and end in
the outcome that `finish α µ` builds. -/
noncomputable def afterSecond {β : Type} (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (finish : (Fin ν → K) → K → β) : Option (List K × K) → Game (Option β)
  | none => .pure none
  | some (point, final) =>
      .recv K fun μ =>
        if final = μ * eqStar ξ ζs (listPoint point) then
          .pure (some (finish (listPoint point) μ))
        else .pure none

/-- After the first sum-check ends at `γ` with the last claim `final`: steps 5 to 7 of the game. -/
noncomputable def afterFirst (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (τ : Fin lam → K) (ω : K) (γ : Fin lam → K) (final : K) :
    Game (Option (Outcome F K m κ ν lam l₁ l₂ t ρ)) :=
  .recv (((Fin ν → Bool) → K) × K × K) fun sent =>
    if final = eqVal τ γ * (sent.2.1 + ω * sent.2.2) then
      .draw (Fin t → Fin ν → Bool)
        (shiftBad P.radius t (P.code.encode (nearest P.code P.radius sent.1))
          (mlFold γ (I.words (lam := lam)))) fun shift =>
        drawPoint ρ
          (fun i => mleVal (P.code.encode (nearest P.code P.radius sent.1))
              (stepPoints P.points (I.claims P.system μs τs) γ shift i) -
            evalValues P.points sent.2.1 (fun j => mlFold γ fun i => I.words i (shift j)) i)
          fun ξ =>
            bind
              (sumcheck 2
                (secondRound ξ (stepPoints P.points (I.claims P.system μs τs) γ shift)
                  (P.code.encode (nearest P.code P.radius sent.1)))
                ν []
                (secondTarget ξ
                  (evalValues P.points sent.2.1 fun j => mlFold γ fun i => I.words i (shift j))))
              (afterSecond ξ (stepPoints P.points (I.claims P.system μs τs) γ shift)
                fun α μ => ⟨I, μs, τs, ⟨τ, ω, γ, shift, ξ, α⟩, sent.1, sent.2.2, μ⟩)
    else .pure none

/-- After the fresh zerocheck randomness `τs`: steps 3 and 4 of the game, then `afterFirst`. -/
noncomputable def afterFresh (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K) :
    Game (Option (Outcome F K m κ ν lam l₁ l₂ t ρ)) :=
  drawPoint lam
    (claimGap P.system (I.claims P.system μs τs)
      (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam))))) fun τ =>
    .draw K
      (pairBad (mlFold τ (claimGap P.system (I.claims P.system μs τs)
        (codeWitnesses P.code (candidate P.code P.radius (I.words (lam := lam))))))) fun ω =>
      firstRounds P lam (Level.start (I.claims P.system μs τs) I.words τ ω)
        (firstTarget τ ω (I.claims P.system μs τs)) (afterFirst P I μs τs τ ω)

/-- **One accumulation step as a public-coin game** (ePrint 2025/753, Construction 9.4 on the
claims of Construction 10.4). It ends in `none` when a check fails, and otherwise in the
`Outcome` of the run. -/
noncomputable def stepGame (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    Game (Option (Outcome F K m κ ν lam l₁ l₂ t ρ)) :=
  .recv (StepInput F K m κ ν l₁ l₂) fun I =>
    .recv (Fin l₁ → K) fun μs =>
      drawPoints l₁
        (fun j => P.system.rowVal (liftWord K (I.xs j))
          (nearest P.code P.radius (liftWord K (I.fresh j))))
        (afterFresh P I μs)

end Step

end ProtogaLattice.Protocols.HashAccumulation
