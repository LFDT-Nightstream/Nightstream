import ProtogaLattice.Spec.Accumulation.Hash.Game
import ProtogaLattice.Spec.Accumulation.Hash.Code
import ProtogaLattice.Spec.Transcript.Code.Interleave
import ProtogaLattice.Proofs.Transcript.Code.BaseWord

/-!
# The extractor of one step of hash-based accumulation

Paper: ePrint 2025/753, Construction 9.5 (the extractor of the combined reduction) with
Lemma 5.11's decoding of the fresh instances and Appendix D's base field. Specification only.
`Proofs.Accumulation.Hash.Sound.Bound` proves that `stepGame` avoids the failure of this
extractor.

The code of the step is the extension to `K` of a linear code `C₀` over `F`, read on the cube.

* `StepInput.rows` lists the `ℓ₁ + ℓ₂` words of the step without the padding: the fresh words
  lifted to `K`, then the old words.
* `basePart coords` is an `F`-linear map `K → F` that is the identity on `F`: the first
  coordinate at which `coords 1` is not zero, divided by that coordinate of `1`. A message of the
  extension code that is a lifted message over `F` has that message as its `basePart`.
* `coordDec C₀ coords` decodes a word over `K` one coordinate at a time with the decoder of
  `C₀`. It is a left inverse of the extension code's encoder.
* `cubeCorrector ec` reads an erasure corrector of words on `2^ν` positions as one of words on
  the cube.
* `stepExtract C₀ coords ec o u'` is Construction 9.5 on the outcome `o` and the new accumulator's
  codeword `u'`: let `S` be the positions where `u'` has the symbol of the fold by `γ` of the
  step's words; erasure-correct every row on `S` (`correctRows`); decode each corrected row. A
  fresh row gives a witness over `F` (Lemma 5.11) and an old row gives the old accumulator's word
  and message. It is `none` when a correction fails. The erasure corrector `ec` is a parameter
  and is the only part of the definition that may be a classical choice.
* `Extracts P C₀ coords ec o` is what knowledge soundness asks of an outcome: for every codeword within
  the radius of the new word of which the new claim holds, the extractor returns fresh witnesses
  that satisfy the system with the public inputs, with codewords within the radius of the fresh
  words, and old accumulator witnesses of which the old claims hold, with words within the
  radius of the old words.
* `Level.last` is the last claim of the first sum-check that is true for a message `w` at the
  challenges `γ`.
* `Reaches g a` says that some play of the game `g` ends in `a`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression

section Play

/-- Some play of the game, a choice of every message and every challenge, ends in `a`. -/
def Reaches {α : Type} : Game α → α → Prop
  | .pure a, b => a = b
  | @Game.draw _ C _ _ _ next, b => ∃ c : C, Reaches (next c) b
  | @Game.recv _ M _ next, b => ∃ m : M, Reaches (next m) b

end Play

section Corrector

/-- An erasure corrector of words on `2^ν` positions, read on the cube. -/
def cubeCorrector {A : Type*} {ν : ℕ}
    (ec : (Fin (2 ^ ν) → Option A) → Option (Fin (2 ^ ν) → A)) (f : (Fin ν → Bool) → Option A) :
    Option ((Fin ν → Bool) → A) :=
  (ec ((cubeWord ν).symm f)).map (cubeWord ν)

end Corrector

variable {F K : Type} [Field F] [Field K] [Algebra F K] {m κ k ν lam l₁ l₂ s t ρ r : ℕ}

/-- The `ℓ₁ + ℓ₂` words of the step: the fresh words lifted to `K`, then the old words. -/
def StepInput.rows (I : StepInput F K m κ ν l₁ l₂) : Fin (l₁ + l₂) → (Fin ν → Bool) → K :=
  Fin.append (fun j => liftWord K (I.fresh j)) I.oldWords

/-- The last claim of the first sum-check from the level `L` that is true for the message `w` at
the challenges `γ`: the factors `eq(τ_j, γ_j)` times `Ĝ` of the codeword of `w`, `w` and the
level's public families folded by `γ`. -/
noncomputable def Level.last (S : EquationSystem F m κ k) (C : LinearCode K k ν)
    (L : Level K m κ ν r) (γ : Fin r → K) (w : Fin k → K) : K :=
  L.factor * (eqVal L.τ γ * gVal S L.ω (C.encode w) w (mlFold γ L.points) (mlFold γ L.circuitτ)
    (mlFold γ L.circuitX))

variable [DecidableEq F] {e : ℕ}

/-- The first coordinate at which `coords 1` is not zero. -/
def unitCoord (coords : K ≃ₗ[F] (Fin e → F)) : Option (Fin e) :=
  (List.finRange e).find? fun l => decide (coords 1 l ≠ 0)

/-- An `F`-linear map `K → F` that is the identity on `F` (`basePart_algebraMap`): the coordinate
`unitCoord coords` of `coords`, divided by that coordinate of `1`. -/
def basePart (coords : K ≃ₗ[F] (Fin e → F)) : K →ₗ[F] F :=
  (unitCoord coords).elim 0 fun l =>
    (coords 1 l)⁻¹ • (LinearMap.proj l).comp coords.toLinearMap

/-- The decoder of the extension code of `C₀` in the coordinates `coords`: coordinate `l` of
message element `i` is element `i` of `C₀`'s decoding of coordinate `l` of the word
(`coordDec_extendEnc`). -/
def coordDec {n : ℕ} (C₀ : Code.LinearCode F k n) (coords : K ≃ₗ[F] (Fin e → F))
    (u : Fin n → K) : Fin k → K :=
  fun i => coords.symm fun l => C₀.dec (fun j => coords (u j) l) i

variable [DecidableEq K]

/-- **The extractor of the step** (ePrint 2025/753, Construction 9.5, with Lemma 5.11's decoding
over the base field). On the outcome `o` and a codeword `u'` for the new accumulator: correct
every row of the step's words on the set where `u'` has the symbol of their fold by `γ`, then
decode with `coordDec`. Fresh row `j` gives the witness over `F`, and old row `j` its codeword
and message. The definition makes no classical choice. The corrector `ec` is a parameter. -/
def stepExtract (C₀ : Code.LinearCode F k (2 ^ ν)) (coords : K ≃ₗ[F] (Fin e → F))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (o : Outcome F K m κ ν lam l₁ l₂ t ρ) (u' : (Fin ν → Bool) → K) :
    Option ((Fin l₁ → Fin k → F) × (Fin l₂ → AccWitness K k ν)) :=
  (correctRows ec (restrict
      (univ.filter fun x => u' x = mlFold o.ch.γ (o.input.words (lam := lam)) x)
      fun x => some fun i => o.input.rows i x)).map fun U =>
    (fun j i => basePart coords
        (coordDec C₀ coords ((cubeWord ν).symm fun x => U x (Fin.castAdd l₂ j)) i),
      fun j => ⟨fun x => U x (Fin.natAdd l₁ j),
        coordDec C₀ coords ((cubeWord ν).symm fun x => U x (Fin.natAdd l₁ j))⟩)

/-- **What knowledge soundness asks of an outcome of the step.** For every word `u'` within the
radius of the new word of which the new claim holds, the extractor returns fresh witnesses `ws`
and old accumulator witnesses `oldWs`: each `(x_j, ws_j)` satisfies the system over `F`, the
base codeword of `ws_j` is within the radius of fresh word `j`, and each old claim holds of the
codeword `(oldWs j).word` of `(oldWs j).msg`, which is within the radius of old word `j`.

The hypothesis on the new accumulator and the conclusion on each old one have the same shape, a
codeword within the radius of the word of which the claim holds, so the statement chains across
steps. No word is asked to be a codeword. The fresh witnesses are over `F` because
`StepInput.fresh` is: a codeword of the extension code within the radius of a lifted word over
`F` is the lift of a base codeword (`exists_freshWord_of_hammingDist_lt`). -/
def Extracts (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (C₀ : Code.LinearCode F k (2 ^ ν))
    (coords : K ≃ₗ[F] (Fin e → F))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (o : Outcome F K m κ ν lam l₁ l₂ t ρ) : Prop :=
  ∀ u' : (Fin ν → Bool) → K, (o.newClaim P).Holds P.code P.system u' →
    hammingDist o.newWord u' ≤ P.radius →
    ∃ ws oldWs, stepExtract C₀ coords ec o u' = some (ws, oldWs) ∧
      P.system.FamilySat o.input.xs ws ∧
      (∀ j, hammingDist (cubeWord ν (C₀.enc (ws j))) (o.input.fresh j) ≤ P.radius) ∧
      ∀ j, (o.input.olds j).Holds P.code P.system (oldWs j).word ∧
        P.code.encode (oldWs j).msg = (oldWs j).word ∧
        hammingDist (o.input.oldWords j) (oldWs j).word ≤ P.radius

end ProtogaLattice.Protocols.HashAccumulation
