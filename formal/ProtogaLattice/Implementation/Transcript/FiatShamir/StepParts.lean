import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover
import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex

/-!
# The non-interactive step's parts that do not depend on its claims

Decision records: `paper/decisions/DR-015-merged-sumcheck.md`, sections 2 to 4, with DR-007's
encoding (`paper/decisions/DR-007-fiat-shamir-transcript.md`), and
`paper/decisions/DR-027-stacked-claims.md`: unit A5 moved them here from DR-015's step so that
the stacked step (`Implementation.Folding.Stack.Computation.Step`) builds on them without DR-015's verifier, and unit F4 moved
the prover's rounds here when it deleted DR-015's step.

* `mergedKh`: the length of a position round's message, `max(2b, deg + 1)` elements of `E`.
  `roundBytes_eq`: the round messages at the degrees `mergedDeg`, the coefficient rounds of `2b`
  elements first, then the position rounds of `mergedKh`.
* `decodePair`: bytes read as two consecutive parts; `decodePair_eq_some_iff`: they decode
  exactly from their encodings.
* `scRoundsProve`: a sum-check's rounds for a prover, each message absorbed and its challenge
  squeezed. `scRoundsProve_spec`: the verifier's round loop on the prover's messages derives the
  prover's challenges.
* `RejectReason`: why the verifier rejects a step, in the order it checks.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r μ M κ ℓ₀ ℓ₁ n t : ℕ} [NeZero q]

/-! ## The proof's parts -/

/-- The length of a position round's message: `max(2b, deg + 1)` elements of `E`. -/
def mergedKh (b deg : ℕ) : ℕ :=
  max (2 * b) (deg + 1)

/-- `bs` read as an `α` of `la` bytes, then a `β`. -/
def decodePair {α β : Type} (la : ℕ) (decA : List UInt8 → Option α)
    (decB : List UInt8 → Option β) (bs : List UInt8) : Option (α × β) :=
  match decA (bs.take la), decB (bs.drop la) with
  | some a, some b => some (a, b)
  | _, _ => none

/-- A sum-check's rounds for a prover `P`, round `i`'s message of `K i` elements of `E`: each
message from the challenges before it, absorbed under `absL`, then its challenge squeezed under
`sqL`. `rs` holds the challenges so far. -/
def scRoundsProve (xof : Transcript → Nat → List UInt8) (absL sqL : String) {ℓ : ℕ}
    (K : Fin ℓ → ℕ) (P : SumcheckProverC (Fq2 q r) ℓ) :
    ℕ → Transcript → List (Fq2 q r) → List (Fq2 q r) × Transcript
  | 0, tr, rs => (rs, tr)
  | n + 1, tr, rs =>
    if h : rs.length < ℓ then
      let msg := encodeRound (compress (K ⟨rs.length, h⟩)
        (P ⟨rs.length, h⟩ fun j => rs.getD j.val 0))
      let (bs, tr') := (tr.absorb absL msg).squeeze xof sqL kindE 1 16
      scRoundsProve xof absL sqL K P n tr' (rs ++ [sampleE q r bs])
    else (rs, tr)

section Spec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.RoK

omit [NeZero q] in
/-- Two consecutive parts decode exactly from their encodings. -/
theorem decodePair_eq_some_iff {α β : Type} {la : ℕ} {encA : α → List UInt8}
    {decA : List UInt8 → Option α} {encB : β → List UInt8} {decB : List UInt8 → Option β}
    (hA : ∀ bs a, decA bs = some a ↔ encA a = bs) (hlA : ∀ a, (encA a).length = la)
    (hB : ∀ bs b, decB bs = some b ↔ encB b = bs) (bs : List UInt8) (p : α × β) :
    decodePair la decA decB bs = some p ↔ encA p.1 ++ encB p.2 = bs := by
  unfold decodePair
  constructor
  · intro h
    split at h
    · rename_i a b ha hb
      cases h
      rw [(hA _ _).mp ha, (hB _ _).mp hb, List.take_append_drop]
    · cases h
  · rintro rfl
    rw [List.take_left' (hlA p.1), List.drop_left' (hlA p.1), (hA _ _).mpr rfl, (hB _ _).mpr rfl]

/-- The prover's round loop is the verifier's on the prover's messages: the challenges the prover
derives are those the verifier derives from the proof. -/
theorem scRoundsProve_spec (xof : Transcript → Nat → List UInt8) (absL sqL : String) {ℓ : ℕ}
    (K : Fin ℓ → ℕ) (P : SumcheckProverC (Fq2 q r) ℓ) :
    ∀ n tr pre, pre.length + n = ℓ →
      ∃ suffix, (scRoundsProve xof absL sqL K P n tr pre).1 = pre ++ suffix ∧
        scRounds xof absL sqL tr ((List.ofFn fun i : Fin ℓ => encodeRound (compress (K i)
          (P.msgs (fun i => (scRoundsProve xof absL sqL K P n tr pre).1.getD i.val 0) i))).drop
            pre.length) = (suffix, (scRoundsProve xof absL sqL K P n tr pre).2)
  | 0, tr, pre, hk => ⟨[], by simp [scRoundsProve], by
      simp only [scRoundsProve]
      rw [List.drop_eq_nil_of_le (by simp; omega)]
      rfl⟩
  | n + 1, tr, pre, hk => by
    have h : pre.length < ℓ := by omega
    set msg := encodeRound (compress (K ⟨pre.length, h⟩)
      (P ⟨pre.length, h⟩ fun j => pre.getD j.val 0)) with hmsg
    obtain ⟨bs, tr', hsq⟩ : ∃ bs tr', (tr.absorb absL msg).squeeze xof sqL kindE 1 16 =
        (bs, tr') := ⟨_, _, rfl⟩
    have hstep : scRoundsProve xof absL sqL K P (n + 1) tr pre =
        scRoundsProve xof absL sqL K P n tr' (pre ++ [sampleE q r bs]) := by
      rw [scRoundsProve, dite_eq_left h]
      simp only [← hmsg, hsq]
    obtain ⟨suffix', h1, h2⟩ :=
      scRoundsProve_spec xof absL sqL K P n tr' (pre ++ [sampleE q r bs]) (by simp; omega)
    rw [hstep]
    refine ⟨sampleE q r bs :: suffix', by rw [h1]; simp, ?_⟩
    set res := scRoundsProve xof absL sqL K P n tr' (pre ++ [sampleE q r bs])
    have hpre : ∀ j : Fin pre.length, res.1.getD j.val 0 = pre.getD j.val 0 := fun j => by
      rw [h1, List.append_assoc, List.getD_append _ _ _ _ j.isLt]
    have hm : (List.ofFn fun i : Fin ℓ => encodeRound (compress (K i)
        (P.msgs (fun i => res.1.getD i.val 0) i)))[pre.length]'(by simp; omega) = msg := by
      rw [List.getElem_ofFn, hmsg, SumcheckProverC.msgs]
      congr 3
      funext j
      exact hpre j
    rw [List.drop_eq_getElem_cons (by simp; omega), hm]
    simp only [scRounds, hsq]
    rw [show pre.length + 1 = (pre ++ [sampleE q r bs]).length by simp, h2]

end Spec

/-! ## The verifier's reasons and the rounds' bytes -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] {s : ℕ}

/-- Why the verifier rejects a step, in the order it checks: the fold index is `L` or more, the
proof does not have `proofLen` bytes, a word is not canonical, or the merged sum-check's
final check fails. The round checks hold on every decoded proof (`roundChecksAt_roundPolys`), and
the fold at `d = 1` has no check. -/
inductive RejectReason
  | indexAtCap
  | length
  | nonCanonical
  | finalCheck
  deriving DecidableEq, Repr

section Spec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.RoK

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] in
theorem roundBytes_eq {b deg : ℕ} (g : Fin (ℓ₀ + ℓ₁) → UPoly (Fq2 q r)) :
    (List.ofFn fun i : Fin (ℓ₀ + ℓ₁) => encodeRound (compress (mergedDeg ℓ₀ ℓ₁ b deg i) (g i))) =
      List.ofFn (fun j : Fin ℓ₀ => encodeRound (compress (2 * b) (g (Fin.castAdd ℓ₁ j)))) ++
        List.ofFn fun j : Fin ℓ₁ =>
          encodeRound (compress (mergedKh b deg) (g (Fin.natAdd ℓ₀ j))) := by
  rw [List.ofFn_add]
  congr 1
  · refine List.ofFn_inj.mpr (funext fun j => ?_)
    exact congrArg (fun k => encodeRound (compress k (g (Fin.castAdd ℓ₁ j))))
      (by simp [mergedDeg] : mergedDeg ℓ₀ ℓ₁ b deg (Fin.castLE _ j) = 2 * b)
  · refine List.ofFn_inj.mpr (funext fun j => ?_)
    exact congrArg (fun k => encodeRound (compress k (g (Fin.natAdd ℓ₀ j))))
      (by simp [mergedDeg, mergedKh] : mergedDeg ℓ₀ ℓ₁ b deg (Fin.natAdd ℓ₀ j) = mergedKh b deg)

end Spec

end ProtogaLattice.Exec
