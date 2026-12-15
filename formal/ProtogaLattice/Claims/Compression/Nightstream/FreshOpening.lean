import K30FreshBatchMonitor
import K30FreshLift
import K30FreshNonceFold
import K30FreshNonceRate
import K30FreshProfile

/-! # DR-045. Short openings for accepted and recursively reached folds -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Claims.Nightstream

open Exec Math Akita.K30 Akita.K30.Fresh Akita.K30.Fresh.Arithmetic
open Akita.K30.Fresh.Arithmetic.Lane
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1 cubeOrder pointSpace

/-- DR-045. Under the query limit and the joint cap on five reports, the probability
that an adaptive producer submits an accepted fold and the reader misses a short
opening is at most 41/2²⁶. The reader uses the seed, claim and original query addresses. -/
theorem fresh_fold {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (p : ∀ s, Tape → FoldProgram D b c s) (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) (cap : foldRate D b c p q ≤ 5 / 2 ^ 23) :
    probability (foldMiss D b c p) ≤ 41 / 2 ^ 26 ∧
    probability (foldMiss D b c p) < 1 / 2 ^ 20 :=
  Lane.fold_bound D b c p count budget cap

/-- DR-045. Fix an accepted base fold, a short opening of its fresh commitment and
m ≤ 196,608. Except on a set of ticket tables of probability at most 5/2²⁸, attachment
succeeds and the reader recovers that opening for every mask and accepted prior state.
This result needs no report bounds. -/
theorem fresh_attach {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0))
    (c : Fin 4) (s : Seed) (f : BaseFold r c s) (v : Unmix.Vector)
    (small : m ≤ 3 * 2 ^ 16) (valid : baseAccepted r c s f)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (same : key (ChangeLane.app r s c) (List.ofFn s) *ᵥ v = baseImage r c s f) :
    chance (fun h => ¬ lifted D b c s f v h) ≤ 5 / 2 ^ 28 :=
  Lane.lift_bound D b c s f v small valid short same

/-- DR-045. One opening program per lane serves all continuation choices and both
positions. It takes the seed, observed addresses and reached claim. Rejections
and unreached positions contribute zero to failure. The selected producer has
a query limit and five report bounds in the model with a ticket oracle and
an ideal masked polynomial oracle. -/
theorem fresh_opening {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0)) :
    ∃ extract : ∀ c, Opener D b c,
      ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (c : Fin 4) (k : Fin 2)
        (p : Source D b c Tape) {q : ℕ},
        (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
        probability (curveConflict D b c k p) ≤ 1 / 2 ^ 23 →
        probability (agreement D b c k p) ≤ 1 / 2 ^ 23 →
        probability (doubleAnswer D b c k p) ≤ 1 / 2 ^ 23 →
        probability (rebind D b c k p) ≤ 1 / 2 ^ 23 →
        probability (linear D b c k p) ≤ 1 / 2 ^ 23 →
        probability (miss D b c k p (extract c)) ≤ 41 / 2 ^ 26 ∧
        probability (miss D b c k p (extract c)) < 1 / 2 ^ 20 :=
  Lane.read_uniform D b

/-- DR-045. With one shared query budget, the probability of missing a short opening
at any reached Change position is at most the single monitor's report probability
plus 2⁻²³. The four lanes may share their tape and oracle answers. -/
theorem fresh_batch {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0)) (p : Batch.Family D b Tape)
    (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    probability (Batch.lost D b p) ≤ Batch.rate D b p q + 1 / 2 ^ 23 :=
  Batch.finite_reduction D b p count budget

/-- DR-045. Even a producer that supplies no terminal proof or predecessor
witness must pass the local receipt check and the final accumulator equality.
The extractor sees the query addresses and the proposed image and receipt. -/
theorem fresh_gate {Root Proof Link K Tape : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    (D : Setup Root Proof Link K m) (C : Seed → Local.Pcs Root Proof Link)
    (A : Seed → Key) (c : Fin 4) (p : Seed → Tape → Local.Algorithm D)
    {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (curve : probability (Local.curveConflict D p) ≤ 1 / 2 ^ 23)
    (challenge : probability (Local.curveAgreement D p) ≤ 1 / 2 ^ 23)
    (point : Local.risk D C A c p (Local.doubleAnswer D) ≤ 1 / 2 ^ 23)
    (interpolation : Local.risk D C A c p (Local.rebind D) ≤ 1 / 2 ^ 23)
    (image : Local.risk D C A c p (Local.linear D) ≤ 1 / 2 ^ 23) :
    probability (Local.fails D C A c p (Local.read D C A c)) ≤ 41 / 2 ^ 26 ∧
    probability (Local.fails D C A c p (Local.read D C A c)) < 1 / 2 ^ 20 :=
  Local.read_bound D C A c p count budget curve challenge point interpolation image

/-- DR-045. Fix a short vector and m ≤ 196,608. Except on a set of ticket tables
of probability at most 5 / 2²⁸, the honest update passes and the reader recovers
the input for every mask and accepted prior state. No report bounds are needed. -/
theorem fresh_honest {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link]
    (D : Setup Root Proof Link K m) (P : Local.Pcs Root Proof Link) (id : Scope)
    (A : Key) (v : Unmix.Vector) (small : m ≤ 3 * 2 ^ 16)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    chance (fun h => ¬ Local.roundTrip D P id A v h) ≤ 5 / 2 ^ 28 :=
  Local.round_trip D P id A v small short

open scoped BigOperators Classical

set_option synthInstance.maxSize 1024

/-- DR-045. After the prefix chooses a valid base fold, a matching short opening and
an accepted prior, the prover draws a uniform 64-bit nonce. The joint probability of
meeting those conditions and failing either attachment or exact recovery is at most 21/2²⁸. -/
theorem fresh_adaptive_attach {Root Proof Link K : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof (Nonce.Value × Link) K m)
    (b : ChangeLane.Model r Root Proof (Nonce.Value × Link) (D.acc 0))
    (P : Local.Pcs Root Proof Link) (c : Fin 4) (s : Seed)
    (t : Nonce.Prepare Root Proof Link K m r c s)
    (reg : b.pcs s c = Nonce.wrap P 0) (small : m ≤ 3 * 2 ^ 16) (count : t.Bounded q)
    (budget : q + (2 ^ 29 + (32 * m + 1)) + 16 ≤ 2 ^ 40) :
    (𝔼 h, 𝔼 M, 𝔼 n, if ¬ Nonce.preserved D b P c s t n h M then (1 : ℝ) else 0) ≤
      21 / 2 ^ 28 :=
  Nonce.adaptive_attach D b P c s t reg small count budget

/-- DR-045. Start with an empty pending state and a fixed short input. Choose the
second short input from the first packet and its log. Using nonce zero followed by
a uniform nonce, both checks pass and the reader returns both inputs from one log
except with probability below 11/2²⁸. This bound requires no report cap. -/
theorem fresh_pair {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K]
    (D : Setup Root Proof (Nonce.Value × Link) K m) (P : Local.Pcs Root Proof Link)
    (id : Scope) (A : Key) (v : Unmix.Vector) (choose : Nonce.Choice D)
    (small : m ≤ 3 * 2 ^ 16) (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (follows : ∀ xs u, (negaNorm Params.v1Modulus 64).vecNorm (choose xs u) ≤ 1) :
    (𝔼 h, 𝔼 M, 𝔼 n, if ¬ Nonce.together D P id A v choose h M n then (1 : ℝ) else 0) <
      11 / 2 ^ 28 :=
  Nonce.two_reads D P id A v choose small short follows

end ProtogaLattice.Claims.Nightstream
