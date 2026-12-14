import K30JointResults
import K30JointRegistration
import K30JointSkipped
import W22EndToEnd
import W22AuthorizedLedger
import W22ByteJoint
import W22FoldBound
import W22FoldGame

/-! # Joint terminal recovery for registered three-lane creates -/

namespace ProtogaLattice.Claims.Nightstream

open Akita
open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

variable {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]

section OneStep

open W22 W22.Public

/-- DR-043, one step in every lane. Registration fixes three joint programs and their
initial memories. The prover chooses the final states and RAM. The bound needs the W22
matrix family and the collision report. No predecessor extraction is used. -/
theorem joint_direct_ten (r : Early.Registered) (h : Early.Shape (Early.describe r))
    (tx : Fresh24.Transaction.Create) (parse : Reader (Body bytes)) (p : Family r bytes Tape)
    (bounded : ∀ s z, (p s z).QueryBound (2^21))
    (akita : (format r h parse).advantage (compiled r p) ≤ 1 / 2^12)
    (hash : chance (collision r h parse p) ≤ 1 / 2^13) :
    chance (forgery r h tx parse p) ≤ chance (failure r h tx parse p) ∧
    chance (failure r h tx parse p) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧
    ∀ s z, (format r h parse).Resources s (compiled r p s z) :=
  W22.Public.ten r h tx parse p bounded akita hash

end OneStep

section Folded

open K30.Joint
open K30.Joint.Seeded (register Programs Projectable average plans Schedule)

variable (d : Deployment) (parse : Reader (Public.Body bytes))

/-- DR-043, the reduction at a fixed fold key. Only the setup, prover tape and
random-oracle experiment are averaged. Every term is a probability of an identified
report, a primitive target or a missed answer. No fixed-key hardness is asserted. -/
theorem joint_reduction (p : Public.Family d bytes Tape) (x : Stage.Plan d (Public.Body bytes) Tape)
    (bounded : ∀ s z, (p s z).QueryBound (2^21)) :
    chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p x) ∧
    chance d (Public.failure d parse p x) ≤
      1 / 2^20 + (∑ i, advantage d parse p i) + (chance d (digest d parse p x) +
        (chance d (binding d parse p x) + (chance d (Stage.root d parse p x) +
          chance d (gaps d parse p x)))) ∧ Work d parse p x :=
  K30.Joint.reduction d parse p x bounded

/-- DR-043, a single terminal packet for three registered joint circuits. The prover sees
the random 32-byte fold seed. The five average bounds include a raw projection premise
and a fixed Poseidon2 target premise. One program schedule covers the seed distribution.
The caller supplies an efficient interpreter, reader and restartable prover. -/
theorem joint_folded_ten (folded : ∃ c, 0 < d.prior c)
    (p : ∀ r, Public.Family (register d r) bytes Tape) (P : Programs d (Public.Body bytes) Tape)
    (bounded : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : Seeded.advantage d parse p ≤ 1 / 2^12)
    (raw : Projectable d parse p P (1 / 2^20))
    (msis : ∀ x, (average d fun r s z t => ∃ c v,
      Stage.kernelReport (register d r) parse (p r) (plans d P x r) s z t = some (c, v) ∧
        K30.Primitive.Winning (List.ofFn r) v) ≤ 1 / 2^13)
    (hash : ∀ x, Seeded.digest d parse p (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, Seeded.root d parse p (plans d P x) ≤ 1 / 2^13) :
    d.row = .v29w28 ∧ ∃ x : Schedule d P,
      (average d fun r => Public.forgery (register d r) parse (p r)) ≤
        (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ∧
      (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ≤
        allowance d ∧ allowance d ≤ 830 / 2^20 ∧ (830 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, Work (register d r) parse (p r) (plans d P x r) :=
  K30.Joint.folded_ten d parse folded p P bounded akita raw msis hash roots

end Folded

section Authorized

open Automatic

variable (d : Authorized.Setup)

/-- DR-043. The authenticated local matrices must be the ledger's create circuits.
The public checks derive the schedule, programs and geometry. The experiment samples
the seed and oracle tables and uses the supplied efficient Akita reader and padding. -/
theorem authorized_create_ten (parse : Reader (Body bytes)) (p : Family (Authorized.registry d) bytes Tape)
    (pad : Padding (Authorized.registry d) bytes)
    (budget : ∀ a s z, (p a s z).QueryBound (2^21))
    (akita : directAdvantage (Authorized.registry d) parse p pad ≤ 1 / 2^12)
    (hash : chance (Authorized.registry d) (Ledger.directCollision (Authorized.registry d) parse p pad) ≤ 1 / 2^13) :
    chance (Authorized.registry d) (Ledger.forgery (Authorized.registry d) Authorized.schedule parse p) ≤
      chance (Authorized.registry d) (Ledger.directFailure (Authorized.registry d) Authorized.schedule parse p pad) ∧
    chance (Authorized.registry d) (Ledger.directFailure (Authorized.registry d) Authorized.schedule parse p pad) ≤
      1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Ledger.Work (Authorized.registry d) parse p pad none :=
  Authorized.ledger_ten d parse p pad budget akita hash

attribute [local instance low] Classical.propDecidable
attribute [local instance] K30.fieldAlgebra K30.quadratic
open W22.BodyCodec (reader)
open Authorized (registry)
open Authorized.ROM (Producers probability recovered failure falseOutput allResults padding)

/-- DR-043. For one serialized create, each accepted observation contributes either
a recovered execution of that same packet or a charged failure. The bound assumes
registered circuit packages, the stated oracle budgets and the two primitive bounds
in the classical random oracle model for the Akita verifier. -/
theorem authorized_bytes_ten (p : Producers d Tape)
    (budget : ∀ a s z, (p a s z).Bound (2^20) (2^20))
    (akita : directAdvantage (registry d) reader (Authorized.ROM.family d p (padding d)) (padding d) ≤ 1 / 2^12)
    (hash : chance (registry d)
      (Ledger.directCollision (registry d) reader (Authorized.ROM.family d p (padding d)) (padding d)) ≤ 1 / 2^13) :
    (∀ test, probability d p test = chance (registry d) (recovered d p (padding d) test) + failure d p (padding d) test) ∧
    probability d p (falseOutput d) ≤ failure d p (padding d) allResults ∧
    failure d p (padding d) allResults ≤ 1 / 2^200 + 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^200 + 1 / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧
    Ledger.Work (registry d) reader (Authorized.ROM.family d p (padding d)) (padding d) none :=
  Authorized.ROM.joint d p budget akita hash

end Authorized

section Adaptive

open Automatic

variable (R : Registry) (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes) (P : Programs R bytes Tape)

/-- DR-043, a prover can query multiple length triples before submitting one proof.
The reduction averages over the registered seed, setup, prover tape and ideal tables.
Only the missed-answer term pays for all possible triples. -/
theorem joint_automatic_reduction (x : Schedule R P)
    (budget : ∀ r s z, (p r s z).QueryBound (2^21)) :
    chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
    chance R (failure R parse p pad P x) ≤
      1 / 2^14 + ((directAdvantage R parse p pad + foldedAdvantage R parse p pad) +
      (chance R (collision R parse p pad P x) + (chance R (binding R parse p pad P x) +
        (chance R (target R parse p pad P x) + chance R (gaps R parse p pad P x))))) ∧
    Work R parse p pad P x :=
  Automatic.reduction R parse p pad P x budget

/-- DR-043, conditional joint failure in the classical ROM. One schedule works across
all seeds and all submitted lengths. The caller supplies a registered program family,
an efficient reader, public padding and a class of efficient raw projection programs.
The projection and fixed Poseidon2 target bounds are additional hypotheses. -/
theorem joint_automatic_ten (budget : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (raw : Projectable R parse p pad P (1 / 2^20))
    (msis : ∀ x, chance R (binding R parse p pad P x) ≤ 1 / 2^13)
    (hash : ∀ x, chance R (collision R parse p pad P x) ≤ 1 / 2^13)
    (roots : ∀ x, chance R (target R parse p pad P x) ≤ 1 / 2^13) :
    ∃ x : Schedule R P,
      chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
      chance R (failure R parse p pad P x) ≤ 893 / 2^20 ∧
      (893 : ℝ) / 2^20 < 1 / 2^10 ∧ Work R parse p pad P x :=
  Automatic.ten R parse p pad P budget akita raw msis hash roots

/-- DR-043 for a one-step ledger. Cross-domain queries are allowed. The registered
schedule fixes the mode, so only the direct matrix and collision bounds are required. -/
theorem joint_ledger_direct_ten (r : IVC.Lane.Live.LiveSchedule)
    (registered : Ledger.Registered R r none)
    (budget : ∀ a s z, (p a s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad ≤ 1 / 2^12)
    (hash : chance R (Ledger.directCollision R parse p pad) ≤ 1 / 2^13) :
    chance R (Ledger.forgery R r parse p) ≤ chance R (Ledger.directFailure R r parse p pad) ∧
    chance R (Ledger.directFailure R r parse p pad) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Ledger.Work R parse p pad none :=
  Ledger.direct_ten R parse p pad r registered budget akita hash

/-- DR-043 with a fixed ledger schedule and dictionary. Each recovered trace uses the
registered program and its exact step count. The five-byte prefix and typed messages
must pass verification. The two additional inner-fold assumptions remain explicit. -/
theorem joint_ledger_ten (budget : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (raw : Projectable R parse p pad P (1 / 2^20))
    (msis : ∀ x, chance R (binding R parse p pad P x) ≤ 1 / 2^13)
    (hash : ∀ x, chance R (collision R parse p pad P x) ≤ 1 / 2^13)
    (roots : ∀ x, chance R (target R parse p pad P x) ≤ 1 / 2^13) :
    ∃ x : Schedule R P, ∀ r i, Ledger.Registered R r i →
      chance R (Ledger.forgery R r parse p) ≤ chance R (Ledger.failure R r parse p pad P x) ∧
      chance R (Ledger.failure R r parse p pad P x) ≤ 830 / 2^20 ∧
      (830 : ℝ) / 2^20 < 1 / 2^10 ∧ Ledger.Work R parse p pad i ∧
      ∀ a s z b, visits R parse p pad P x a s z b i ≤ 189 :=
  Ledger.ten R parse p pad P budget akita raw msis hash roots

end Adaptive

section FoldedLedger

open Automatic
open scoped BigOperators

variable {Coin : Type} [Fintype Coin] [Nonempty Coin]
  (R : Registry) (v : Folded) (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes) (pool : Ledger.Fold.Extractors R bytes Tape Coin)

/-- DR-043. The loss counts failures in the single-fold game on the requests generated
by the walk. The same code serves all seeds. -/
theorem joint_ledger_fold_game (ε : ℝ) :
    Ledger.Fold.Knowledge R v parse p pad pool ε ↔
      ∀ x : Ledger.Fold.Plan v pool, ∀ j l, ∃ code,
        (𝔼 t, Ledger.Fold.fraction R j t v parse p pad pool x l code) ≤ ε :=
  Ledger.Fold.knowledge_iff R v parse p pad pool ε

/-- DR-043. One plan serves the registered count triple across all seeds. -/
theorem joint_ledger_fold_reduction (budget : ∀ a s z, (p a s z).QueryBound (2^21)) {ε : ℝ}
    (knowledge : Ledger.Fold.Knowledge R v parse p pad pool ε) :
    ∃ y : Ledger.Fold.Plan v pool, ∀ r, Ledger.Registered R r (some v) →
      chance R (Ledger.forgery R r parse p) ≤
        (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ∧
      (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ≤
        1 / 2^32 + (foldedAdvantage R parse p pad +
        ((𝔼 d, chance R (Ledger.Fold.collision R v parse p pad pool y d)) +
        ((𝔼 d, chance R (Ledger.Fold.binding R v parse p pad pool y d)) +
          Ledger.Fold.count v * ε))) :=
  Ledger.Fold.reduction R v parse p pad pool budget knowledge

/-- DR-043. Conditional joint failure for one registered ledger in the classical Akita ROM.
The fixed recursive fold needs a separate knowledge assumption. The caller supplies
efficient local programs, a reader and padding. Histories are outputs of extraction. -/
theorem joint_ledger_fold_ten (r : IVC.Lane.Live.LiveSchedule)
    (registered : Ledger.Registered R r (some v))
    (budget : ∀ a s z, (p a s z).QueryBound (2^21))
    (akita : foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (knowledge : Ledger.Fold.Knowledge R v parse p pad pool (1 / 2^19))
    (msis : ∀ y, (𝔼 d, chance R (Ledger.Fold.binding R v parse p pad pool y d)) ≤ 1 / 2^13)
    (hash : ∀ y, (𝔼 d, chance R (Ledger.Fold.collision R v parse p pad pool y d)) ≤ 1 / 2^13) :
    ∃ y : Ledger.Fold.Plan v pool,
      chance R (Ledger.forgery R r parse p) ≤
        (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ∧
      (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ≤ Ledger.Fold.allowance v ∧
      Ledger.Fold.allowance v ≤ 1 / 2^32 + 890 / 2^20 ∧
      (1 : ℝ) / 2^32 + 890 / 2^20 < 1 / 2^10 ∧ Ledger.Work R parse p pad (some v) ∧
      (∀ d a s z b, (∑ c, (Ledger.Fold.measured R v parse p pad pool y d a s z b c).2) ≤
        Ledger.Fold.count v) ∧ Ledger.Fold.count v ≤ 189 :=
  Ledger.Fold.ten R v parse p pad pool r registered budget akita knowledge msis hash

end FoldedLedger

end ProtogaLattice.Claims.Nightstream
