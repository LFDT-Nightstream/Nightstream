import ProtogaLattice.Spec.IVC.Scheme.TwoSlotV1
import ProtogaLattice.Spec.IVC.Scheme.Readings
import ProtogaLattice.Spec.Accumulation.Hash.CertificateLog
import ProtogaLattice.Spec.Accumulation.Hash.CCS

/-!
# The two-slot IVC with a certificate log: the final verifier of variant L

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, sections 1, 2 and 7 (variant L),
"Security argument" and the three cases it lists under Open. Specification only.

Each slot carries a chain of certificates of the compiled accumulation step
(`Spec.Accumulation.Hash.CertificateLog`) for its circuit kind. A certificate accumulates
`fresh.width` step instances as public inputs and field assignments of the step circuit's
equation system (`FqCCS.toSystem`). The final proof carries the log, and the final verifier
checks every certificate.

## How a certificate is tied to the run

A step circuit's public input is its input state hash and its output state hash, and the output
hash of step `j` is the input hash of step `j + 1` (`StepSound`). The log lists the public input
of every step of the run in order. The final verifier checks that consecutive public inputs
link, that the last one carries what the last fresh instance carries, which `Scheme.Accepts`
ties to `hash(vk, n, z_0, z_n, U_n)`, and that each is a public input of a certificate at the
place the log names. The record's pending digest is not used: the public inputs already chain
through the state hash, and the final verifier of variant L reads all of them.

## The cases the record leaves open, as fixed here

* **The last step's instance.** `Scheme.Accepts` folds `u_n` itself, so `u_n` is a step like any
  other and the log must cover it.
* **Partial pending sets.** The verifier takes any certificate that holds a step's public input
  at the named place. A set of fewer than `fresh.width` instances is certified by repeating one
  of its members, which needs no dummy witness. No count of real instances is bound, because
  coverage is checked for each step.
* **The first accumulator.** A chain's `start` is part of the log and is not checked. Soundness
  walks back from the decider and never reads it. The honest prover starts from the dummy claim
  of the zero word.

So every step of a claim is covered by a certificate, and no step is left to the lattice fold.

* `StepCompilers`, `Compiles`: a compiled step for each circuit kind, on that kind's equation
  system.
* `StepEntry`, `CertLog`: a step's public input with the place of its certificate, and the log:
  the steps in order and a chain for each slot.
* `inState`, `outState`: the two halves of a public input.
* `CertLog.Covers`, `CertLog.Binds`: the checks that read no permutation.
* `CertLog.checkM`, `claimCheckM`: the check of both chains, for a log and for a claim.
* `CertAccepts`: **the final verifier of variant L** on a permutation: the two-slot verifier
  with its final check, the binding of the log, the check of both chains, and a step count
  below `q`.
* `CertLog.assignment`, `CertLog.reading`, `certExtraction`: the extractor. Each step's
  assignment is the public input with the witness that the chain's extractor reads at the step's
  place, each reading is the layout's, and the extraction is the walk through the readings
  (`Scheme.walk`).
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A compiled accumulation step for each circuit kind, over `ℤ_q` with challenges in `K`, for
systems of `2^(ℓ₀+ℓ₁)` equations in the `2w` public state elements and one witness variable a
column. -/
abbrev StepCompilers (K : Type) [Field K] [Algebra (ZMod q) K] (cp ν lam l₂ sp tq ρ : ℕ) :
    Type :=
  CircuitKind → CompiledStep (ZMod q) K cp (ℓ₀ + ℓ₁) (X.w + X.w) (2 ^ ℓz) ν lam l₂ sp tq ρ

/-- A step of the run in the log: the public input of the step circuit, the kind of the circuit
that ran, and the certificate of that kind's chain and the place in it that hold the step. -/
structure StepEntry where
  pub : Fin (X.w + X.w) → Fin q
  kind : CircuitKind
  cert : ℕ
  slot : ℕ

variable {K : Type} [Field K] [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ}
  (Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ)

/-- Each kind's compiled step is on the equation system of that kind's step circuit. -/
def Compiles : Prop :=
  ∀ kind, (Zs kind).step.system = (X.cs kind).toSystem

/-- **The certificate log of a run**: the steps `1, …, n` in order, and for each slot its chain
of certificates with the decider's part. -/
structure CertLog where
  steps : List X.StepEntry
  chains : ∀ kind, (Zs kind).CertChain

variable {X}

/-- The input state hash of a public input: its first `w` elements. -/
def inState (x : Fin (X.w + X.w) → Fin q) : Fin X.w → Fin q :=
  fun j => x (Fin.castAdd X.w j)

/-- The output state hash of a public input: its last `w` elements. -/
def outState (x : Fin (X.w + X.w) → Fin q) : Fin X.w → Fin q :=
  fun j => x (Fin.natAdd X.w j)

variable {Zs}

/-- The named certificate of the step's kind holds the step's public input at the named place. -/
def CertLog.Covers (log : X.CertLog Zs) (e : X.StepEntry) : Prop :=
  ∃ C, (log.chains e.kind).certs[e.cert]? = some C ∧
    ∃ h : e.slot < (Zs e.kind).fresh.width, C.xs ⟨e.slot, h⟩ = fun j => toZ (e.pub j)

/-- **What ties the log to a claim of `n` steps whose last fresh instance carries `h`**: the log
has `n` steps, the last step's output state is `h`, each step's output state is the next step's
input state, and every step is covered by a certificate. -/
structure CertLog.Binds (log : X.CertLog Zs) (n : ℕ) (h : Fin X.w → Fin q) : Prop where
  count : log.steps.length = n
  last : ∀ e, log.steps[n - 1]? = some e → outState e.pub = h
  link : ∀ j e e', log.steps[j]? = some e → log.steps[j + 1]? = some e' →
    outState e.pub = inState e'.pub
  covered : ∀ e ∈ log.steps, log.Covers e

/-- The check of both slots' chains, each of at most `bound` certificates: the light slot's,
then the refresh slot's. It runs both. -/
noncomputable def CertLog.checkM (bound : ℕ) (log : X.CertLog Zs) :
    BlockComp (ZMod q) rt cp Bool :=
  ((log.chains .light).checkM bound).bind fun a =>
    ((log.chains .refresh).checkM bound).bind fun b => .pure (a && b)

variable [Fact (NonSquare q r)] [NeZero N]

/-- The check of the chains of a claim's log, and nothing for a claim with no proof. -/
noncomputable def claimCheckM (bound : ℕ)
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) :
    BlockComp (ZMod q) rt cp Bool :=
  match c.proof with
  | none => .pure true
  | some p => p.decider.2.checkM bound

variable (X Zs) in
/-- **The final verifier of variant L**, on the permutation `O`: the two-slot verifier with its
final check on both slot witnesses, the check of both chains of the log, each of at most `bound`
certificates, the binding of the log to the claim's step count and last fresh instance, and a
step count below `q`. The state hash reads the step count as an element of `ℤ_q`, so without the
last check a claim of `n + q` steps carries the hash of a claim of `n`. -/
def CertAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (bound : ℕ)
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) : Prop :=
  X.scheme.Accepts (fun n U p => X.finalCheck n U p.1) c ∧
    (claimCheckM bound c).run O = true ∧
    (∀ p, c.proof = some p → p.decider.2.Binds c.steps (X.scheme.out p.fresh)) ∧
    c.steps < q

/-! ## The extractor -/

variable [DecidableEq K]

/-- The assignment of a step: its public input, with the witness that the extractor of its
kind's chain reads for the named certificate at the named place. -/
def CertLog.assignment (log : X.CertLog Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (e : X.StepEntry) :
    Fin (2 ^ ℓz) → Fin q :=
  (X.cs e.kind).assign e.pub fun col =>
    ofZ (if h : e.slot < (Zs e.kind).fresh.width then
      ((log.chains e.kind).extract C₀ ec O tr).getD e.cert 0 ⟨e.slot, h⟩ col else 0)

/-- The reading of step `j` of the log, as the augmented function's input and output: its
kind's layout on its assignment. -/
def CertLog.reading (lay : ∀ kind, X.Layout kind) (log : X.CertLog Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (j : ℕ) :
    Input X.types × Output X.types :=
  (lay (log.steps.getD (j - 1) ⟨fun _ => 0, .light, 0, 0⟩).kind).read
    (log.assignment C₀ ec O tr (log.steps.getD (j - 1) ⟨fun _ => 0, .light, 0, 0⟩))

/-- **The extractor of variant L**, a function of the permutation `O`, a trace `tr` of its
queries, and the claim with its log: nothing after `0` steps, and otherwise the walk from step
`n` at `z_n` and `U_n` through the readings of the log's steps. It makes no query and reruns no
prover. Lean compiles the definition, so it makes no classical choice. Its parameters may: the
corrector `ec`, the decoder of `C₀`, the compiled steps of `Zs` with their coordinates, the
layouts `lay`, and the field operations and equality test of `K`. -/
def certExtraction (lay : ∀ kind, X.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) : Extraction X.types :=
  match c.proof with
  | none => .history []
  | some p =>
    X.scheme.walk (p.decider.2.reading lay C₀ ec O tr) c.steps c.z0 c.zn p.running []

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
