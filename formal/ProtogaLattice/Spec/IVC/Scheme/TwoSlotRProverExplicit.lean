import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRProver
import ProtogaLattice.Spec.Accumulation.Hash.Compiled.Prover

/-!
# Variant R: the honest prover as a function

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
Specification only. `Spec.IVC.Scheme.TwoSlotRProver` states completeness for a certifier that is
chosen among the accepted certificates, and a step circuit's layout writes an input and output
that hold a certificate's statement and not the certificate, so a refresh circuit's witness
columns are chosen too. This module names the prover that outputs every part as a function of
the run and of the function `O` that answers the permutation's calls.

* `CompiledStep.honestCertificate`, `VariantR.honestCertifier`: **the certificate of
  `CompiledStep.prove`**, the output of the honest prover of the compiled step.
* `VariantR.StepCompleteWith`: a step circuit is complete for layouts that are given each
  kind's certificate, when a refresh circuit past the base step is given the certificate whose
  statement it exports.
* `VariantR.foldCert`: the certificates that the prover hands the circuit of a step: the one it
  has just certified at a refresh fold, in the place of its kind, and a default elsewhere.
* `VariantR.firstWith`, `VariantR.advanceWith`, `VariantR.runWith`, `VariantR.proveWith`,
  `VariantR.proveIdealWith`: **the honest prover whose circuits are handed `foldCert`**.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The honest certificate of one compiled step, as a function**: on the permutation `O` with
the base code `C₀`, for the public inputs `xs`, the witnesses `ws` and the accumulator `a` with
its witness `W`, the honest statement with `a` in every old place, and the new accumulator, the
proof and the new accumulator's witness that `prove` outputs. -/
noncomputable def honestCertificate (O : Block F r c → Block F r c)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (xs : Fin Z.fresh.width → Fin κ → F)
    (ws : Fin Z.fresh.width → Fin k → F) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν) : Z.Entry × AccWitness K k ν :=
  ((Z.honestStatement O C₀ xs ws fun _ => a,
      (Z.prove O C₀ xs ws (fun _ => a) fun _ => W).1,
      (Z.prove O C₀ xs ws (fun _ => a) fun _ => W).2.1),
    (Z.prove O C₀ xs ws (fun _ => a) fun _ => W).2.2)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **The honest certifier of variant R, as a function**: for each kind,
`CompiledStep.honestCertificate` of that kind's compiled step on the permutation `O` with the
base code `C₀`. -/
noncomputable def honestCertifier (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) : R.Certifier where
  certify kind xs ws a W := (R.steps kind).honestCertificate O C₀ xs ws a W

variable [Fact (NonSquare q r)] [NeZero N]

/-- **A step circuit of variant R is complete for layouts that are given certificates**, each
of which meets `Good`: for every certificate of each kind, every input and output that the
circuit binds and serves with an iteration `i` such that `i + 1 < q`, where a refresh circuit
past the base step exports the statement of the given certificate of the kind it refreshes, is
written by the layout of those certificates as an assignment with `1` in column `0` that
satisfies the CCS, holds `x` and `h_i` as its output and input states, and that the kind's lane
layout encodes. -/
def StepCompleteWith (kind : CircuitKind) (lay : (∀ k, R.Cert k) → R.Layout kind)
    (Good : ∀ k, R.Cert k → Prop) : Prop :=
  ∀ (C : ∀ k, R.Cert k) inp out, R.Binds kind inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) → (∀ k, Good k (C k)) →
    (kind = .refresh → 0 < inp.iteration →
      R.stmt (C inp.running.1.schedule.previous) = inp.proof.2) →
    (∀ j : Fin (2 ^ ℓz), j.val = 0 → (lay C).write inp out j = 1) ∧
      (X.cs kind).satC ((lay C).write inp out) = true ∧
      (X.cs kind).outOf ((lay C).write inp out) = out.x ∧
      (X.cs kind).inOf ((lay C).write inp out) = R.stateHash inp.prior ∧
      X.LaneEncodes kind ((lay C).write inp out)

variable (H : TwoSlot.Prover X.shape) (G : R.Certifier)
  (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
  (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)

/-- **The certificates that the honest prover hands the circuit of the step after `ps`.** With
`k` the kind of `u_i`: at a light fold the defaults `D`, and at a refresh fold `D` with, in the
place of `k`, the certificate over the pending instances of `k` with `u_i`, the one whose
statement `fold` exports. -/
noncomputable def foldCert (ps : R.ProverState) : ∀ k, R.Cert k :=
  match ps.running.1.schedule.kind X.cap with
  | .light => D
  | .refresh =>
    Function.update D ps.running.1.schedule.previous
      (((ps.book ps.running.1.schedule.previous).certify G O
        ((ps.book ps.running.1.schedule.previous).pending ++
          [R.entryOf ps.running.1.schedule.previous ps.z])).1)

/-- Step `0` from `z_0`, with the light circuit's layout given the default certificates `D`. -/
def firstWith (z0 : X.shape.State) (ω : X.shape.Witness) : R.ProverState :=
  R.first H (lay D) z0 ω

/-- **Step `i ≥ 1` of the honest prover**, with the layout of the circuit that writes `u_{i+1}`
given the certificates `foldCert` of the fold. -/
noncomputable def advanceWith (z0 : X.shape.State) (i : ℕ) (ps : R.ProverState)
    (ω : X.shape.Witness) : R.ProverState :=
  R.advance H G (lay (R.foldCert G D O ps)) O z0 i ps ω

/-- The steps `i, i + 1, …` on the witnesses in turn. -/
noncomputable def runWith (z0 : X.shape.State) :
    ℕ → R.ProverState → List X.shape.Witness → R.ProverState
  | _, ps, [] => ps
  | i, ps, ω :: ωs => runWith z0 (i + 1) (R.advanceWith H G lay D O z0 i ps ω) ωs

/-- **The honest deployed final proof of a run, as a function** of the run, the lattice prover
`H`, the certifier `G`, the layouts `lay` and `O`: none for no steps, and otherwise `U_n`, `u_n`,
the last lattice fold's proof with the blank statement, the lattice witnesses of `U_{n+1}` and
`final`, at the last state of `runWith`. -/
noncomputable def proveWith (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.Final))
  | [] => none
  | ω :: ωs =>
    let ps := R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
      ((R.latticeFold H ps).2.2, R.final G O ps)⟩

/-- **The honest ideal final proof of a run, as a function**: the deployed one of `proveWith`
with each kind's certificates from the books. -/
noncomputable def proveIdealWith (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal))
  | [] => none
  | ω :: ωs =>
    let ps := R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
      ((R.latticeFold H ps).2.2, (R.final G O ps).withExports R fun kind => (ps.book kind).exports)⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
