import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.ProverQueries
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverExplicit

/-!
# Variant R: the honest prover as a function, within a number of calls

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`VariantR.proveWith` and `VariantR.proveIdealWith` are functions of the function `O` that answers
the calls of the certificates' permutation. This module shows that a computation of a bounded
number of calls returns them on every `O`, so that the honest prover is an adversary of the
ideal scheme's soundness theorem.

The bound is that of `CompiledStep.proveCalls` for each certificate: an upper bound for one way
to compute the prover's output, and not the number of calls of an efficient prover.

* `CompiledStep.computes_honestCertificate`: the honest certificate within `proveCalls`.
* `computes_startAcc`, `computes_certify`, `computes_fold`, `computes_advanceWith`,
  `computes_runWith`, `computes_final`: the parts of a run, for a certifier whose certificates
  are computed within `b` calls and trees whose roots are computed within `e`.
* `computes_proveWith`, `computes_proveIdealWith`: **the honest final proofs of a run of `n`
  steps are computed within `(n + 1) (e + b)` calls**, for given default certificates.
* `computes_honestCertifier`: the certifier `honestCertifier` meets the hypothesis.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.Code
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The honest certificate of one compiled step is computed within `proveCalls` calls**, at a
positive rate, extension degree and mid squeeze and trees of arity at least two. -/
theorem computes_honestCertificate (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (haF : 2 ≤ Z.fresh.arity) (haA : 2 ≤ Z.acc.arity) (C₀ : Code.LinearCode F k (2 ^ ν))
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (a : AccInstance Z.acc.Digest K m κ ν) (W : AccWitness K k ν) :
    Computes (Z.proveCalls r) fun O : Block F r c → Block F r c =>
      Z.honestCertificate O C₀ xs ws a W :=
  ((Z.computes_prove hr hw hmid haF haA C₀ xs ws (fun _ => a) fun _ => W).map fun p =>
    ((p.1, p.2.1, p.2.2.1), p.2.2.2)).congr fun _ => rfl

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp
  ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [NeZero q] in
/-- The accumulator that a kind's first certificate folds is computed within the calls of its
tree's root. -/
theorem computes_startAcc (kind : CircuitKind) :
    Computes ((R.steps kind).acc.rootCalls rt (R.steps kind).accHeight)
      fun O : Block (ZMod q) rt cp → Block (ZMod q) rt cp => R.startAcc O kind :=
  ((computes_treeCommit (ν := ν) (R.steps kind).acc (R.steps kind).accHeight
    (R.steps kind).coords 0).map fun root =>
      ((⟨root, dummyClaim (R.steps kind).step.system⟩ : R.Acc kind),
        (dummyWitness : R.Word))).congr fun _ => rfl

omit [NeZero q] in
/-- **The certifier `honestCertifier` computes each certificate within `proveCalls`.** -/
theorem computes_honestCertifier (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (haF : ∀ kind, 2 ≤ (R.steps kind).fresh.arity)
    (haA : ∀ kind, 2 ≤ (R.steps kind).acc.arity)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) (kind : CircuitKind)
    (xs : Fin (R.steps kind).fresh.width → X.Pub)
    (ws : Fin (R.steps kind).fresh.width → Fin (2 ^ ℓz) → ZMod q) (a : R.Acc kind)
    (W : R.Word) :
    Computes ((R.steps kind).proveCalls rt)
      fun O : Block (ZMod q) rt cp → Block (ZMod q) rt cp =>
        (R.honestCertifier O C₀).certify kind xs ws a W :=
  (R.steps kind).computes_honestCertificate hr (hw kind) (hmid kind) (haF kind) (haA kind) C₀ xs
    ws a W

section Run

variable {e b : ℕ} (G : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → R.Certifier)
  (hS : ∀ kind, Computes e fun O : Block (ZMod q) rt cp → Block (ZMod q) rt cp =>
    R.startAcc O kind)
  (hG : ∀ kind xs ws a W, Computes b fun O => (G O).certify kind xs ws a W)

omit [NeZero q] in
include hS hG in
/-- A book's certificate over given step instances is computed within `e + b` calls. -/
theorem computes_certify {kind : CircuitKind} (book : R.Book kind)
    (set : List (X.Pub × (Fin (2 ^ ℓz) → ZMod q))) :
    Computes (e + b) fun O => book.certify (G O) O set :=
  ((hS kind).bind fun start =>
    (hG kind (family _ (set.map Prod.fst) 0) (family _ (set.map Prod.snd) 0)
      (book.acc.getD start).1 (book.acc.getD start).2).map fun found =>
        ((found.1, ⟨[], some (R.certNew found.1, found.2), book.exports ++ [found.1]⟩) :
          R.Cert kind × R.Book kind)).congr fun _ => rfl

variable [Fact (NonSquare q r)] [NeZero N] (H : TwoSlot.Prover X.shape)
  (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)

omit [Fact (NonSquare q r)] [NeZero N] in
include hS hG in
/-- The exported statement, the books and the circuit's certificates of one fold are computed
within `e + b` calls. -/
theorem computes_fold (ps : R.ProverState) :
    Computes (e + b) fun O => (R.fold (G O) O ps, R.foldCert (G O) D O ps) := by
  cases h : ps.running.1.schedule.kind X.cap with
  | light =>
    exact ((Computes.const
      ((R.blankStmt, Function.update ps.book ps.running.1.schedule.previous
        ⟨(ps.book ps.running.1.schedule.previous).pending ++
            [R.entryOf ps.running.1.schedule.previous ps.z],
          (ps.book ps.running.1.schedule.previous).acc,
          (ps.book ps.running.1.schedule.previous).exports⟩), D)).mono (Nat.zero_le _)).congr
      fun O => by simp only [fold, foldCert, h]
  | refresh =>
    exact ((R.computes_certify G hS hG (ps.book ps.running.1.schedule.previous)
      ((ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z])).map fun found =>
          ((R.stmt found.1, Function.update ps.book ps.running.1.schedule.previous found.2),
            Function.update D ps.running.1.schedule.previous found.1)).congr
      fun O => by simp only [fold, foldCert, h]

include hS hG in
/-- One step of the honest prover is computed within `e + b` calls. -/
theorem computes_advanceWith (z0 : X.shape.State) (i : ℕ) (ps : R.ProverState)
    (ω : X.shape.Witness) :
    Computes (e + b) fun O => R.advanceWith H (G O) lay D O z0 i ps ω :=
  ((R.computes_fold G hS hG D ps).map fun p =>
    ((⟨X.F ps.zi ω,
      ((R.latticeFold H ps).2.1, R.next ps.running.1 ps.running.2 ps.fresh p.1.1),
      (R.latticeFold H ps).2.2,
      (R.commit (ps.running.1.schedule.kind X.cap)
        ((lay p.2 (ps.running.1.schedule.kind X.cap)).write
          ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω, ((R.latticeFold H ps).1, p.1.1)⟩
          ⟨X.F ps.zi ω,
            ((R.latticeFold H ps).2.1, R.next ps.running.1 ps.running.2 ps.fresh p.1.1),
            R.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω,
              ((R.latticeFold H ps).2.1,
                R.next ps.running.1 ps.running.2 ps.fresh p.1.1)⟩⟩)).1,
      (R.commit (ps.running.1.schedule.kind X.cap)
        ((lay p.2 (ps.running.1.schedule.kind X.cap)).write
          ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω, ((R.latticeFold H ps).1, p.1.1)⟩
          ⟨X.F ps.zi ω,
            ((R.latticeFold H ps).2.1, R.next ps.running.1 ps.running.2 ps.fresh p.1.1),
            R.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω,
              ((R.latticeFold H ps).2.1,
                R.next ps.running.1 ps.running.2 ps.fresh p.1.1)⟩⟩)).2,
      (lay p.2 (ps.running.1.schedule.kind X.cap)).write
        ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω, ((R.latticeFold H ps).1, p.1.1)⟩
        ⟨X.F ps.zi ω,
          ((R.latticeFold H ps).2.1, R.next ps.running.1 ps.running.2 ps.fresh p.1.1),
          R.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω,
            ((R.latticeFold H ps).2.1,
              R.next ps.running.1 ps.running.2 ps.fresh p.1.1)⟩⟩,
      p.1.2⟩ : R.ProverState))).congr fun _ => rfl

include hS hG in
/-- The steps on `ωs` are computed within `e + b` calls each. -/
theorem computes_runWith (z0 : X.shape.State) :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
      Computes (ωs.length * (e + b)) fun O => R.runWith H (G O) lay D O z0 i ps ωs
  | [], _, ps => ((Computes.const ps).mono (Nat.zero_le _)).congr fun _ => rfl
  | ω :: ωs, i, ps =>
    (((R.computes_advanceWith G hS hG H lay D z0 i ps ω).bind fun next =>
      computes_runWith z0 ωs (i + 1) next).mono (by
        rw [List.length_cons, Nat.succ_mul]
        omega)).congr fun _ => rfl

omit [Fact (NonSquare q r)] [NeZero N] in
include hS hG in
/-- The certificate part of the honest final proof is computed within `2 (e + b)` calls. -/
theorem computes_final (ps : R.ProverState) :
    Computes (e + b + (e + b)) fun O => R.final (G O) O ps := by
  have tail : ∀ kind, Computes (e + b) fun O =>
      ((if R.tailSet ps kind = [] then none
        else some ((ps.book kind).certify (G O) O (R.tailSet ps kind)).1 :
          Option (R.Cert kind)),
        (if R.tailSet ps kind = [] then (ps.book kind).acc
          else ((ps.book kind).certify (G O) O (R.tailSet ps kind)).2.acc :
            Option (R.Acc kind × R.Word))) := fun kind => by
    by_cases h : R.tailSet ps kind = []
    · exact ((Computes.const (none, (ps.book kind).acc)).mono (Nat.zero_le _)).congr fun O => by
        simp only [h, ite_true]
    · exact ((R.computes_certify G hS hG (ps.book kind) (R.tailSet ps kind)).map fun found =>
        (some found.1, found.2.acc)).congr fun O => by simp only [h, ite_false]
  refine (((tail .light).pair (tail .refresh)).map fun p =>
    (⟨fun kind => (ps.book kind).pending.map Prod.fst,
      fun kind => match kind with
        | .light => p.1.1
        | .refresh => p.2.1,
      fun kind => match kind with
        | .light => p.1.2
        | .refresh => p.2.2⟩ : R.Final)).congr fun O => ?_
  show (⟨_, _, _⟩ : R.Final) = ⟨_, _, _⟩
  congr 1 <;> funext kind <;> cases kind <;> rfl

include hS hG in
/-- **The honest deployed final proof of a run of `n` steps is computed within `(n + 1) (e + b)`
calls**, for a certifier whose certificates are computed within `b` calls and trees whose roots
are computed within `e`. -/
theorem computes_proveWith (z0 : X.shape.State) (ωs : List X.shape.Witness) :
    Computes ((ωs.length + 1) * (e + b)) fun O => R.proveWith H (G O) lay D O z0 ωs := by
  cases ωs with
  | nil => exact ((Computes.const none).mono (Nat.zero_le _)).congr fun _ => rfl
  | cons ω ωs =>
    exact (((R.computes_runWith G hS hG H lay D z0 ωs 1 (R.firstWith H lay D z0 ω)).bind
      fun ps => (R.computes_final G hS hG ps).map fun f =>
        some (⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
          ((R.latticeFold H ps).2.2, f)⟩ :
            FinalProof R.types (Slots X.shape.AccWitness × R.Final))).mono (by
              rw [List.length_cons]
              ring_nf
              omega)).congr fun _ => rfl

include hS hG in
/-- **The honest ideal final proof of a run of `n` steps is computed within `(n + 1) (e + b)`
calls**, under the hypotheses of `computes_proveWith`. -/
theorem computes_proveIdealWith (z0 : X.shape.State) (ωs : List X.shape.Witness) :
    Computes ((ωs.length + 1) * (e + b)) fun O => R.proveIdealWith H (G O) lay D O z0 ωs := by
  cases ωs with
  | nil => exact ((Computes.const none).mono (Nat.zero_le _)).congr fun _ => rfl
  | cons ω ωs =>
    exact (((R.computes_runWith G hS hG H lay D z0 ωs 1 (R.firstWith H lay D z0 ω)).bind
      fun ps => (R.computes_final G hS hG ps).map fun f =>
        some (⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
          ((R.latticeFold H ps).2.2, f.withExports R fun kind => (ps.book kind).exports)⟩ :
            FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal))).mono (by
              rw [List.length_cons]
              ring_nf
              omega)).congr fun _ => rfl

end Run

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
