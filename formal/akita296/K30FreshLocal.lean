import K30FreshObserved

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

abbrev Pcs (Root Proof Link : Type) := PCS.Commitment Root Proof Link
abbrev Slip (Root Proof Link : Type) := Receipt (PCS.Tag Root Link) (Proof × Proof)

structure Presentation where
  image : Image
  receipt : Slip Root Proof Link
  prior : Curve.State K m
  certificate : D.curve.Certificate
  next : Curve.State K m

abbrev Packet := Option (Presentation D)
abbrev Algorithm := Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Packet D)
abbrev Transcript (Root Proof Link K : Type) (m : ℕ) := List (Query Root Proof Link K m)
abbrev Extractor (Root Proof Link K : Type) (m : ℕ) :=
  Transcript Root Proof Link K m → Image → Slip Root Proof Link → Unmix.Vector

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key)

def request (o : Packet D) : Option (Request (PCS.Tag Root Link) (Proof × Proof)) :=
  o.map fun p => (p.image, p.receipt)

def extract [DecidableEq K] : Extractor Root Proof Link K m :=
  fun xs => Fresh.opener (scopedTest (PCS.test P) id) A (D.log xs)

variable (p : Presentation D)

def queries : List (PCS.Input Root Proof Link) := keys p.image p.receipt

def check : Prop :=
  admissible (scopedTest (PCS.test P) id) A p.image p.receipt ∧
    Compact.update D.curve D.address D.challenge p.prior (queries D p) p.certificate = some p.next

def accepts (view : Wire K m → K) : Prop := check D P id A p ∧ Curve.accepts view p.next

def step (M : Randomness K m) : Update (D.acc M) :=
  ⟨p.prior, queries D p, p.certificate, p.next⟩

def fixedConflict (view : Wire K m → K) : Prop :=
  let q := Curve.batch (queries D p) (keys_length p.image p.receipt)
  let y := Curve.honest D.address D.nodes D.samples view p.prior q
  D.curve.conflict y (Compact.targets p.prior) p.certificate

def agreementAt (view : Wire K m → K) : Prop :=
  let q := Curve.batch (queries D p) (keys_length p.image p.receipt)
  let y := Curve.honest D.address D.nodes D.samples view p.prior q
  D.curve.agreement y (D.challenge p.prior q p.certificate.root)
    p.certificate.root p.certificate.opening

theorem verify (h : H Root Proof Link) (M : Randomness K m)
    (ok : accepts D P id A p (D.oracle M h)) :
    fixedConflict D p (D.oracle M h) ∨ agreementAt D p (D.oracle M h) ∨
      Curve.accepts (D.oracle M h) p.prior ∧ paid h p.image p.receipt := by
  by_cases verified : Curve.accepts (D.oracle M h) p.prior ∧ paid h p.image p.receipt
  · exact .inr (.inr verified)
  have bad : Fresh.invalid (D.acc M) h (step D p M) :=
    ⟨ok.1.2, ok.2, fun old => verified ⟨old.1, (paid_iff h _ _).mpr old.2⟩⟩
  rcases D.invalid_report M h _ bad with ⟨_, conflict⟩ | ⟨_, equal⟩
  · exact .inl conflict
  · exact .inr (.inl equal)

variable {r : Change.Programs} (b : ChangeLane.Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (s : Seed)

def present (f : Fold D b c s) : Presentation D :=
  ⟨fun i => RqC.toRq (f.fresh.1 i), f.proof.2.1, f.running.2, f.proof.2.2, f.folded.2⟩

theorem accepted (f : Fold D b c s) (h : H Root Proof Link) (M : Randomness K m)
    (ok : f.Accepted (verifier D b c s) (relationsAt D b c s h M)) :
    accepts D (b.pcs s c) (s, c) (key (ChangeLane.app r s c) (List.ofFn s))
      (present D b c s f) (D.oracle M h) := by
  have valid := (accepted_iff (D.acc M) (scopedTest (PCS.test (b.pcs s c)) (s, c))
    (ChangeLane.app r s c) (List.ofFn s) (b.digest s c) (b.decode s c) f h).mp ok
  exact ⟨⟨valid.2.1, valid.2.2.1⟩, valid.2.2.2⟩

theorem reached_accepts (k : Fin 2) (t : Producer D b c s) (h : H Root Proof Link)
    (M : Randomness K m) (f : Fold D b c s) (hit : reached D b c s k t h M f) :
    accepts D (b.pcs s c) (s, c) (key (ChangeLane.app r s c) (List.ofFn s))
      (present D b c s f) (D.oracle M h) :=
  accepted D b c s f h M ((Lane.trial D b c s t h M).reached_accepted 2 k.val h f
    ((reached_iff D b c s k t h M f).mp hit)).2.2

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Pcs
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Slip
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Presentation
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Packet
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Algorithm
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Transcript
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Extractor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.request
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.extract
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.check
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.accepts
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.step
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.fixedConflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.agreementAt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.verify
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.present
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.accepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reached_accepts
