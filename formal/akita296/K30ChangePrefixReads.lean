import K30ChangePrefixPage

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Verifier
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable (d : Deployment) {ends : Ends} (f : File ends)

structure Answers (r : ℕ → Reply) : Prop where
  alpha : ∀ c : Fin 4, sample Reply (Fin 25 → E) (r (27*c.val)) = ((path d f).fresh c).alpha
  gamma : ∀ c : Fin 4, sample Reply E (r (27*c.val+1)) = ((path d f).fresh c).gamma
  fresh : ∀ c : Fin 4, ∀ i : Fin 25,
    sample Reply E (r (27*c.val+2+i.val)) = ((path d f).fresh c).rho i
  tau : sample Reply (Fin 4 → Base) (r 108) = (path d f).aggregate.tau
  weights : sample Reply (Challenges (d.plan.setup.argParams d.steps)) (r 109) =
    (path d f).aggregate.challenges
  rho : ∀ i : Fin f.arg.rounds.1.val, sample Reply E (r (110+i.val)) = (path d f).aggregate.rho i
  column : sample Reply (Fin 2 → E) (r 139) = (path d f).aggregate.column
  zeta : ∀ i : Fin f.arg.keyRounds.1.val, sample Reply E (r (140+i.val)) = (path d f).aggregate.zeta i

def Messages (a : Input) : Prop :=
  ∀ k, (page d f k).isSome → ∀ M : Type, ∀ [Nonempty M],
    a.recv M k 0 = (reader d).message M (page d f k) 0

variable {d f} {a : Input}

theorem frontReads (r : Answers d f a.reply) (m : Messages d f a) : FrontReads d f a where
  alpha c := by rw [Nat.zero_add]; exact r.alpha c
  gamma c := by rw [Nat.zero_add]; exact r.gamma c
  rho c i := by rw [Nat.zero_add]; exact r.fresh c i
  tau := r.tau
  names := by
    rw [m _ (by rfl)]
    exact (message_eq (namedStatement d (namedPage d f))).trans (names_eq d f)
  message c i := by
    rw [Nat.zero_add]
    have eq : page d f (27*c.val+2+i.val) = some (.inl (f.arg.fresh c i)) := by
      unfold page
      rw [dite_eq_left (by omega), dite_eq_left (by omega)]
      congr 4 <;> omega
    rw [m _ (by rw [eq]; rfl), eq]
    exact message_eq _

theorem postReads (r : Answers d f a.reply) (m : Messages d f a)
    (w : f.arg.rounds.1.val = 29) (t : f.arg.keyRounds.1.val = 25) :
    PostReads f.arg (path d f).aggregate a where
  weights := r.weights
  rho := r.rho
  column := r.column
  zeta := r.zeta
  witness i := by
    have eq : page d f (110+i.val) = some (.inr (.inr (.inl (f.arg.rounds.2 i)))) := by
      unfold page
      rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left (by omega)]
      simp only [Nat.add_sub_cancel_left, Fin.eta]
    rw [m _ (by rw [eq]; rfl), eq]
    exact message_eq _
  values := by
    have eq : page d f 139 =
        some (.inr (.inr (.inr (.inl (f.arg.witnessValue, f.arg.inverseValues, f.arg.keyPart))))) := by
      unfold page
      rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega), ite_eq_left rfl]
    rw [m _ (by rw [eq]; rfl), eq]
    exact message_eq f.arg.values
  key i := by
    have eq : page d f (140+i.val) = some (.inr (.inr (.inr (.inr (.inl (f.arg.keyRounds.2 i)))))) := by
      unfold page
      rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        ite_eq_right (by omega), dite_eq_left (by omega)]
      simp only [Nat.add_sub_cancel_left, Fin.eta]
    rw [m _ (by rw [eq]; rfl), eq]
    exact message_eq _
  final := by
    have eq : page d f 165 = some (.inr (.inr (.inr (.inr (.inr f.arg.keyValue))))) := by
      unfold page
      rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
        ite_eq_right (by omega), dite_eq_right (by omega), ite_eq_left rfl]
    rw [m _ (by rw [eq]; rfl), eq]
    exact message_eq _

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.frontReads
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.postReads
