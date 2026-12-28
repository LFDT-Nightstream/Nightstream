import tests.Whiteout.Verification

/-! # Three accepted scalar challenges at a fixed prefix -/

namespace Whiteout.Challenge
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh
open LinearOpening
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {V T : Type} [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T]

structure Prefix (V T : Type) [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T] where
  claim : Packet.Claim
  view : View E V T
  labels : ℕ → E
  bounds : Sigma.Bounds E V
  first : Sigma.First E (T × E)

variable (p : Prefix V T)

def response (c : E) (x : V) : Prop :=
  Sigma.Accepted (system p.view p.claim.query p.labels) p.bounds p.first c x

open scoped Classical in
def accepting (pool : Finset E) := pool.filter fun c => ∃ x, response p c x

theorem three {pool : Finset E} (many : 2 < (accepting p pool).card) :
    ∃ f : Fork p.view p.claim.query p.labels p.bounds, f.first = p.first := by
  classical
  obtain ⟨c,d,e,hc,hd,he,cd,ce,de⟩ := Finset.two_lt_card_iff.mp many
  obtain ⟨x,hx⟩ := (Finset.mem_filter.mp hc).2
  obtain ⟨y,hy⟩ := (Finset.mem_filter.mp hd).2
  obtain ⟨z,hz⟩ := (Finset.mem_filter.mp he).2
  exact ⟨⟨p.first,c,d,e,x,y,z,hx,hy,hz,cd,ce,de⟩, rfl⟩

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)

def Compatible (s : V) : Prop :=
  ¬Residual.cancelled p.claim.rows (p.view.pads s) p.labels ∧
  ∃ W : ℕ → ZMod Q, p.view.table s = RegisteredLanes.embedTable W ∧
    RegisteredGood r shape (Execution.draws p.claim.trace) (RegisteredLanes.embedTable W)
      (decode (p.claim.body.wire - p.view.pads s))

theorem two_or_execution {bs : Bytes} (pool : Finset E)
    (prepared : Packet.prepare (Execution.registration r shape) (Execution.coefficients r shape)
      bs = some p.claim)
    (lanes : PrivateLanes r)
    (binding : Sigma.Binding (system p.view p.claim.query p.labels) p.bounds) :
    (accepting p pool).card ≤ 2 ∨
    (∃ f : Fork p.view p.claim.query p.labels p.bounds, f.first = p.first ∧
      ¬Compatible p r shape (f.recover p.view p.claim.query p.labels p.bounds)) ∨
    ∃ W, r.Extracted W ∧ (r.FalseClaim → r.Collision W) := by
  classical
  by_cases few : (accepting p pool).card ≤ 2
  · exact Or.inl few
  obtain ⟨f,hf⟩ := three p (lt_of_not_ge few)
  by_cases h : Compatible p r shape (f.recover p.view p.claim.query p.labels p.bounds)
  · obtain ⟨noCancel, W, base, good⟩ := h
    obtain ⟨_, rows, last⟩ := (LinearOpening.extracted _ _ _ _ f binding noCancel).1
    rw [base] at last
    exact Or.inr (Or.inr ⟨W,Execution.extracted r shape prepared lanes W _ rows last good⟩)
  · exact Or.inr (Or.inl ⟨f,hf,h⟩)

theorem union_bound {m : ℕ} (pool : Finset E) (queries : Fin m → Prefix V T)
    (few : ∀ i, (accepting (queries i) pool).card ≤ 2) :
    (Finset.univ.biUnion fun i => accepting (queries i) pool).card ≤ m * 2 := by
  refine Finset.card_biUnion_le.trans ?_
  exact (Finset.sum_le_sum (fun i _ => few i)).trans (by simp)

end
end Whiteout.Challenge
