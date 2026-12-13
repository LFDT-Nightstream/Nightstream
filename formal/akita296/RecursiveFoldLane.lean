import RecursiveFold

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open Protocols.IVC AdaptiveFoldGame Circuit

attribute [local instance] fact_nonSquare_v1

variable {e n : ℕ} {Y : V1Lane e} (p : RunProof (ℓ₀ := 6) Y) (slots : Fin n → RunProof (ℓ₀ := 6) Y)

def incoming (Y : V1Lane e) (u : Y.types.Fresh) : Y.types.Digest :=
  fun j => u.2 (Fin.castAdd Y.dk.cs.w j)

def instances : Fin (n + 1) → Y.types.Fresh := Fin.snoc (fun i => (slots i).fresh) p.fresh

def link (i : Fin n) (slot : RunProof (ℓ₀ := 6) Y) : Prop :=
  slot.steps = 1 ∧ slot.z0 = 0 ∧ slot.zn = 0 ∧
    Y.scheme.out slot.fresh = incoming Y (instances p slots i.succ)

def Checked : Prop :=
  p.steps = n + 1 ∧ p.Pre ∧ ∀ i, (slots i).Pre (link p slots i)

def endpoint : HashInput Y.types := ⟨Y.ppElems, p.steps, p.z0, p.zn, p.running⟩

variable (w : Fin (n + 1) → Y.types.FreshWitness)

def Opened : Prop := ∀ i, FreshOK (ℓ₀ := 6) Y (instances p slots i) (w i)

theorem bounds (ok : Checked p slots) : n + 1 ≤ Y.L ∧ ∀ i, (slots i).steps = 1 ∧
    (slots i).running = laneInitAcc := by
  refine ⟨ok.1 ▸ ok.2.1.2.1, fun i => ?_⟩
  have h := ok.2.2 i
  exact ⟨h.2.2.1.1, h.2.2.2 h.2.2.1.1⟩

variable (lay : Y.Layout)

def read : Trace Y.types n := fun i => lay.read (Y.lay.decodeLaneC (w i))

theorem fresh (sound : Y.FPrimeSound lay) (u : Y.types.Fresh) (v : Y.types.FreshWitness)
    (valid : FreshOK (ℓ₀ := 6) Y u v) :
    let io := lay.read (Y.lay.decodeLaneC v)
    Y.scheme.Transition io.1 io.2 ∧ io.1.iteration + 1 < Params.v1Modulus ∧
      Y.scheme.out u = io.2.x ∧ incoming Y u = Y.scheme.hash io.1.prior := by
  obtain ⟨tr, out, prior, bound⟩ := sound _ (pubZC_zero Y.lay Y.dk.cs u.2 v) valid.2.2
  have eq : lay.read (pubZC Y.lay Y.dk.cs u.2 v) = lay.read (Y.lay.decodeLaneC v) :=
    lay.read_priv _ _ fun j hj => by simp only [pubZC, hj, Bool.false_eq_true, ite_false]
  rw [eq] at tr out prior bound
  have pub := pubOf_pubZC Y.lay Y.dk.cs Y.dk.two_w_lt u.2 v
  exact ⟨tr, bound, funext fun j => (congrFun pub _).symm.trans (congrFun out j),
    funext fun j => (congrFun pub _).symm.trans (congrFun prior j)⟩

theorem linked (sound : Y.FPrimeSound lay) (ok : Checked p slots) (opened : Opened p slots w)
    (i : Fin (n + 1)) :
    let t := read w lay
    Y.scheme.hash (t.actual i) = Y.scheme.hash (t.expected (endpoint p) i) := by
  have one := fresh lay sound _ _ (opened i)
  refine one.1.2.2.1.symm.trans (one.2.2.1.symm.trans ?_)
  induction i using Fin.lastCases with
  | last =>
    rw [instances, Fin.snoc_last, Trace.expected, Fin.snoc_last]
    exact ok.2.1.2.2.1
  | cast i =>
    rw [instances, Fin.snoc_castSucc, Trace.expected, Fin.snoc_castSucc]
    exact (ok.2.2 i).2.2.1.2.2.2.trans (fresh lay sound _ _ (opened i.succ)).2.2.2

def equal (Y : V1Lane e) : DecidableEq (HashInput Y.types) := fun a b =>
  if h : a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      laneAccElems 2 a.running = laneAccElems 2 b.running then
    .isTrue (by
      obtain ⟨key, it, start, finish, acc⟩ := h
      have run := laneAccElems_injective acc
      cases a
      cases b
      exact HashInput.mk.injEq .. |>.mpr ⟨key, it, start, finish, run⟩)
  else .isFalse fun eq => h (eq ▸ ⟨rfl, rfl, rfl, rfl, rfl⟩)

def report : Option SpongePair :=
  let t := read w lay
  (t.mismatch (endpoint p) (Y.schemeWithEquality (equal Y))).map fun i =>
    spongePair Y (t.actual i) (t.expected (endpoint p) i)

theorem match_all (none : report p w lay = Option.none) :
    ∀ i, (read w lay).actual i = (read w lay).expected (endpoint p) i :=
  (Trace.mismatch_none _ _ _).mp (Option.map_eq_none_iff.mp none)

theorem valid {P : Type} (d : P) (sound : Y.FPrimeSound lay) (ok : Checked p slots)
    (opened : Opened p slots w) (none : report p w lay = Option.none) :
    (Extraction.history (read w lay).witnesses).Valid Y.scheme
      (Y.relations v1LaneGamma 1 Params.v1.chainMSIS lay) (p.claim d) :=
  Trace.history _ (endpoint p) Y.scheme ok.1
    (fun i => (fresh lay sound _ _ (opened i)).1) (match_all p w lay none)

theorem collision (sponge : Y.sponge = Duplex.v1) (params : Y.params = Params.v1.words)
    (width : Y.dk.cs.w = 4) (state : Y.zw = 4) (cap : Y.L = 64)
    (sound : Y.FPrimeSound lay) (ok : Checked p slots) (opened : Opened p slots w)
    (pair : SpongePair) (hit : report p w lay = some pair) : pair.Wins := by
  obtain ⟨i, mismatch, rfl⟩ := Option.map_eq_some_iff.mp hit
  refine spongePair_wins Y sponge params width state _ _ (fresh lay sound _ _ (opened i)).2.1 ?_
    (Trace.mismatch_some _ _ _ _ mismatch) (linked p slots w lay sound ok opened i)
  induction i using Fin.lastCases with
  | last =>
    rw [Trace.expected, Fin.snoc_last]
    exact (ok.2.1.2.1.trans_eq cap).trans_lt (by decide)
  | cast i =>
    rw [Trace.expected, Fin.snoc_castSucc]
    exact Nat.lt_of_succ_lt (fresh lay sound _ _ (opened i.succ)).2.1

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.linked
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.valid
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.collision
