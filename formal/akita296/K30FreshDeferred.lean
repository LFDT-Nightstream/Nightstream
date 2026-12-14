import ProtogaLattice.Spec.IVC.Scheme.Construction2
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Protocols.IVC.Deferred

structure Gate (T : Types) where
  Acc : Type
  Certificate : Type
  Evidence : Type
  Query : Type
  empty : Acc
  replay : T.Key → T.Fresh → Certificate → Option (List Query)
  reduce : Acc → List Query → Evidence → Option Acc

variable {T : Types} (g : Gate T)

def types : Types := { T with
  Running := T.Running × g.Acc
  Proof := T.Proof × g.Certificate × g.Evidence }

variable (S : Scheme T) (digest : HashInput (types g) → T.Digest)

noncomputable def scheme : Scheme (types g) where
  key := S.key
  default := (S.default, g.empty)
  step := S.step
  valid := S.valid
  out := S.out
  hash := digest
  decEq := Classical.typeDecidableEq _
  verify k i u v p := do
    let y ← S.verify k i u.1 v p.1
    let qs ← g.replay k v p.2.1
    let b ← g.reduce u.2 qs p.2.2
    return (y, b)

variable (R : Relations T) (D : g.Acc → Prop)
  (parse : T.FreshWitness → Input (types g) × Output (types g))

def relations : Relations (types g) where
  running n u w := R.running n u.1 w ∧ D u.2
  fresh u w := R.fresh u w ∧
    (scheme g S digest).Transition (parse w).1 (parse w).2 ∧ S.out u = (parse w).2.x
  read := parse
  breaks := R.breaks

def project (f : FoldClaim (types g)) : FoldClaim T :=
  ⟨f.folds, f.running.1, f.fresh, f.proof.1, f.folded.1, f.witness⟩

def Attack (truth : g.Query → Prop) (a : g.Acc) (qs : List g.Query)
    (e : g.Evidence) (b : g.Acc) : Prop :=
  g.reduce a qs e = some b ∧ D b ∧ ¬ (D a ∧ ∀ q ∈ qs, truth q)

variable (f : FoldClaim (types g)) (truth : g.Query → Prop)

theorem circuitSound :
    (scheme g S digest).CircuitSound (relations g S digest R D parse) :=
  fun _ _ h => h.2

theorem verify_iff (k : T.Key) (i : ℕ) (u : (types g).Running) (v : T.Fresh)
    (p : (types g).Proof) (b : (types g).Running) :
    (scheme g S digest).verify k i u v p = some b ↔
      S.verify k i u.1 v p.1 = some b.1 ∧
        ∃ qs, g.replay k v p.2.1 = some qs ∧ g.reduce u.2 qs p.2.2 = some b.2 := by
  rcases b with ⟨y, a⟩
  cases hv : S.verify k i u.1 v p.1 with
  | none => simp [scheme, hv]
  | some z =>
    cases hr : g.replay k v p.2.1 with
    | none => simp [scheme, hv, hr]
    | some qs =>
      cases hb : g.reduce u.2 qs p.2.2 with
      | none => simp [scheme, hv, hr, hb]
      | some b =>
        simp [scheme, hv, hr, hb]
        change some (z, b) = some (y, a) ↔ _
        simp

theorem split (h : f.Accepted (scheme g S digest) (relations g S digest R D parse)) :
    (project g f).Accepted S R ∧
    ∃ qs, g.replay S.key f.fresh f.proof.2.1 = some qs ∧
      (Attack g D truth f.running.2 qs f.proof.2.2 f.folded.2 ∨
        D f.running.2 ∧ ∀ q ∈ qs, truth q) := by
  obtain ⟨hv, hw, hd⟩ := h
  obtain ⟨old, qs, replay, reduce⟩ := (verify_iff g S digest _ _ _ _ _ _).mp hv
  exact ⟨⟨old, hw⟩, qs, replay, or_iff_not_imp_right.mpr fun bad => ⟨reduce, hd, bad⟩⟩

theorem lift_pair_iff (W : T.RunningWitness) (w : T.FreshWitness) :
    f.Extracted (relations g S digest R D parse) (.inl (W, w)) ↔
      (project g f).Extracted R (.inl (W, w)) ∧ D f.running.2 ∧
      (scheme g S digest).Transition (parse w).1 (parse w).2 ∧ S.out f.fresh = (parse w).2.x := by
  constructor
  · rintro ⟨⟨hw, prior⟩, fresh, checked⟩
    exact ⟨⟨hw, fresh⟩, prior, checked⟩
  · rintro ⟨⟨hw, fresh⟩, prior, checked⟩
    exact ⟨⟨hw, prior⟩, fresh, checked⟩

theorem complete (old : (project g f).Accepted S R) (qs : List g.Query)
    (hq : g.replay S.key f.fresh f.proof.2.1 = some qs)
    (hb : g.reduce f.running.2 qs f.proof.2.2 = some f.folded.2)
    (hd : D f.folded.2) :
    f.Accepted (scheme g S digest) (relations g S digest R D parse) :=
  ⟨(verify_iff g S digest _ _ _ _ _ _).mpr ⟨old.1, qs, hq, hb⟩, old.2, hd⟩

variable (inp : Input (types g)) (out : Output (types g))

theorem base_iff (zero : inp.iteration = 0) :
    (scheme g S digest).Transition inp out ↔
      S.valid inp.zi inp.witness ∧ out.zNext = S.step inp.zi inp.witness ∧
      out.x = digest (inp.next out) ∧ inp.zi = inp.z0 ∧
      out.runningNext = (S.default, g.empty) := by
  simp [Scheme.Transition, zero, scheme]

theorem positive_iff (pos : 0 < inp.iteration) :
    (scheme g S digest).Transition inp out ↔
      S.valid inp.zi inp.witness ∧ out.zNext = S.step inp.zi inp.witness ∧
      out.x = digest (inp.next out) ∧ S.out inp.fresh = digest inp.prior ∧
      S.verify inp.key (inp.iteration - 1) inp.running.1 inp.fresh inp.proof.1 =
        some out.runningNext.1 ∧
      ∃ qs, g.replay inp.key inp.fresh inp.proof.2.1 = some qs ∧
        g.reduce inp.running.2 qs inp.proof.2.2 = some out.runningNext.2 := by
  simp only [Scheme.Transition, Nat.ne_of_gt pos, pos, false_and, false_or, true_and]
  exact and_congr_right fun _ => and_congr_right fun _ =>
    and_congr_right fun _ => and_congr_right fun _ =>
      verify_iff g S digest inp.key _ inp.running inp.fresh inp.proof out.runningNext

structure Packet (P : Type) where
  running : (types g).Running
  fresh : T.Fresh
  decider : P

variable {P : Type} (check : ℕ → (types g).Running → T.Fresh → P → Prop)

def terminal (n : ℕ) (u : (types g).Running) (v : T.Fresh) (p : P) : Prop :=
  D u.2 ∧ check n u v p

def accepts (n : ℕ) (z₀ z : T.State) (p : Packet g P) : Prop :=
  0 < n ∧ S.out p.fresh = digest ⟨S.key, n, z₀, z, p.running⟩ ∧
    D p.running.2 ∧ check n p.running p.fresh p.decider

theorem acceptsSplit_iff (n : ℕ) (z₀ z : T.State) (p : Packet g P) (unused : (types g).Proof) :
    (scheme g S digest).AcceptsSplit (terminal g D check)
      ⟨n, z₀, z, some ⟨p.running, p.fresh, unused, p.decider⟩⟩ ↔
      accepts g S digest D check n z₀ z p := Iff.rfl

theorem terminal_binding (n : ℕ) (z₀ z : T.State) (p : Packet g P)
    (accepted : accepts g S digest D check n z₀ z p) (w : T.FreshWitness)
    (fresh : (relations g S digest R D parse).fresh p.fresh w)
    (unused : (types g).Proof) :
    let expected : HashInput (types g) := ⟨S.key, n, z₀, z, p.running⟩
    let actual := (parse w).1.next (parse w).2
    expected = actual ∨
      Extraction.Valid (scheme g S digest) (relations g S digest R D parse)
        ⟨n, z₀, z, some ⟨p.running, p.fresh, unused, p.decider⟩⟩
        (.collision expected actual) := by
  intro expected actual
  obtain ⟨_, transition, carried⟩ := fresh
  apply or_iff_not_imp_left.mpr
  exact fun ne => ⟨ne, accepted.2.1.symm.trans (carried.trans transition.2.2.1)⟩

theorem first_call (zero : inp.iteration = 0) (key : inp.key = S.key)
    (transition : (scheme g S digest).Transition inp out)
    (v : T.Fresh) (carried : S.out v = out.x) (p : P) :
    accepts g S digest D check 1 inp.z0 out.zNext ⟨out.runningNext, v, p⟩ ↔
      D g.empty ∧ check 1 (S.default, g.empty) v p := by
  obtain ⟨_, _, hx, _, base⟩ := (base_iff g S digest inp out zero).mp transition
  have bound : S.out v = digest ⟨S.key, 1, inp.z0, out.zNext, out.runningNext⟩ := by
    rw [carried, hx]
    simp [Input.next, key, zero]
  simp only [accepts, bound, Nat.zero_lt_one, true_and, base]

theorem first_fold (one : inp.iteration = 1) (initial : inp.running = (S.default, g.empty)) :
    (scheme g S digest).Transition inp out ↔
      S.valid inp.zi inp.witness ∧ out.zNext = S.step inp.zi inp.witness ∧
      out.x = digest (inp.next out) ∧
      S.out inp.fresh = digest ⟨inp.key, 1, inp.z0, inp.zi, (S.default, g.empty)⟩ ∧
      S.verify inp.key 0 S.default inp.fresh inp.proof.1 = some out.runningNext.1 ∧
      ∃ qs, g.replay inp.key inp.fresh inp.proof.2.1 = some qs ∧
        g.reduce g.empty qs inp.proof.2.2 = some out.runningNext.2 := by
  rw [positive_iff g S digest inp out (by omega)]
  simp [Input.prior, one, initial]

#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.Gate
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.types
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.scheme
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.relations
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.project
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.Attack
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.circuitSound
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.verify_iff
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.split
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.lift_pair_iff
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.complete
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.base_iff
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.positive_iff
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.Packet
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.terminal
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.accepts
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.acceptsSplit_iff
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.terminal_binding
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.first_call
#audit_axioms ProtogaLattice.Protocols.IVC.Deferred.first_fold

end ProtogaLattice.Protocols.IVC.Deferred
