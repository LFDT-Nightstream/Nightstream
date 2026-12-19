import K30ChangeCompactCompile
import W24ShortRun
import W24AdaptivePass

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1350000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open Fresh24
open Fresh24.Factored.Small.Ideal.Pages (request)
attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Index := Fin 735
abbrev Answers := Index → TypedReply
abbrev Oracle (D : Deployment) (M : Type) := Point D M → TypedReply

structure Config (D : Deployment) (M Raw X : Type) where
  parse : Raw → Option X
  pages : X → Answers → ℕ → Word D M
  e : X → DigestValue
  t : X → DigestValue

structure Reading (X : Type) where
  packet : X
  answers : Answers
  e : DigestValue
  t : DigestValue

variable {D : Deployment} {M Raw X : Type} (cfg : Config D M Raw X)

noncomputable def address (x : X) (k : Index) (a : Answers) : Point D M :=
  masked (request maxStages (cfg.pages x a) k.val) (cfg.e x) (cfg.t x)

def Causal : Prop := ∀ x (i : Index) (a b : Answers),
  (∀ j : Index, j.val < i.val → a j = b j) → address cfg x i a = address cfg x i b

noncomputable def blocks (x : X) (a : Answers) : Atom × Stripe :=
  let last := cfg.pages x a 735
  (eOf last, tOf last)

noncomputable def inspect (x : X) : Adaptive.Run (Point D M) (fun _ => TypedReply) Answers :=
  Adaptive.Run.gather (Output := fun _ => TypedReply)
    (address cfg x) (fun _ _ v => v) (fun _ => Classical.arbitrary _)

noncomputable def ask (x : X) (a : Answers) : Experiment D M TypedReply (Option (Reading X)) :=
  .digest (.inl (blocks cfg x a).1) fun e =>
    .digest (.inr (blocks cfg x a).2) fun t => .done (some ⟨x, a, e, t⟩)

noncomputable def verify (raw : Raw) : Experiment D M TypedReply (Option (Reading X)) :=
  match cfg.parse raw with
  | none => .done none
  | some x => (inspect cfg x).challenges.follow (ask cfg x)

noncomputable def check (p : Experiment D M TypedReply Raw) :=
  p.follow (verify cfg)

theorem verify_bound (raw : Raw) : (verify cfg raw).Bound 735 2 := by
  unfold verify
  split
  · exact .done _ _ _
  · rename_i x _
    have h : (inspect cfg x).Bound 735 := Adaptive.Run.gather_bound ..
    exact Digest.Run.Bound.follow (r := 0) (s := 2) h.challenges
      fun _ => .digest _ _ _ _ fun _ => .digest _ _ _ _ fun _ => .done _ _ _

theorem check_bound {p : Experiment D M TypedReply Raw} (lim : p.Bound (2^20) (2^20)) :
    (check cfg p).Bound (2^20 + 735) (2^20 + 2) :=
  lim.follow (verify_bound cfg)

variable (p : Experiment D M TypedReply Raw) (fs : Oracle D M) (hash : Hash)
  {v : Reading X}

def Queried (u : Reading X) : Prop :=
  u.e = hash (.inl (blocks cfg u.packet u.answers).1) ∧
  u.t = hash (.inr (blocks cfg u.packet u.answers).2)

theorem original_read (found : (check cfg p).eval fs hash = some v) :
    cfg.parse (p.eval fs hash) = some v.packet ∧
    v.answers = (inspect cfg v.packet).run fs ∧ Queried cfg hash v := by
  rw [check, Digest.Run.eval_follow, verify] at found
  cases parsed : cfg.parse (p.eval fs hash) with
  | none => simp only [parsed, Digest.Run.eval] at found; contradiction
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
      ask, Digest.Run.eval, Option.some.injEq] at found
    subst v
    exact ⟨rfl, rfl, rfl, rfl⟩

theorem trace_found (found : (check cfg p).eval fs hash = some v) :
    (check cfg p).trace fs hash = p.trace fs hash ++
      ((inspect cfg v.packet).queries fs).map Sum.inl ++
      [.inr (.inl (blocks cfg v.packet v.answers).1), .inr (.inr (blocks cfg v.packet v.answers).2)] := by
  obtain ⟨parsed, observed, _⟩ := original_read cfg p fs hash found
  rw [check, Digest.Run.trace_follow, verify, parsed]
  simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges, Adaptive.Run.eval_challenges,
    ← observed, ask, Digest.Run.trace, List.append_assoc]

end
end ProtogaLattice.Akita.K30.Change.Compact

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.verify_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.check_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.original_read
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.trace_found
