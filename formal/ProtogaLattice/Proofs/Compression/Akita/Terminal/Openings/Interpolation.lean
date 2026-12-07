import ProtogaLattice.Implementation.Compression.Akita.Root.ScalarTree
import ProtogaLattice.Proofs.Compression.Akita.Tensor.Polynomial
import ProtogaLattice.Implementation.Compression.Akita.Tensor.Sources

/-!
# Backward interpolation on a checked terminal scalar tree

Akita Lemma 10.28 (ePrint 2026/1983). The supplied tree has at least three distinct children per
round and the same two-coefficient message at every shared challenge prefix. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInterpolation

open CompressedArgument AkitaTerminalPacking AkitaTerminalCheck AkitaTerminalSources
open AkitaTerminalReplay AkitaTensorSources AkitaScalarTree RoK
attribute [local instance] Circuit.fact_nonSquare_v1

theorem same_replay {u : Entrance} {r s : ScalarReplay} (a : r.ReadFrom u) (b : s.ReadFrom u) : r = s := by
  cases r with | mk p raw n rest eta t =>
    cases s with | mk p' raw' n' rest' eta' t' =>
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (a.partials.symm.trans b.partials))
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (a.nonce.symm.trans b.nonce))
      cases Option.some.inj (a.challenge.symm.trans b.challenge)
      cases Option.some.inj (a.rounds.symm.trans b.rounds)
      rfl

def Path (T : ChallengeTree E 16) := {r : Fin 16 → E // T.IsPath r}

structure Branches (T : ChallengeTree E 16) (s : Strategy 16) (leaves : Path T → Family)
    (tail : Fin 16 → E) (eta input : E) : Prop where
  branching : ∀ i pre, 2 < (T i pre).card
  tailPoint : ∀ r, (anchor (leaves r)).pre.openingPoint.tail = List.ofFn tail
  replay : ∀ r, ∃ v : ScalarReplay, v.ReadFrom (anchor (leaves r)).entry ∧
    v.eta = eta ∧ v.input = input ∧ v.point = List.ofFn r.val ∧
    v.trace.rounds.map (fun t => (t.body,t.challenge)) = steps s r.val

noncomputable def integrand (tail : Fin 16 → E) (eta : E) (source : Fin 5 → Z) :=
  AkitaTensorPolynomial.polynomial tail eta * AkitaTensorPolynomial.sourcePoly source

theorem backward_at_leaves (T : ChallengeTree E 16) (s : Strategy 16) (leaves : Path T → Family)
    (tail : Fin 16 → E) (eta input : E) (branches : Branches T s leaves tail eta input)
    (A : Matrix) (source : Fin 5 → Z)
    (reads : ∀ r, eor (anchor (leaves r)).entry = some (anchor (leaves r)).prepared)
    (opens : ∀ r, opensAt (leaves r) A source) : input = cubeSum (integrand tail eta source) := by
  apply backward s input T branches.branching
  · intro i
    exact (MvPolynomial.degreeOf_mul_le ..).trans
      (add_le_add (AkitaTensorPolynomial.polynomial_degree ..) (AkitaTensorPolynomial.source_degree ..))
  intro path mem
  let l : Path T := ⟨path,mem⟩
  let u := anchor (leaves l)
  obtain ⟨x,ys,v,entry,_,read,_,_,out,eval⟩ := replay_evaluation u.entry u.prepared (reads l)
  obtain ⟨v',read',etaEq,inputEq,point,trace⟩ := branches.replay l
  cases same_replay read' read
  have eqTail : ys = List.ofFn tail := by
    have h := branches.tailPoint l
    change u.entry.predecessor.openingPoint.tail = _ at h
    rwa [entry,List.tail_cons] at h
  have check := (opens l).2.2
  change sourceTrace u.prepared source = u.prepared.target at check
  rw [← trace,← inputEq,← out,← check,eval,eqTail,etaEq,point]
  simp only [integrand,map_mul,AkitaTensorPolynomial.polynomial_eval,AkitaTensorPolynomial.source_eval]
  rfl

theorem verified (T : ChallengeTree E 16) (s : Strategy 16) (leaves : Path T → Family)
    (base : Path T) (tail : Fin 16 → E) (eta input : E) (budget : Nat)
    (branches : Branches T s leaves tail eta input)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      input = cubeSum (integrand tail eta (fun k => (leaves base k).block k))) := by
  obtain ⟨A,key,h⟩ := consistent base leaves budget checked shared fixedT tagT
  refine ⟨A,key,h.imp_right (Or.imp_right (Or.imp_right ?_))⟩
  exact backward_at_leaves T s leaves tail eta input branches A _
    (fun r => (checked r 0).left.2.1)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInterpolation
