import K30ChangeKnowledge
import K30ChangeWork
import K30Seeded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Seed := K30.Seeded.Seed

structure Programs where
  cols : ℕ
  room : 4 + 4 < 2 ^ cols
  block : Fin 4 → Circuit.Block Params.v1Modulus 4
  spans : Fin 4 → List Span
  fits : ∀ c, Circuit.V1LaneFits room (block c) (spans c)

def Programs.deploy (r : Programs) (a : Seed) : Deployment :=
  ⟨List.ofFn a, r.cols, r.room, r.block, r.spans, r.fits⟩

variable (r : Programs) (X Msg Tape : Type)

abbrev Producer := ∀ a, Family (r.deploy a) X Msg Tape
abbrev Filter := ∀ a, PublicState (r.deploy a) X → Prop
abbrev Trial := ∀ a, Event (r.deploy a) Msg Tape
abbrev Log (a : Seed) := List (Key (r.deploy a) Msg × Packet.Word (Fq2 Memory.fieldModulus 2))

variable {X Msg Tape} (p : Producer r X Msg Tape) (a : Seed) (s : Supply) (z : Tape)
  (t : Coins (r.deploy a) Msg)

def logOf {I V O : Type} (q : OracleComp I V O) (o : I → V) :=
  (q.queries o).map fun k => (k, o k)

noncomputable def observed : Log r Msg a := logOf (p a s z) t.1

def Bounded : Prop := ∀ seed setup tape, (p seed setup tape).QueryBound queries

theorem observed_le (h : Bounded r p) : (observed r p a s z t).length ≤ queries := by
  rw [observed, logOf, List.length_map]
  exact (h a s z).queries_length_le _

theorem same_output (t' : Coins (r.deploy a) Msg)
    (same : observed r p a s z t = observed r p a s z t') :
    original (r.deploy a) (p a s z) t = original (r.deploy a) (p a s z) t' := by
  apply Eq.symm
  apply OracleComp.run_congr
  intro k hk
  have mem : (k, t.1 k) ∈ observed r p a s z t := List.mem_map.mpr ⟨k, hk, rfl⟩
  rw [same] at mem
  obtain ⟨j, _, eq⟩ := List.mem_map.mp mem
  exact (congrArg Prod.snd eq).symm.trans (congrArg t'.1 (congrArg Prod.fst eq))

variable [Finite Msg] [Fintype Tape]

def mean (e : Trial r Msg Tape) : ℝ := 𝔼 seed, chance (r.deploy seed) (e seed)

theorem mean_mono {u v : Trial r Msg Tape} (h : ∀ b y w o, u b y w o → v b y w o) :
    mean r u ≤ mean r v := Finset.expect_le_expect fun b _ => mono _ (h b)

theorem mean_union (u v : Trial r Msg Tape) :
    mean r (fun b y w o => u b y w o ∨ v b y w o) ≤ mean r u + mean r v := by
  rw [mean, mean, mean, ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun b _ => union _ (u b) (v b)

theorem mean_any {ι : Type} [Fintype ι] (u : ι → Trial r Msg Tape) :
    mean r (fun b y w o => ∃ i, u i b y w o) ≤ ∑ i, mean r (u i) := by
  simp only [mean, ← Finset.expect_sum_comm]
  exact Finset.expect_le_expect fun b _ => union_fin _ (fun i => u i b)

end
end ProtogaLattice.Akita.K30.Change

#audit_axioms ProtogaLattice.Akita.K30.Change.Programs.deploy
#audit_axioms ProtogaLattice.Akita.K30.Change.observed
#audit_axioms ProtogaLattice.Akita.K30.Change.observed_le
#audit_axioms ProtogaLattice.Akita.K30.Change.same_output
#audit_axioms ProtogaLattice.Akita.K30.Change.mean
#audit_axioms ProtogaLattice.Akita.K30.Change.mean_mono
#audit_axioms ProtogaLattice.Akita.K30.Change.mean_union
#audit_axioms ProtogaLattice.Akita.K30.Change.mean_any
