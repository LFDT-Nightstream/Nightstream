import W24ByteProgram

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

open NightstreamFPrime.Spec.Compression.Akita
open Digest (Run)
open Digest.ByteOracle (Encoding encode mean empty encode_eval encode_trace)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {M K R D A B Seed : Type} (e : Encoding M)
  {limit : ℕ} (a : Producer Seed K R ByteArray D A limit) (verify : A → Run K R M D B)

section
variable [Fintype R] [Fintype D] [Fintype Seed]

def support : Finset ByteArray :=
  Finset.univ.biUnion fun s => Finset.univ.biUnion fun seed =>
    Digest.ByteOracle.reachable e (a.run s seed)

abbrev Coins := Seed × (↥(support e a) → D)

theorem covers (s : SetupVector) (seed : Seed) :
    Digest.ByteOracle.reachable e (a.run s seed) ⊆ support e a := by
  intro x hx
  simp only [support, Finset.mem_biUnion, Finset.mem_univ, true_and]
  exact ⟨s, seed, hx⟩
end

def play (s : SetupVector) (seed : Seed) : Run K R ByteArray D B :=
  (a.run s seed).follow fun x => encode e (verify x)

theorem returned (s : SetupVector) (seed : Seed) (fs : K → R) (hash : ByteArray → D) :
    (play e a verify s seed).eval fs hash =
      (verify ((a.run s seed).eval fs hash)).eval fs (hash ∘ e.pack) := by
  rw [play, Run.eval_follow, encode_eval]

theorem queries (s : SetupVector) (seed : Seed) (fs : K → R) (hash : ByteArray → D) :
    (play e a verify s seed).trace fs hash = (a.run s seed).trace fs hash ++
      ((verify ((a.run s seed).eval fs hash)).trace fs (hash ∘ e.pack)).map (Sum.map id e.pack) := by
  rw [play, Run.trace_follow, encode_trace]

theorem total {q d : ℕ} (s : SetupVector) (seed : Seed) (fs : K → R) (hash : ByteArray → D)
    (bound : ∀ x, (verify x).Bound q d) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((play e a verify s seed).trace fs hash).length + l.onlineOther < limit + 1 + q + d := by
  have cap := a.charged s seed fs hash
  have calls := (bound ((a.run s seed).eval fs hash)).total.length_le fs (hash ∘ e.pack)
  rw [queries, List.length_append, List.length_map]
  dsimp only at cap ⊢
  omega

variable [Fintype Seed] [Fintype (K → R)] [Fintype D]

def probability (bad : B → Prop) (s : SetupVector) : ℝ :=
  𝔼 seed : Seed, 𝔼 fs : K → R,
    mean fs (fun out => if bad out then 1 else 0) (play e a verify s seed) empty

end
end ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.covers
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.returned
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.total
