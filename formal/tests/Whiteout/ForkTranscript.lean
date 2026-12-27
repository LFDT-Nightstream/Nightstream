import tests.Whiteout.ForkPacket

/-! # Accepted reruns with the same prefix and distinct challenges -/

namespace Whiteout.FiatShamir

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Forking OracleLabel Function
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

def label (ω : Oracle) (k : Key) := (raw (ω k)).2.2

variable {d : ℕ} (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
  (native : Oracle → Execution.Native) (t : Prover)

structure Checked (ω : Oracle) (k : Key) where
  claim : Packet.Claim
  record : Chunk 241
  verified : Execution.Accepted r shape (native ω) (t.run ω) claim record
  site : some (address claim) = k
  work : (raw (ω k)).1 = false

def rerun (ω : Oracle) (k : Key) (a : Reply) := update ω k a

structure Three {n : ℕ} (p : Coins n) (k : Key) (i j : Fin n) where
  first : Checked r shape native t p.1 k
  second : Checked r shape native t (rerun p.1 k (p.2 i)) k
  third : Checked r shape native t (rerun p.1 k (p.2 j)) k
  ab : label p.1 k ≠ label (rerun p.1 k (p.2 i)) k
  ac : label p.1 k ≠ label (rerun p.1 k (p.2 j)) k
  bc : label (rerun p.1 k (p.2 i)) k ≠ label (rerun p.1 k (p.2 j)) k

variable {r shape native t} {ω ν : Oracle} {k : Key} {n : ℕ} {p : Coins n} {i j : Fin n}

def Checked.vector (a : Checked r shape native t ω k) :=
  embedded (label ω k) a.claim.body.payload.sigma.lift

theorem Checked.prefix (a : Checked r shape native t ω k) (b : Checked r shape native t ν k) :
    Execution.SamePrefix a.claim b.claim :=
  same_prefix (Option.some.inj (a.site.trans b.site.symm))

theorem Checked.different (a : Checked r shape native t ω k) (b : Checked r shape native t ν k)
    (h : label ω k ≠ label ν k) : a.vector ≠ b.vector :=
  embedded_ne h _ _

theorem Three.distinct (f : Three r shape native t p k i j) :
    f.first.vector ≠ f.second.vector ∧ f.first.vector ≠ f.third.vector ∧
    f.second.vector ≠ f.third.vector :=
  ⟨f.first.different f.second f.ab,f.first.different f.third f.ac,f.second.different f.third f.bc⟩

theorem three_of_scan (ok : run r shape native t p.1 k ≠ none)
    (pair : search (run r shape native t) k p.1 p.2 = some (i,j)) :
    Nonempty (Three r shape native t p k i j) := by
  obtain ⟨left,right,ab,ac,bc⟩ := scan_some pair
  obtain ⟨a,u,ha,ka,wa,la⟩ := accepted_at r shape native t ok
  obtain ⟨b,v,hb,kb,wb,lb⟩ := accepted_at r shape native t left
  obtain ⟨c,w,hc,kc,wc,lc⟩ := accepted_at r shape native t right
  rw [la,lb] at ab
  rw [la,lc] at ac
  rw [lb,lc] at bc
  exact ⟨⟨⟨a,u,ha,ka,wa⟩,⟨b,v,hb,kb,wb⟩,⟨c,w,hc,kc,wc⟩,
    fun e => ab (congrArg some e),fun e => ac (congrArg some e),fun e => bc (congrArg some e)⟩⟩

variable (r shape native t)

def Found (p : Coins n) :=
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    Nonempty (Three r shape native t p (selected r shape t p.1) i j)

theorem found_or_miss (p : Coins n) (ok : accepts r shape native t p.1) :
    Found r shape native t p ∨ noPair r shape native t p := by
  cases h : replays r shape native t p.1 p.2 with
  | none => exact Or.inr ⟨ok,h⟩
  | some pair => exact Or.inl ⟨_,_,h,three_of_scan (original r shape native t ok) h⟩

theorem three_bound {q : ℕ} (n : ℕ) (limit : t.QueryBound q) :
    chance (fun p : Coins n => accepts r shape native t p.1 ∧ ¬Found r shape native t p) ≤
      budget (q+1) n :=
  (chance_mono (fun p h => (found_or_miss r shape native t p h.1).resolve_left h.2)).trans
    (bounded_prover r shape native t n limit)

def BadGate (ω : Oracle) :=
  Execution.verify r shape (native ω) (t.run ω) = true ∧
    (raw (ω (selected r shape t ω))).1 ≠ false

theorem chance_fst {A B : Type} [Fintype A] [Fintype B] [Nonempty B] (e : A → Prop) :
    chance (fun p : A × B => e p.1) = chance e := by
  change (𝔼 p : A × B, flag (e p.1)) = 𝔼 x, flag (e x)
  rw [← Finset.univ_product_univ,Finset.expect_product]
  simp only [Fintype.expect_const]

theorem packet_three {q : ℕ} (n : ℕ) (limit : t.QueryBound q) :
    chance (fun p : Coins n =>
      Execution.verify r shape (native p.1) (t.run p.1) = true ∧ ¬Found r shape native t p) ≤
      chance (BadGate r shape native t) + budget (q+1) n := by
  apply le_trans (Chain.chance_union _ (fun p => BadGate r shape native t p.1)
    (fun p => accepts r shape native t p.1 ∧ ¬Found r shape native t p) ?_)
  · exact add_le_add (chance_fst (B := Fin n → Reply) (BadGate r shape native t)).le
      (three_bound r shape native t n limit)
  rintro p ⟨ok,miss⟩
  by_cases gate : (raw (p.1 (selected r shape t p.1))).1 = false
  · exact Or.inr ⟨(accepted_iff ..).mpr ⟨ok,gate⟩,miss⟩
  · exact Or.inl ⟨ok,gate⟩

end
end Whiteout.FiatShamir
