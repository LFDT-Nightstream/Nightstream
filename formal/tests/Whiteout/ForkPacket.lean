import tests.Whiteout.ForkSearch
import tests.Whiteout.OracleLabel

/-! # Typed challenge addresses and acceptance of a single packet -/

namespace Whiteout.FiatShamir

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Compression.Lib
open Forking OracleLabel Finset Function
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

abbrev Prefix := Blob × Opening.Pad × Slots E × Blob × Chunk 3 × Opening.Octets 8 ×
  (Fin 32 → CompressedPrefix.Field) × Opening.Octets 32

def address (c : Packet.Claim) : Prefix :=
  let p := c.body.payload
  (c.body.outer.witnessCommitment.val,p.pads,c.body.wire,p.maskedPrefix,
    p.maskedAuxiliary,p.sigma.rhoNonce,p.sigma.first,p.sigma.attempt)

theorem same_prefix {c d : Packet.Claim} (h : address c = address d) :
    Execution.SamePrefix c d := by
  simp only [address,Prod.mk.injEq] at h
  obtain ⟨cm,pads,wire,masked,aux,rho,first,attempt⟩ := h
  exact ⟨by rw [Packet.Body.commitment,cm]; rfl,
    by rw [Opening.Payload.padCommitment,pads]; rfl,wire,masked,aux,rho,first,attempt⟩

abbrev Key := Option Prefix
abbrev Reply := Opening.Octets 24
abbrev Oracle := Key → Reply
abbrev Prover := OracleComp Key Reply Bytes
abbrev Coins (n : ℕ) := Oracle × (Fin n → Reply)

def raw (a : Reply) := fromBytes (ofOctets a)

def gated (native : Oracle → Execution.Native) (ω : Oracle) : Execution.Native :=
  fun reg c => if (raw (ω (some (address c)))).1 = false then native ω reg c else none

variable {d : ℕ} (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
  (native : Oracle → Execution.Native) (t : Prover)

def key (bs : Bytes) : Key :=
  (Packet.prepare (Execution.registration r shape) (Execution.coefficients r shape) bs).map address

def accepts (ω : Oracle) : Prop :=
  Execution.verify r shape (gated native ω) (t.run ω) = true

def run (ω : Oracle) (k : Key) : Option Label :=
  if accepts r shape native t ω ∧ key r shape (t.run ω) = k then some (raw (ω k)).2.2 else none

theorem run_ok {ω : Oracle} {k : Key} {l : Label} :
    run r shape native t ω k = some l ↔
    accepts r shape native t ω ∧ key r shape (t.run ω) = k ∧ (raw (ω k)).2.2 = l := by
  simp [run,and_assoc]

theorem accepted_at {ω : Oracle} {k : Key} (h : run r shape native t ω k ≠ none) :
    ∃ c v, Execution.Accepted r shape (native ω) (t.run ω) c v ∧
      some (address c) = k ∧ (raw (ω k)).1 = false ∧
      run r shape native t ω k = some (raw (ω k)).2.2 := by
  obtain ⟨l,hl⟩ := Option.ne_none_iff_exists'.mp h
  obtain ⟨ok,query,rfl⟩ := (run_ok ..).mp hl
  obtain ⟨c,v,check⟩ := (Execution.verify_iff ..).mp ok
  rw [key,check.prepared,Option.map_some] at query
  have opened := check.verified
  rw [gated,query] at opened
  split at opened
  · exact ⟨c,v,⟨check.prepared,opened,check.reductions,check.terminal⟩,query,by assumption,hl⟩
  · contradiction

theorem queried (ω : Oracle) (k : Key) (h : run r shape native t ω k ≠ none) :
    k ∈ visited (finish t (key r shape)) ω := by
  obtain ⟨_,ok⟩ := Option.ne_none_iff_exists'.mp h
  rw [visited_finish,(run_ok ..).mp ok |>.2.1]
  exact mem_insert_self ..

theorem chance_density {A : Type} [Fintype A] (p : A → Prop) [DecidablePred p] :
    chance p = density (univ.filter p) := by
  rw [chance,Fintype.expect_eq_sum_div_card,density,← sum_boole]
  congr 1
  apply sum_congr rfl
  intro x _
  by_cases hx : p x <;> simp [hx]

theorem chance_mono {A : Type} [Fintype A] {p q : A → Prop} (h : ∀ x, p x → q x) :
    chance p ≤ chance q :=
  expect_le_expect (fun x _ => flag_mono (h x))

theorem label_mass (ω : Oracle) (k : Key) :
    Light (sectionAt (run r shape native t) ω k) (1 / 2^129) := by
  intro l
  rw [← octets_density l]
  rw [← chance_density]
  apply chance_mono
  intro a h
  change run r shape native t (update ω k a) k = some l at h
  obtain ⟨_,_,_,_,gate,_⟩ := accepted_at r shape native t (by rw [h]; simp :
    run r shape native t (update ω k a) k ≠ none)
  have label := ((run_ok ..).mp h).2.2
  rw [update_self] at gate label
  exact ⟨gate,label⟩


theorem accepted_iff (ω : Oracle) :
    accepts r shape native t ω ↔
      Execution.verify r shape (native ω) (t.run ω) = true ∧
        (raw (ω (key r shape (t.run ω)))).1 = false := by
  rw [accepts,Execution.verify_iff,Execution.verify_iff]
  constructor
  · rintro ⟨c,v,h⟩
    rw [key,h.prepared,Option.map_some]
    have he := h.verified
    rw [gated] at he
    split at he
    · exact ⟨⟨c,v,h.prepared,he,h.reductions,h.terminal⟩,by assumption⟩
    · contradiction
  · rintro ⟨⟨c,v,h⟩,hg⟩
    rw [key,h.prepared,Option.map_some] at hg
    exact ⟨c,v,h.prepared,by rw [gated,ite_eq_left hg]; exact h.verified,h.reductions,h.terminal⟩

def selected (ω : Oracle) := key r shape (t.run ω)

def replays {n : ℕ} (ω : Oracle) (xs : Fin n → Reply) :=
  search (run r shape native t) (selected r shape t ω) ω xs

theorem original {ω : Oracle} (ok : accepts r shape native t ω) :
    run r shape native t ω (selected r shape t ω) ≠ none := by
  rw [run,ite_eq_left ⟨ok,rfl⟩]
  exact Option.some_ne_none _

def noPair {n : ℕ} (p : Coins n) :=
  accepts r shape native t p.1 ∧ replays r shape native t p.1 p.2 = none

def budget (q n : ℕ) : ℝ := q * (2 / ((n : ℝ) + 1) + 1 / 2^128)

theorem noPair_bound {q : ℕ} (n : ℕ)
    (limit : ∀ ω, (visited (finish t (key r shape)) ω).card ≤ q) :
    chance (noPair (n := n) r shape native t) ≤ budget q n := by
  rw [show budget q n = q * loss n (1 / 2^129) by unfold budget loss; ring]
  refine le_trans (chance_mono ?_) (search_bound (run r shape native t)
    (finish t (key r shape)) n (by norm_num) limit (queried r shape native t) (label_mass r shape native t))
  exact fun p h => ⟨_,original r shape native t h.1,h.2⟩

theorem bounded_prover {q : ℕ} (n : ℕ) (limit : t.QueryBound q) :
    chance (noPair (n := n) r shape native t) ≤ budget (q+1) n :=
  noPair_bound r shape native t n
    (fun ω => visited_le _ ω (bounded_finish t (key r shape) limit))

end
end Whiteout.FiatShamir
