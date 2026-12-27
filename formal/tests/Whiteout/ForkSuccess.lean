import tests.Whiteout.ForkAverage
import tests.Whiteout.ForkEvidence
import tests.Whiteout.ForkRing

/-! # Two-rerun success for randomized provers -/

namespace Whiteout.FiatShamir

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game
open Forking OracleLabel Finset Function
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

theorem scan_two {L : Type} [DecidableEq L] {a b c : Option L} (ok : triple a b c) :
    scan a ![b,c] = some (0,1) := by
  obtain ⟨_,⟨hb,hba,_⟩,hc,hca,hcb⟩ := ok
  simp [scan,List.finRange_succ,List.find?,Forking.fresh,hb,hba,hc,hca,hcb]

abbrev Two := Oracle × Reply × Reply

def two (p : Two) : Coins 2 := (p.1,![p.2.1,p.2.2])

theorem pair_scan {L : Type} [DecidableEq L] {f : Oracle → Key → Option L}
    {choose : Oracle → Key} {p : Two} (ok : pairSuccess f choose p) :
    search f (choose p.1) p.1 (two p).2 = some (0,1) := by
  have eqn : (fun i => f (update p.1 (choose p.1) ((two p).2 i)) (choose p.1)) =
      ![sectionAt f p.1 (choose p.1) p.2.1,sectionAt f p.1 (choose p.1) p.2.2] := by
    funext i
    fin_cases i <;> rfl
  rw [search,eqn]
  exact scan_two ok

variable {d : ℕ} (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
  (native : Oracle → Execution.Native) (t : Prover)

theorem pair_found (p : Two)
    (ok : pairSuccess (run r shape native t) (selected r shape t) p) :
    Found r shape native t (two p) :=
  ⟨0,1,pair_scan ok,three_of_scan ok.1 (pair_scan ok)⟩

theorem pair_scaled {q : ℕ} (limit : t.QueryBound q) (τ : ℝ) (ht : 0 ≤ τ) :
    3 * τ^2 * chance (accepts r shape native t) ≤
      chance (pairSuccess (run r shape native t) (selected r shape t)) +
        (q+1 : ℕ) * penalty (1/2^129) τ := by
  have uniq (ω k) (ok : run r shape native t ω k ≠ none) : k = selected r shape t ω := by
    obtain ⟨l,h⟩ := Option.ne_none_iff_exists'.mp ok
    exact ((run_ok ..).mp h).2.1.symm
  have cost := two_draws (run r shape native t) (finish t (key r shape)) (selected r shape t)
    uniq (by norm_num : (0:ℝ) ≤ 1/2^129) ht (fun ω => visited_le _ ω
      (bounded_finish t (key r shape) limit)) (queried r shape native t) (label_mass r shape native t)
  exact le_trans (mul_le_mul_of_nonneg_left
    (chance_mono (fun _ h => original r shape native t h)) (by positivity))
    cost

theorem packet_scaled {q : ℕ} (limit : t.QueryBound q) (τ : ℝ) (ht : 0 ≤ τ) :
    3 * τ^2 * chance (accepts r shape native t) ≤
      chance (fun p : Two => Found r shape native t (two p)) +
        (q+1 : ℕ) * penalty (1/2^129) τ := by
  exact (pair_scaled r shape native t limit τ ht).trans
    (add_le_add (chance_mono (pair_found r shape native t)) le_rfl)

variable {S : Type} [Fintype S] [Nonempty S]

theorem packet_cubic (prover : S → Prover) {q : ℕ} (limit : ∀ s, (prover s).QueryBound q)
    {e : ℝ} (he : 0 ≤ e)
    (win : e + (q+1 : ℕ) / (2^128 : ℝ) ≤
      chance (fun p : S × Oracle => accepts r shape native (prover p.1) p.2)) :
    e^3 / ((q+1 : ℕ) : ℝ)^2 ≤
      chance (fun p : S × Two => Found r shape native (prover p.1) (two p.2)) := by
  refine average_cubic (fun s => accepts r shape native (prover s))
    (fun s p => Found r shape native (prover s) (two p)) (by positivity)
    (fun s => packet_scaled r shape native (prover s) (limit s)) he ?_
  convert win using 2
  ring

theorem RingModel.cubic {V T : Type} [AddCommGroup V] [Module ChallengeRing V]
    [AddCommGroup T] [Module ChallengeRing T] (prover : S → Prover)
    (models : ∀ s, RingModel r shape native (prover s) V T)
    {q : ℕ} (limit : ∀ s, (prover s).QueryBound q) {e : ℝ} (he : 0 ≤ e)
    (win : e + (q+1 : ℕ) / (2^128 : ℝ) +
      chance (fun p : S × Oracle => BadGate r shape native (prover p.1) p.2) ≤
      chance (fun p : S × Oracle => Execution.verify r shape (native p.2)
        ((prover p.1).run p.2) = true)) :
    e^3 / ((q+1 : ℕ) : ℝ)^2 ≤
      chance (fun p : S × Two => (models p.1).Recovered (two p.2)) := by
  have bound := win.trans (ProtogaLattice.Protocols.IVC.Chain.chance_union _
    (fun p => accepts r shape native (prover p.1) p.2)
    (fun p => BadGate r shape native (prover p.1) p.2)
    (by
      intro p ok
      by_cases h : (raw (p.2 (selected r shape (prover p.1) p.2))).1 = false
      · exact Or.inl ((accepted_iff ..).mpr ⟨ok,h⟩)
      · exact Or.inr ⟨ok,h⟩))
  exact (packet_cubic r shape native prover limit he (le_of_add_le_add_right bound)).trans
    (chance_mono (fun p => (models p.1).recover))

end
end Whiteout.FiatShamir
