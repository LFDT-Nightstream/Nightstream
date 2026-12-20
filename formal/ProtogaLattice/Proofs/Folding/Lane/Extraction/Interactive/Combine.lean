import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.CheckpointBudget
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.TranscriptReplay

/-! # A checkpoint certificate from two checked transcripts

Akita, ePrint 2026/1983, Definition 10.16(iv). -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "C" => Params.nega64ChallengeSet.C
attribute [local irreducible] paths Params.nega64ChallengeSet

def leaf (p : Prefix) (c : ↥C) : Path := (p.1,p.2.1,p.2.2,c.val)

noncomputable def joined (c : ↥C) (t u : Transcript) : Strategy :=
  let a := Replay.answers t
  { a with fold := fun p =>
    { a.fold p with out := fun _ _ r => if r 0 = c.val then t.opening else u.opening } }

variable {seed : List UInt8} {s : Statement seed} (p : Prefix) (c d : ↥C) (t u : Transcript)

theorem original :
    transcript (joined c t u) (leaf p c) = t := by
  change { t with opening := if c.val = c.val then t.opening else u.opening } = t
  rw [ite_eq_left rfl]

theorem alternate (distinct : c ≠ d) (shared : {t with opening := u.opening} = u) :
    transcript (joined c t u) (leaf p d) = u := by
  change { t with opening := if d.val = c.val then t.opening else u.opening } = u
  rw [ite_eq_right (show d.val ≠ c.val from fun e => distinct (Subtype.ext e.symm))]
  exact shared

variable (distinct : c ≠ d) (shared : {t with opening := u.opening} = u)
  (left : Replay.checks seed s (leaf p c) t) (right : Replay.checks seed s (leaf p d) u)

noncomputable def combine (ne : c ≠ d) (eq : {t with opening := u.opening} = u)
    (a : Replay.checks seed s (leaf p c) t) (b : Replay.checks seed s (leaf p d) u) :
    Certificate seed s where
  prover := joined c t u
  pre := p
  c := c
  d := d
  distinct := fun h => ne (Subtype.ext h)
  first := ((Replay.check_eq seed s (joined c t u) (leaf p c)).mp
    (by rw [original]; exact a)).2
  second := ((Replay.check_eq seed s (joined c t u) (leaf p d)).mp
    (by rw [alternate p c d t u ne eq]; exact b)).2

theorem extract_or_hit (mem : leaf p c ∈ paths) :
    let x := combine p c d t u distinct shared left right
    recovered seed s (openingEncoding.encode (witness (candidate x))) ∨ Hit x (candidate x) := by
  intro x
  by_cases ok : Good seed s (candidate x)
  · exact .inl (recovered_candidate x left.1 ok)
  · exact .inr (detected x mem ok)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
