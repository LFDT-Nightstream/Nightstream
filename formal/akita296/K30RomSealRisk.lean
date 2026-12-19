import K30RomSealSecurity

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)
local notation "tape" => Sample b Tape
local notation "prover" => Serialized.family b (projected b strict p)
local notation "P" => pool b strict p
local notation "G" => Serialized.Pool.typed (guarded P)
local notation "codes" => plan b strict p
local notation "slot" => Fold.request b.programs (Serialized.reader b) b.registration.guard prover G codes draw
local notation "μ" => mean b.programs
local notation "risk" => Fold.risk b.programs (Serialized.reader b) b.registration.guard prover G

def exceptional (c : Fin 4) (k : Fin 2) : Serialized.Trial b tape := fun a s r t =>
  let app := b.programs.app c
  let seed := List.ofFn a
  let u := opening b p a s (r a) (seen b strict p a s r t) c
  ∃ f, slot a s r t c k = some f ∧ f.Accepted (app.scheme seed) (app.relation seed) ∧
    Raw.Root app seed (Raw.input app seed f).pre (answer app seed u (Raw.input app seed f))

theorem classify (c : Fin 4) (k : Fin 2) (a : Seed) (s : Supply) (r : Serialized.Bank b tape)
    (t : Coins (b.programs.deploy a) (Serialized.Body b))
    (miss : Fold.trial b.programs (Serialized.reader b) b.registration.guard prover G codes c k ()
      draw () a s r t) :
    bad b strict p a s r t ∨ exceptional b strict p c k a s r t := by
  by_cases fail : bad b strict p a s r t
  · exact .inl fail
  obtain ⟨f, hit, valid, absent⟩ := miss
  obtain ⟨good, same⟩ := responds_of_clean b strict p a s r t fail c k f hit valid
  rw [same] at absent
  rcases Raw.classify _ _ _ _ valid absent with gap | ⟨pair, eq, root⟩
  · exact False.elim (gap.2 ⟨_, rfl, good⟩)
  · cases Option.some.inj eq
    exact .inr ⟨f, hit, valid, root⟩

variable [Fintype Tape] [Nonempty Tape]

omit [Nonempty Tape] in
theorem risk_le (y : Fold.Plan G) (c : Fin 4) (k : Fin 2) :
    risk y c k () ≤ μ (bad b strict p) + μ (exceptional b strict p c k) := by
  have same : y = codes := by
    funext i j
    exact @Subsingleton.elim Unit _ _ _
  subst y
  unfold Fold.risk
  refine Finset.expect_le Finset.univ_nonempty fun d _ =>
    Finset.expect_le Finset.univ_nonempty fun coin _ => ?_
  have eq : d = draw := Subsingleton.elim _ _
  rw [eq]
  cases coin
  exact (mean_mono b.programs (classify b strict p c k)).trans (mean_union b.programs _ _)

def allowance (check : Bool) : ℝ := if check then 1 / 2^20 else 1 / 2^21

theorem knowledge (lim : Budget b p) (cap : Caps b strict p)
    (zeros : strict = false → ∀ c, μ (target b false p c) ≤ 1 / 2^23)
    (roots : ∀ c k, μ (exceptional b strict p c k) ≤ allowance strict) :
    Fold.Knowledge b.programs (Serialized.reader b) b.registration.guard prover G (1 / 2^19) := by
  intro y c k
  refine ⟨(), (risk_le b strict p y c k).trans ?_⟩
  cases strict
  · refine (add_le_add (unrestricted_joint b p lim cap (zeros rfl)) (roots c k)).trans ?_
    norm_num [allowance]
  · refine (add_le_add (checked_joint b p lim cap) (roots c k)).trans ?_
    norm_num [allowance]

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.exceptional
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.classify
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.risk_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.knowledge
