import ProtogaLattice.Proofs.Folding.Lane.Extraction.Singleton.Extraction
import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes
import Mathlib.Data.Fintype.Vector

/-!
# Setup-specific wire length caps for singleton v1 fold claims
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SingletonFoldCutoff

open Protocols.IVC Circuit LaneAccCodec

attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

abbrev ClaimAt := FoldClaim (a.lane seed).types
abbrev BoundedClaim := {f : ClaimAt a seed // f.folds < 64}

private def acc := ClearProofCodec.accumulator (q:=Params.v1Modulus) (r:=2) (N:=64)
  (κ:=17) (ℓ₀:=6) (ℓ₁:=19) (s:=4) (ℓ₂:=3) (t:=1) (by decide)

private def fields := (ClearProofCodec.proofFields (a.lane seed) (by decide)).pair acc

private def payload (f : ClaimAt a seed) :=
  ((f.running,f.fresh.1,f.fresh.2,f.proof,f.witness),f.folded)

theorem fixed_injective {A : Type} (codec : Fixed A) :
    Function.Injective codec.encode := by
  intro x y same
  have left := (codec.canonical (codec.encode x) x).mpr rfl
  have right := (codec.canonical (codec.encode x) y).mpr same.symm
  exact Option.some.inj (left.symm.trans right)

private def code (f : BoundedClaim a seed) :
    Fin 64 × List.Vector UInt8 (fields a seed).width :=
  (⟨f.val.folds,f.property⟩,
    ⟨(fields a seed).encode (payload a seed f.val),(fields a seed).size _⟩)

theorem code_injective : Function.Injective (code a seed) := by
  intro x y h
  have i := congrArg (fun z => z.1.val) h
  have data := fixed_injective (fields a seed) (congrArg (fun z => z.2.val) h)
  apply Subtype.ext
  obtain ⟨⟨j,r,u,p,v,w⟩,small⟩ := x
  obtain ⟨⟨j',r',u',p',v',w'⟩,small'⟩ := y
  change j=j' at i
  change ((r,u.1,u.2,p,w),v) = ((r',u'.1,u'.2,p',w'),v') at data
  obtain ⟨fieldsEq,runningEq⟩ := Prod.mk.inj data
  obtain ⟨hr,hu⟩ := Prod.mk.inj fieldsEq
  obtain ⟨cm,hs⟩ := Prod.mk.inj hu
  obtain ⟨state,hp⟩ := Prod.mk.inj hs
  obtain ⟨proof,opening⟩ := Prod.mk.inj hp
  have fresh : u=u' := Prod.ext cm state
  cases i; cases hr; cases fresh; cases proof; cases runningEq; cases opening
  rfl

noncomputable instance : Fintype (BoundedClaim a seed) :=
  Fintype.ofInjective (code a seed) (code_injective a seed)

noncomputable def cap (wire : StageWire (a.lane seed).types) : ℕ :=
  Finset.univ.sup (fun f : BoundedClaim a seed => (wire.fold.encode (some f.val)).length)

theorem length_le (wire : StageWire (a.lane seed).types) (f : ClaimAt a seed)
    (small : f.folds < 64) : (wire.fold.encode (some f)).length ≤ cap a seed wire :=
  Finset.le_sup (f:=fun g : BoundedClaim a seed => (wire.fold.encode (some g.val)).length)
    (Finset.mem_univ ⟨f, small⟩)

/-- The cap bounds the supplied wire's length, including its encoding overhead, for all
fold claims below the v1 index limit at this setup. -/
theorem admission_space (wire : StageWire (a.lane seed).types) (p : MachineProfile)
    (space : cap a seed wire + 14 ≤ p.control) (f : ClaimAt a seed) (small : f.folds < 64) :
    (wire.fold.encode (some f)).length + 14 ≤ p.control :=
  (Nat.add_le_add_right (length_le a seed wire f small) 14).trans space

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SingletonFoldCutoff
