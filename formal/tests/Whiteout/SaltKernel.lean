import tests.Whiteout.SaltUnit
import tests.Whiteout.StepSalt

/-! # A reference independent of the private draw at a fixed public history -/

namespace Whiteout.SaltKernel
open ProtogaLattice.RoK Whiteout.Native Whiteout.FiatShamir
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`SaltUnit,`LinearMatrix,`StepChart,`StepGram,`StepMessage,
      `StepAccess,`StepBinding,`StepBytes,`StepKernel,`LawSalt,`LawGeometry,`LawPad,`LawNonce,
      `CoinForget] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure View (V X : Type) (q b : ℕ) where
  front : V → Header
  entry : V → Entry
  prior : OracleComp FiatShamir.Key Reply V
  limit : prior.QueryBound q
  read : V → Result Space → ExtRing → OracleComp FiatShamir.Key Reply X
  reads : ∀ v o e, (read v o e).QueryBound b

variable {V X : Type} {q b : ℕ} (st : Stream) (u : Out 1280)
    (c : View V X q b) (a : V → Head) (m : Message) (s : Coins)

private def channel : Channel V X q b :=
  Channel.mk c.front (fun v => statement st (c.entry v) u) c.prior c.limit c.read c.reads

private def reference (v : V) := nativeVec (a v) m middle
private def inputs (v : V) := witness (a v) m s

private def Correct := ∀ v, Base st (c.entry v) (a v) m

private def Equations (p : Channel V X q b) (w : V → Witness) (r : V → Vec slices) (e : ExtRing) :=
  ∀ v, let b := Channel.statement p v
       blind b (w v) = e ∧ Radical b (secret (w v) - r v) ∧
       PublicRows b (w v) ∧ (reveal b (w v) = fun o => e + correction b (r v) o)

private theorem equations :
    let (u,e) := splitPad (image st m s)
    Equations (channel st u c) (inputs a m s) (reference a m) e := by
  let u := (splitPad (image st m s)).1
  intro v
  have h := pad st (c.entry v) (a v) m s u
  have d := fixed (a v) m s (statement st (c.entry v) u)
  exact ⟨h,d,public_rows st (c.entry v) (a v) m s,separate _ _ _ _ h d⟩

private theorem aligned (e : ExtRing) (ok : Correct st c a m) (eq : splitPad (image st m s) = (u,e)) :
    AlignedAt (channel st u c) (inputs a m s) (reference a m) e := by
  have h := equations st c a m s
  rw [eq] at h
  exact AlignedAt.mk (fun v => honest _ _ _ _ _ (ok v) u (congrArg Prod.fst eq).symm)
    (fun v => (h v).1) (fun v => (h v).2.1)

end
end Whiteout.SaltKernel
