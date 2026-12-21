import ProtogaLattice.Proofs.Compression.Transcript.Prover
import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # Replacing any of the three kind-15 senders while preserving the transcript -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online

open CompressedArgument Circuit SumcheckProverC
open DirectFile (Sponge)
attribute [local instance] fact_nonSquare_v1

variable {n k c s m l : ℕ} {valid : Bytes → Bool}

theorem wire_eq {p : SumcheckProverC E n} (r : Replacement p) (w : ℕ) (xs : Fin n → E) :
    wire w r.run xs = wire w p xs := by
  funext i j
  simp only [wire,msgs,← UPoly.coeff_toPoly,r.agree]

theorem drive_eq {p : SumcheckProverC E n} (r : Replacement p) (w : ℕ) (st : Sponge) :
    drive w r.run st = drive w p st := by
  induction n generalizing st with
  | zero => rfl
  | succ n ih =>
    have eq : (fun j : Fin w => (r.run 0 Fin.elim0).coeff j.val) =
        (fun j : Fin w => (p 0 Fin.elim0).coeff j.val) := by
      funext j
      rw [← UPoly.coeff_toPoly,← UPoly.coeff_toPoly,r.agree 0 Fin.elim0]
    have tail (x : E) (u : Sponge) : drive w (rest r.run x) u = drive w (rest p x) u :=
      ih ⟨⟨r.tables,rest r.run x⟩,fun i past => r.agree i.succ (Fin.cons x past)⟩ u
    rw [drive,drive]
    simp only [eq,tail]

abbrev FreshChange (f : Fin k → Fresh) := ∀ i α γ, Replacement (f i α γ)

theorem fresh_eq {f : Fin k → Fresh} (r : FreshChange f) (st : Sponge) :
    fresh (fun i α γ => (r i α γ).run) st = fresh f st := by
  induction k generalizing st with
  | zero => rfl
  | succ k ih =>
    have same : one (fun α γ => (r 0 α γ).run) st = one (f 0) st := by
      simp only [one,drive_eq]
    rw [fresh,fresh,same]
    cases one (f 0) st
    simp only [ih (f := fun i => f i.succ) (fun i => r i.succ)]

namespace Prover

variable (p : Prover k c s m l)

structure Change where
  perRun : FreshChange p.perRun
  main : ∀ f w, Replacement (p.main f w)
  key : ∀ f w xs, Replacement (p.key f w xs)

def unchanged : p.Change where
  perRun i α γ := ⟨⟨#[],p.perRun i α γ⟩,fun _ _ => rfl⟩
  main f w := ⟨⟨#[],p.main f w⟩,fun _ _ => rfl⟩
  key f w xs := ⟨⟨#[],p.key f w xs⟩,fun _ _ => rfl⟩

def replace (r : p.Change) : Prover k c s m l :=
  {p with perRun := fun i α γ => (r.perRun i α γ).run
          main := fun f w => (r.main f w).run
          key := fun f w xs => (r.key f w xs).run}

theorem draws_eq (r : p.Change) (b : Blobs valid) (st : Sponge) :
    (p.replace r).draws b st = p.draws b st := by
  simp only [draws,replace,fresh_eq,drive_eq]

section
variable {steps : Fin k → ℕ} (q : Prover k (claimCount steps) s m l) (r : q.Change)
  (b : Blobs valid) (hm : m < Params.v1Modulus) (hl : l < Params.v1Modulus)

theorem argument_eq (d : Draws k (claimCount steps) s m l) :
    (q.replace r).argument b hm hl d = q.argument b hm hl d := by
  simp only [argument,replace,freshWire,wire_eq]

theorem send_eq (key : Bytes) (runs : Fin k → List Word) :
    (q.replace r).send b hm hl key runs = q.send b hm hl key runs := by
  rw [send,transcript,draws_eq,argument_eq]
  rfl

theorem bytes_eq (key : Bytes) (runs : Fin k → List Word) :
    (argumentCodec steps valid).encode ((q.replace r).send b hm hl key runs) =
      (argumentCodec steps valid).encode (q.send b hm hl key runs) := by
  rw [send_eq]

end
end Prover
end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online
