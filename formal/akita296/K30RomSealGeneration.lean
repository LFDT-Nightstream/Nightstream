import K30RomSealProfile

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open Compression Compression.Verifier
open scoped BigOperators Matrix
attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

noncomputable section

private theorem before_verdict {α β : Type} {δ : ℝ} (g : Game α) (f : α → Game β)
    (goal : β → Prop) (n k : ℕ) (ok : Game.Reach δ (g.bind f) goal n k) :
    Game.Reach δ g (fun x => ∃ m l, Game.Reach δ (f x) goal m l) n k := by
  induction g generalizing n k with
  | pure a => exact ⟨n,k,ok⟩
  | recv M _ ih =>
    obtain ⟨x, good⟩ := ok
    exact ⟨x, ih x _ _ good⟩
  | draw C _ _ ih =>
    obtain ⟨bad,m,l,dm,dl,loss,next⟩ := ok
    exact ⟨bad,m,l,dm,dl,loss,fun c hc => ih c m l (next c hc)⟩

variable (A : Fresh.Key) (V : Ajtai.Targets) (e : Ajtai.Values) (W : ℕ → Fresh.F)

def openingGame : Game (Option ((ℕ → Fresh.F) × Requests Ajtai.E)) :=
  .draw (Fin 4 → Fresh.F) (tauBad (Ajtai.layout A) W) fun τ =>
    .recv (ℕ → Fresh.F) fun inv =>
      (Split.post (Ajtai.verifier A) (Ajtai.statement A V e) W inv τ).bind
        fun r => .pure (r.map fun req => (inv, req))

def truthful : Option ((ℕ → Fresh.F) × Requests Ajtai.E) → Prop
  | none => False
  | some (inv,req) => Split.Opens ![Split.registered (Ajtai.layout A),W,inv] req

private theorem map_outcome {α β : Type} {δ : ℝ} (g : Game α) (f : α → β)
    (goal : β → Prop) (n k : ℕ) (ok : Game.Reach δ g (fun a => goal (f a)) n k) :
    Game.Reach δ (g.bind fun x => .pure (f x)) goal n k := by
  induction g generalizing n k with
  | pure a => exact ok
  | recv M _ ih =>
    obtain ⟨x, good⟩ := ok
    exact ⟨x, ih x _ _ good⟩
  | draw C _ _ ih =>
    obtain ⟨bad,m,l,dm,dl,loss,next⟩ := ok
    exact ⟨bad,m,l,dm,dl,loss,fun c hc => ih c m l (next c hc)⟩

theorem opening_requests
    (h : Game.Reach (1/2^48) (afterTables (Ajtai.verifier A) (Ajtai.statement A V e) W)
      (· = some (Ajtai.statement A V e, W)) 57 2) :
    Game.Reach (1/2^48) (openingGame A V e W) (truthful A W) 57 2 := by
  rw [Split.rejoin] at h
  obtain ⟨bad,m,l,dm,dl,loss,next⟩ := h
  refine ⟨bad,m,l,dm,dl,loss,fun τ safe => ?_⟩
  obtain ⟨inv,post⟩ := next τ safe
  refine ⟨inv, ?_⟩
  apply map_outcome _ (fun r => Option.map (fun req => (inv,req)) r)
  apply (before_verdict _ _ _ m l post).mono
  rintro (_ | req) ⟨n,k,ok⟩
  · simp [Split.verdict, Game.Reach] at ok
  · simp only [Split.verdict, Game.Reach] at ok
    split at ok
    · assumption
    · contradiction

variable (b : Setup) (i : Seed) (w : Inputs b i)

theorem generate_requests :
    let key := Origin.key (matrix b i)
    let images := targets b i (headers b i w)
    let table := Ajtai.pack (vectors b i w)
    ∃ values, Ajtai.Valid key images values table ∧
      Game.Reach (1/2^48) (openingGame key images values table) (truthful key table) 57 2 := by
  obtain ⟨values,valid,path⟩ := batch b i _ _ (solves_batch b i w)
  exact ⟨values,valid,opening_requests _ _ _ _ path⟩

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.openingGame
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.truthful
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.opening_requests
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.generate_requests
