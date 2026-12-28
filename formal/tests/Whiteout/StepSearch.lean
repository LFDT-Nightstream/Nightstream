import tests.Whiteout.StepIssue

/-! # The first passing byte probe and exhaustion on the same table -/

namespace Whiteout.StepSearch
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.Retry
open Whiteout.FiatShamir hiding inspect
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepMessage,`StepBytes,`StepIssue,`BindingPrefix,
      `BindingSponge,`CoinTape,`LawNonce,`CoinErase] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def scan (reply : Nonce → Reply) (ns : List Nonce) : Attempt Ticket :=
  ns.foldr (fun n rest =>
    if (raw (reply n)).1 then rest else .success (n,(raw (reply n)).2)) .fatal

private theorem fatal (reply : Nonce → Reply) (ns : List Nonce) :
    scan reply ns = .fatal ↔ ∀ n ∈ ns, (raw (reply n)).1 = true := by
  induction ns with
  | nil => simp [scan]
  | cons a ns ih =>
    change (if (raw (reply a)).1 then scan reply ns else .success _) = _ ↔ _
    cases h : (raw (reply a)).1 <;> simp [ih,h]

private theorem first_pass (reply : Nonce → Reply) (ns : List Nonce) (t : Ticket)
    (ok : scan reply ns = .success t) :
    (raw (reply t.1)).1 = false ∧ t.2 = (raw (reply t.1)).2 ∧
    ∃ before after, ns = before ++ t.1 :: after ∧ ∀ n ∈ before, (raw (reply n)).1 = true := by
  induction ns with
  | nil => contradiction
  | cons a ns ih =>
    change (if (raw (reply a)).1 then scan reply ns else
      .success (a,(raw (reply a)).2)) = _ at ok
    split at ok
    · next h =>
      obtain ⟨e,l,b,k,r,f⟩ := ih ok
      refine ⟨e,l,a :: b,k,congrArg (List.cons a) r,?_⟩
      simp only [List.mem_cons]
      rintro i (rfl|hi)
      · exact h
      · exact f _ hi
    · next h =>
      cases ok
      exact ⟨Bool.eq_false_iff.mpr h,rfl,[],ns,rfl,by simp⟩

private def fill : ℕ → Game (List Nonce) :=
  Nat.rec (motive := fun _ => Game (List Nonce)) (Game.pure [])
    fun _ more => Game.uniform fun n => more.map (List.cons n)

private theorem same_mean {K V : Type} (key : V → Nonce → K)
    (post : V → Attempt Ticket → OracleComp K Reply ℝ) (m : ℕ) (v : V) (ω : K → Reply) :
    (fill m).mean (fun ns => (post v (scan (ω ∘ key v) ns)).run ω) =
      realOnce key post m v ω := by
  induction m with
  | zero => exact Game.mean_pure _ _
  | succ m ih =>
    change (Game.uniform fun n => (fill m).map (List.cons n)).mean _ =
      average fun n => inspect post (realOnce key post m) n v (ω (key v n)) ω
    rw [Game.mean_uniform]
    apply congrArg average
    funext n
    rw [Game.map,Game.mean_bind]
    simp only [Game.mean_pure]
    change (fill m).mean (fun ns => (post v (if (raw (ω (key v n))).1 then
      scan (ω ∘ key v) ns else .success (n,(raw (ω (key v n))).2))).run ω) = _
    delta inspect
    by_cases h : (raw (ω (key v n))).1 = true
    · simpa only [ite_eq_left h] using ih
    · simp only [ite_eq_right h,Game.mean_const]

variable {p : Profile} {reg : Adapter.Registration} (d : Prepared p reg) (w : Witness) (c : Tape)

private def probeAt (n : Nonce) :=
  tape (append (candidate (sent (spec d) w c.1) n) (Started.state (Prepared.initial d)))

private theorem probe_eq : probeAt d w c = received d w c := by
  funext n
  delta probeAt
  rw [separate]
  exact (query (Prepared.setup d) (sent (spec d) w c.1) n).1.symm

private theorem selected_probe (ns : List.Vector Nonce 256) (n : Nonce)
    (ok : scan (probeAt d w c) ns.val = .success (selected d w c n)) :
    (raw (received d w c n)).1 = false ∧
    ∃ before after, ns.val = before ++ n :: after ∧ ∀ j ∈ before, (raw (received d w c j)).1 = true := by
  rw [probe_eq] at ok
  have h := first_pass _ _ _ ok
  exact ⟨h.1,h.2.2⟩

end
end Whiteout.StepSearch
