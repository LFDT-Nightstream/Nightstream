import K30ChangeSerializedPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 150000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open Wire
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

noncomputable section

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (answers : Opening.Replies)
  (t : Opening.LastT) (e : Opening.LastE) (z : Opening.Response)

local notation "D" => (b.programs.deploy a)

local notation "file₀" => (p.file b a answers)
local notation "msg₀" => (p.message b a s answers t e z)

variable (point : K30.Path CompressedArgument.E (Change.Word (b.programs.deploy a) (Body b)) K30.maxStages)
  (recorded : ∀ k < 735, point.reply k = some (answers k))
  (released : ∀ k ≤ 735, point.wire k = p.pages b a s answers t e z k)

include recorded in
theorem recordedPrefix : Prefix.Recorded point (Prefix.extend (replies answers)) := by
  intro k h
  rw [recorded k (by omega), Prefix.extend, dite_eq_left h]
  rfl

open Exec.Compress Exec.Compress.Lane
open Compression.Verifier CompressSetup

private abbrev Names := Fin 8 → Compression.Verifier.ClaimValues Base E

private def names (d : Deployment) (n : Prefix.Named d) : Names := fun i =>
  let c := claimAt d.steps i
  let vals := n.2.2 i
  let cm := if c.2 then (n.1 c.1).1.cm else (n.1 c.1).2.1
  let fresh := FreshDraws.output ⟨0, 0, n.2.1 c.1⟩ 0
  let pt := if c.2 then (n.1 c.1).1.r else pointFn 25 fresh.2.2.1
  ⟨fun row lane => if hrow : row < 17 then cells (lv := 6) (RqC.toRq (cm ⟨row,hrow⟩)) lane else 0,
    fun _ => 0, List.ofFn pt,
    fun j => if hj : j < 64 then vals 0 ⟨j,hj⟩ else 0,
    fun m j => if hm : m < 4 ∧ j < 64 then vals ⟨m+1, by omega⟩ ⟨j, hm.2⟩ else 0⟩

private theorem names_eq (d : Deployment) (n : Prefix.Named d) :
    @Eq Names (Prefix.namedStatement d n) (names d n) := by
  funext i
  unfold Prefix.namedStatement names
  dsimp only
  generalize claimAt d.steps i = c
  rcases c with ⟨c, _ | _⟩ <;> rfl

private theorem named_message (d : Deployment) (n : Prefix.Named d) (M : Type) [Nonempty M] :
    (Prefix.reader d).message M (some (.inr (.inl n))) 0 = Prefix.message (names d n) M :=
  congrArg (fun v : Names => Prefix.message v M) (names_eq d n)

private theorem reader_seed (d : Deployment) (seed : List UInt8) (x : Prefix.Page d)
    (M : Type) [Nonempty M] :
    (Prefix.reader {d with seed := seed}).message M x 0 = (Prefix.reader d).message M x 0 := by
  rcases x with _ | ⟨m | n | m | m | m | m⟩
  · rfl
  · rfl
  · exact (named_message {d with seed := seed} n M).trans (named_message d n M).symm
  · rfl
  · rfl
  · rfl
  · rfl

include released in
theorem acceptsPrefix : Prefix.acceptsPages D file₀ (reader b) point := by
  intro k somePage M inst
  have le : k ≤ 165 := by
    by_contra! late
    rw [Prefix.afterPrefix D _ file₀ k late] at somePage
    cases somePage
  rw [released k (by omega)]
  change (if (Prefix.page D file₀ k).isSome then
    (Prefix.reader (b.programs.deploy (fun _ => 0))).message M (Prefix.page D file₀ k) 0
    else _) = _
  rw [ite_eq_left somePage]
  exact reader_seed D (List.ofFn (fun _ : Fin 32 => (0 : UInt8))) _ M

include recorded released in
theorem presented :
    Opening.PresentedAt (decoder D (reader b)).read (decoder D (reader b)).data point
      (Opening.pages s p.opening msg₀ answers) msg₀ answers where
  recorded := recorded
  released k h := by rw [released k h]; rfl
  counts k _ h := by rw [released k (by omega)]; rfl
  messages k lo hi M inst j := by
    rw [released k (by omega)]
    change (if (Prefix.page D file₀ k).isSome then _
      else Opening.reader.message M (Opening.pages s p.opening msg₀ answers k) j) = _
    rw [ite_eq_right (by rw [Prefix.afterPrefix D _ file₀ k (by omega)]; exact Bool.false_ne_true)]

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.recordedPrefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.acceptsPrefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.presented
