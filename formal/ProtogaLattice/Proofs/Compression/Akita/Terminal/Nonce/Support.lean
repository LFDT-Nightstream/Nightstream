import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.GroupDensity

/-!
# Terminal challenge tuples reachable from a fixed transcript cursor

Akita d50f700 `fold/terminal.rs` and `fold/challenges.rs`. All six level-seven schedules
use a 12-bit response nonce and at most ten bits for the work nonce. Each nonce pair
determines the five grouped challenges after the E prefix and digest have been absorbed.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNonceSupport

open AkitaRecursiveFold AkitaRecursiveGroups AkitaTerminalCheck CompressedArgument CompressedPrefix

abbrev Nonces := Fin 4096 × Fin 1024
abbrev Challenges := Fin 5 → Ring

def interpret : List Drawn → Option Challenges
  | [g] => if h : g.group.count = 5 then some (fun i => denseChallenge (g.supports.get (i.cast h.symm))) else none
  | _ => none

def sample (start : AkitaOrdinaryChild.Cursor) (n : Nonces) : Option Challenges := do
  let state := afterWork start n.1 n.2
  guard (AkitaRingSwitch.workPasses 3 state)
  let (gs,_) ← drawGroups (single 3 .selective64 5 64).groups ⟨state,8⟩
  interpret gs

theorem replay (row : Nat × Nat) (start : AkitaOrdinaryChild.Cursor) (raw : Bytes)
    (out : Checkpoint) (c : Challenges) (ok : readAt row 7 start raw = some out)
    (decoded : interpret out.draws = some c) : ∃ n, sample start n = some c := by
  obtain ⟨levels,l,sch,picked,read⟩ := (readAt_iff row 6 ..).mp ok
  have last : levels[6]? = some (single 3 .selective64 5 64) := by
    unfold schedule at sch
    split at sch <;> first | (cases sch; rfl) | contradiction
  cases Option.some.inj (picked.symm.trans last)
  obtain ⟨_,_,bound,_,work,draw⟩ := (read_iff _ _ _ _ (by decide)).mp read
  change AkitaRingSwitch.workPasses 3 (afterWork start out.responseNonce out.workNonce) = true at work
  refine ⟨(out.responseNonce,⟨out.workNonce,bound⟩),?_⟩
  simpa only [sample,work,guard,ite_true,pure,Option.bind_eq_bind,Option.bind_some,draw] using decoded

theorem support_bound (start : AkitaOrdinaryChild.Cursor) (B : Finset Challenges)
    (realized : ∀ c ∈ B, ∃ row raw out, readAt row 7 start raw = some out ∧ interpret out.draws = some c) :
    B.card ≤ 4194304 := by
  classical
  have hit (c : B) : ∃ n, sample start n = some c.val := by
    obtain ⟨row,raw,out,ok,decoded⟩ := realized c c.property
    exact replay row start raw out c ok decoded
  choose f correct using hit
  have inj : Function.Injective f := by
    intro a b eqn
    apply Subtype.ext
    exact Option.some.inj ((correct a).symm.trans ((congrArg (sample start) eqn).trans (correct b)))
  simpa [Nonces] using Fintype.card_le_of_injective f inj

def cursor (p : Prepared) : Option AkitaOrdinaryChild.Cursor := do
  let codec := (IVC.ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector eFieldElems
  let (e,raw) ← readFixed codec p.remaining
  let tag := raw.take 32
  guard (tag.length = 32)
  let s := (List.ofFn e).foldl (fun a v => a.word v.val.toUInt64) p.state
  return (List.range 4).foldl (fun a j => a.word (wordValue ((tag.drop (8*j)).take 8)).toUInt64) s

attribute [local irreducible] readBounded AkitaTerminalPower.challengeInverse readAt

theorem response (row : Nat × Nat) (p : Prepared) (r : Response) (ok : readResponse row p = some r) :
    ∃ start raw out, cursor p = some start ∧ readAt row 7 start raw = some out ∧
      interpret out.draws = some r.challenges := by
  unfold readResponse at ok
  obtain ⟨⟨e,raw⟩,fields,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,tag,folded⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨fold,drawn,parsed⟩ := Option.bind_eq_some_iff.mp folded
  refine ⟨_,_,fold,?_,drawn,?_⟩
  · simp only [cursor,fields,Option.bind_eq_bind,Option.bind_some,tag,pure]
  split at parsed
  next g eqn =>
    dsimp only at parsed
    split at parsed
    next fit =>
      simp only [Option.bind_eq_bind,Option.bind_some] at parsed
      obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp parsed
      rw [← Option.some.inj done,eqn]
      simp [interpret,fit]
    next => contradiction
  next => contradiction

open AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalUniform Finset in
theorem fixed_cursor_count (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (start : ScalarPath → AkitaOrdinaryChild.Cursor)
    (fixed : ∀ p c u, Realizes f budget p (g p) c u → cursor u.prepared = some (start p)) :
    acceptedCount S C f budget g ≤ S.card^17 * 4194304 := by
  classical
  have atPath (p : ScalarPath) : (AkitaTerminalGroupDensity.accepted C f budget g p).card ≤ 4194304 := by
    apply support_bound (start p)
    intro c hc
    obtain ⟨u,ok⟩ := (mem_filter.mp hc).2
    obtain ⟨s,raw,out,src,read,decoded⟩ := response _ _ _ (u.checked_facts budget ok.checked).1
    rw [fixed p c u ok] at src
    cases Option.some.inj src
    exact ⟨_,raw,out,read,ok.challenges ▸ decoded⟩
  calc
    _ ≤ ∑ _p ∈ S ×ˢ paths S, 4194304 := Finset.sum_le_sum (fun p _ => atPath p)
    _ = _ := by simp [paths,pow_succ,mul_comm]

open AkitaTerminalGroupDensity AkitaTerminalDensity in
theorem below_group_threshold (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (start : ScalarPath → AkitaOrdinaryChild.Cursor)
    (large : 46 ≤ C.card)
    (fixed : ∀ p c u, Realizes f budget p (g p) c u → cursor u.prepared = some (start p)) :
    acceptedCount S C f budget g ≤ S.card^17 * C.card^4 := by
  have cap : 4194304 ≤ C.card^4 :=
    (show 4194304 ≤ 46^4 by decide).trans (Nat.pow_le_pow_left large 4)
  exact (fixed_cursor_count S C f budget g start fixed).trans (Nat.mul_le_mul_left _ cap)

open AkitaTerminalGroupDensity AkitaTerminalDensity in
theorem terminal_support (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (start : ScalarPath → AkitaOrdinaryChild.Cursor)
    (fixed : ∀ p c u, Realizes f budget p (g p) c u → cursor u.prepared = some (start p)) :
    acceptedCount S C f budget g ≤ S.card^17 * 4194304 ∧
      (46 ≤ C.card → acceptedCount S C f budget g ≤ S.card^17 * C.card^4) :=
  ⟨fixed_cursor_count S C f budget g start fixed,fun large => below_group_threshold S C f budget g start large fixed⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNonceSupport
