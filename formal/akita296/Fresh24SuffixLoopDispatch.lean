import Fresh24SuffixIteration
import Fresh24

namespace ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch

private theorem itemAgain (es : List Event) :
    (.again, es) ∈ paths hasStep .unknown ↔ es = [.prepare, .fold] := by
  simp [hasStep, paths, Prod.ext_iff]

private theorem itemEarly (es : List Event) :
    (.returned .terminal, es) ∉ paths hasStep .unknown := by
  simp [hasStep, paths]

private theorem last (es : List Event) :
    (.returned .terminal, es) ∈ paths exhausted .unknown ↔ es = [.terminal] := by
  simp [exhausted, paths, eq_comm]

private theorem lastAgain (es : List Event) : (.again, es) ∉ paths exhausted .unknown := by
  simp [exhausted, paths]

inductive TerminalReturn : Nat → List Event → Prop
  | exhausted {es : List Event} (p : (.returned .terminal, es) ∈ paths exhausted .unknown) : TerminalReturn 0 es
  | exhaustedAgain {es rest : List Event} (p : (.again, es) ∈ paths exhausted .unknown) (tail : TerminalReturn 0 rest) :
      TerminalReturn 0 (es ++ rest)
  | early {n : Nat} {es : List Event} (p : (.returned .terminal, es) ∈ paths hasStep .unknown) : TerminalReturn (n+1) es
  | next {n : Nat} {es rest : List Event} (p : (.again, es) ∈ paths hasStep .unknown) (tail : TerminalReturn n rest) :
      TerminalReturn (n+1) (es ++ rest)

def expected : Nat → List Event
  | 0 => [.terminal]
  | n+1 => [.prepare, .fold] ++ expected n

theorem normal_calls {n es} (run : TerminalReturn n es) : es = expected n := by
  induction run with
  | exhausted p => exact (last _).mp p
  | exhaustedAgain p _ _ => exact False.elim (lastAgain _ p)
  | early p => exact False.elim (itemEarly _ p)
  | next p _ ih => rw [(itemAgain _).mp p, ih]; rfl

theorem public_w24_calls {es : List Event} (run : TerminalReturn schedule.levels.tail.length es) :
    es = [.prepare, .fold, .prepare, .fold, .prepare, .fold, .prepare, .fold, .prepare, .fold, .terminal] :=
  (normal_calls run).trans (by decide +kernel)

#audit_axioms ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch.normal_calls
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch.public_w24_calls
end ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch
