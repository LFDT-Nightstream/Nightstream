import Mathlib.Algebra.BigOperators.Field
import ProtogaLattice.Compression.Akita.Digest
import ProtogaLattice.Compression.Akita.Replay.Coupling

set_option autoImplicit false

namespace ProtogaLattice.Compression.Akita.Digest.Run

variable {Fs Challenge Msg Digest Output : Type}

/-- The output of the algorithm for the tables `fs` of `H_FS` and `hash` of `H_o`. -/
def eval (fs : Fs → Challenge) (hash : Msg → Digest) :
    Run Fs Challenge Msg Digest Output → Output
  | done output => output
  | challenge point next => (next (fs point)).eval fs hash
  | digest message next => (next (hash message)).eval fs hash

theorem eval_challenge (fs : Fs → Challenge) (hash : Msg → Digest) (point : Fs)
    (next : Challenge → Run Fs Challenge Msg Digest Output) :
    (challenge point next).eval fs hash = (next (fs point)).eval fs hash :=
  rfl

/-- The algorithm with `f` on its output. -/
def map {Other : Type} (f : Output → Other) :
    Run Fs Challenge Msg Digest Output → Run Fs Challenge Msg Digest Other
  | done output => done (f output)
  | challenge point next => challenge point fun answer => (next answer).map f
  | digest message next => digest message fun answer => (next answer).map f

theorem eval_map {Other : Type} (f : Output → Other) (fs : Fs → Challenge) (hash : Msg → Digest)
    (run : Run Fs Challenge Msg Digest Output) :
    (run.map f).eval fs hash = f (run.eval fs hash) := by
  induction run with
  | done output => rfl
  | challenge point next induction => exact induction (fs point)
  | digest message next induction => exact induction (hash message)

theorem Bound.map {Other : Type} (f : Output → Other)
    {run : Run Fs Challenge Msg Digest Output} {queries digests : ℕ}
    (bounded : run.Bound queries digests) : (run.map f).Bound queries digests := by
  induction bounded with
  | done output queries digests => exact .done _ _ _
  | challenge point next queries digests each induction =>
      exact .challenge point _ queries digests induction
  | digest message next queries digests each induction =>
      exact .digest message _ queries digests induction

end ProtogaLattice.Compression.Akita.Digest.Run
