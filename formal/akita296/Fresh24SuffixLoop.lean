namespace ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch

inductive Event | prepare | fold | terminal
  deriving DecidableEq

inductive Source | unknown | early | terminal
  deriving DecidableEq

inductive Exit | returned (s : Source) | again | fall
  deriving DecidableEq

inductive Program
  | ret | again | fall
  | emit (e : Event) (next : Program)
  | write (s : Source) (next : Program)
  | either (left right : Program)

def paths : Program → Source → List (Exit × List Event)
  | .ret, s => [(.returned s, [])]
  | .again, _ => [(.again, [])]
  | .fall, _ => [(.fall, [])]
  | .emit e p, s => (paths p s).map fun (x, es) => (x, e :: es)
  | .write t p, _ => paths p t
  | .either l r, s => paths l s ++ paths r s

end ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch
