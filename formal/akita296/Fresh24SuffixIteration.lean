import Fresh24SuffixLoop

namespace ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch

def exhausted : Program :=
  (.either (.emit .terminal (.write .terminal .ret)) (.write .early .ret))

def hasStep : Program :=
  (.either (.either (.write .early .ret) (.emit .prepare (.either (.emit .fold (.either .again (.write .early .ret))) (.write .early .ret)))) (.write .early .ret))

end ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch
