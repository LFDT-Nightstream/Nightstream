import tests.Meta.AxiomAudit
namespace W24.NativeQueries
inductive Guard | hasE | hasT | digestE | digestT deriving DecidableEq
inductive Query | e | t deriving DecidableEq
structure Path where
  guards : List (Guard × Bool)
  asks : List Query
  ok : Bool
  deriving DecidableEq
def paths : List Path := [
  ⟨[⟨.hasE, true⟩, ⟨.hasT, true⟩, ⟨.digestE, false⟩], [.e], false⟩,
  ⟨[⟨.hasE, true⟩, ⟨.hasT, true⟩, ⟨.digestE, true⟩, ⟨.digestT, false⟩], [.e, .t], false⟩,
  ⟨[⟨.hasE, true⟩, ⟨.hasT, true⟩, ⟨.digestE, true⟩, ⟨.digestT, true⟩], [.e, .t], true⟩,
  ⟨[⟨.hasE, true⟩, ⟨.hasT, false⟩], [], false⟩,
  ⟨[⟨.hasE, false⟩], [], false⟩]
end W24.NativeQueries
