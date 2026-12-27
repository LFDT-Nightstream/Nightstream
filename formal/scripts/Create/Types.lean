namespace CreateHistory
structure Cell where
  row : Nat
  col : Nat
  value : Nat
  deriving Inhabited
abbrev Matrices := Array (Array Cell)
structure Block where
  cells : Matrices
  spans : Array Nat
  rows : Nat
  values : Array Nat
end CreateHistory
