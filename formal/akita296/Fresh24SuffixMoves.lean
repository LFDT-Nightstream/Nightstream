import Fresh24SuffixProjection

namespace ProtogaLattice.Akita.Fresh24.NativeSuffix

def suffixMoves : List (Nat × Rhs) := [
  (67, .use (.read (.field (.local 59) 0))),
  (94, .use (.constant 557)),
  (95, .use (.constant 557)),
  (96, .use (.constant 557)),
  (58, .use (.read (.local 67))),
  (96, .use (.constant 556)),
  (69, .use (.read (.field (.local 58) 0))),
  (70, .use (.read (.field (.local 58) 3))),
  (95, .use (.constant 556)),
  (71, .use (.read (.field (.local 58) 2))),
  (72, .aggregate 14 (some 0) []),
  (73, .use (.read (.field (.deref (.local 18)) 2))),
  (94, .use (.constant 556)),
  (74, .use (.read (.field (.local 58) 1))),
  (68, .aggregate 179 none [(.read (.local 69)), (.read (.local 70)), (.read (.local 71)), (.read (.local 72)), (.read (.local 73)), (.read (.local 74))]),
  (5, .use (.read (.local 68))),
  (94, .use (.constant 556)),
  (95, .use (.constant 556)),
  (96, .use (.constant 556)),
  (97, .use (.constant 556))]

end ProtogaLattice.Akita.Fresh24.NativeSuffix
