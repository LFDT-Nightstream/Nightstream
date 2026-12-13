import W24ErrorTable

namespace ProtogaLattice.Akita.Fresh24.Moments

set_option maxRecDepth 16384
set_option maxHeartbeats 5000000

def data128 : Table := eval% generate p128
def data64 : Table := eval% generate p64

example : check p64 #[] 0 = false := by decide +kernel

example : check p128 #[] 0 = false := by decide +kernel

theorem valid128 : ∀ r : Fin 8, check p128 data128 r := by
  intro r
  fin_cases r <;> as_aux_lemma => decide +kernel

theorem valid64 : ∀ r : Fin 14, check p64 data64 r := by
  intro r
  fin_cases r <;> as_aux_lemma => decide +kernel

end ProtogaLattice.Akita.Fresh24.Moments
