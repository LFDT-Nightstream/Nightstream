import FinalLemmas
namespace FinalRows
theorem joinValue (f : Nat → Nat) (s a b x y z : Nat)
    (hx : portion f s a = x) (hy : portion f (s+a) b = y) (sum : x + y = z) :
    portion f s (a+b) = z := (portion_join f s a b).trans ((congrArg₂ Nat.add hx hy).trans sum)
end FinalRows
