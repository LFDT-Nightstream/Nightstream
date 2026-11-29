//! SPEC.md Algorithm 10, step 11.

const Q: u128 = 18_446_744_073_709_551_557;

#[derive(Clone, Copy)]
pub(crate) struct Word {
    pub(crate) c0: u64,
    pub(crate) c1: u64,
}

fn add_base(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % Q) as u64
}

fn mul_base(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % Q) as u64
}

impl Word {
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self {
            c0: add_base(self.c0, rhs.c0),
            c1: add_base(self.c1, rhs.c1),
        }
    }

    pub(crate) fn mul(self, rhs: Self) -> Self {
        let bd = mul_base(self.c1, rhs.c1);
        Self {
            c0: add_base(mul_base(self.c0, rhs.c0), add_base(bd, bd)),
            c1: add_base(mul_base(self.c0, rhs.c1), mul_base(self.c1, rhs.c0)),
        }
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        self.add(rhs.mul(Self {
            c0: (Q - 1) as u64,
            c1: 0,
        }))
    }

    pub(crate) fn agrees(self, rhs: Self) -> bool {
        self.c0 == rhs.c0 && self.c1 == rhs.c1
    }

    pub(crate) fn one_minus(self) -> Self {
        let minus_one = (Q - 1) as u64;
        Self {
            c0: add_base(1, mul_base(self.c0, minus_one)),
            c1: mul_base(self.c1, minus_one),
        }
    }
}

pub(crate) struct Opening<'a> {
    pub(crate) commitment: &'a [u8],
    pub(crate) point: Vec<Word>,
    pub(crate) value: Word,
}

pub(crate) fn requests<'a>(
    key: (&'a [u8], Word),
    witness: (&'a [u8], Word),
    inverse: (&'a [u8], Word),
    mut zeta: Vec<Word>,
    row: &[Word],
    rho: Vec<Word>,
    span: usize,
    inverse_vars: usize,
) -> [Opening<'a>; 3] {
    zeta.extend_from_slice(row);
    let mut inverse_point = rho[..span].to_vec();
    if inverse_point.len() < inverse_vars {
        inverse_point.resize(inverse_vars, Word { c0: 0, c1: 0 });
    }
    [
        Opening {
            commitment: key.0,
            point: zeta,
            value: key.1,
        },
        Opening {
            commitment: witness.0,
            point: rho,
            value: witness.1,
        },
        Opening {
            commitment: inverse.0,
            point: inverse_point,
            value: inverse.1,
        },
    ]
}

impl Word {
    pub(crate) const ZERO: Self = Self { c0: 0, c1: 0 };
    pub(crate) const ONE: Self = Self { c0: 1, c1: 0 };

    pub(crate) fn pow(self, exponent: u128) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }
        let half = self.pow(exponent / 2);
        let square = half.mul(half);
        if exponent % 2 == 1 {
            square.mul(self)
        } else {
            square
        }
    }
}

pub(crate) fn row_point(omega: Word) -> Option<([Word; 5], Word)> {
    let mut coordinates = [Word::ONE; 5];
    let mut i = 0;
    let (mut scale, mut power) = (Word::ONE, omega);
    while i < coordinates.len() {
        let sum = Word::ONE.add(power);
        if sum.c0 == 0 && sum.c1 == 0 {
            return None;
        }
        coordinates[i] = power.mul(sum.pow(Q * Q - 2));
        scale = scale.mul(sum);
        power = power.mul(power);
        i += 1;
    }
    Some((coordinates, scale))
}
