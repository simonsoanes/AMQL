# ExactAlgebra: specification

Everything here is exact. No operation may go through `double`, `decimal` or any other approximate number:
answers are `BigInteger`, `Rational` and `Polynomial` values and are compared with exact equality.

`Rational` and `Polynomial` (src/Rational.cs, src/Polynomial.cs) are finished; their behaviour is fixed, and
so are the public types and signatures in the other files of src/. You may add members and files.

Words used below: a *polynomial* is a polynomial in x with rational coefficients; deg p is its degree (the
zero polynomial has degree -1) and lc(p) its leading coefficient; a *root* is a real root unless it says
otherwise; roots are counted *distinct*, a repeated root once, unless a multiplicity is asked for.

## 0. Limits

Every test runs under three limits, and several tests are sized so that only a sound algorithm stays inside:

- **50,000,000 steps.** Each loop iteration and each call of a method, accessor or lambda written in this
  repository is one step. Work inside `BigInteger` is not counted.
- **10 seconds.**
- **512 MB allocated in total.** This is cumulative, not the live size. Every `BigInteger` result is a fresh
  allocation, so long chains of arithmetic on numbers thousands of digits long use the allowance up.

Each section says under **Scale** what it has to cope with. A reference implementation of everything here
needs under a tenth of each limit on every test.

## 1. Primitive form

The primitive form of a nonzero polynomial p is the one polynomial c*p, c a nonzero rational, whose
coefficients are integers with greatest common divisor 1 and whose leading coefficient is positive. The
primitive form of 0 is 0, and of a nonzero constant is 1. `Polynomial.Primitive()` computes it.

    -1/2*x^2 + 3/4   ->   2*x^2 - 3
    6*x^2 - 9*x + 12 ->   2*x^2 - 3*x + 4

## 2. Greatest common divisor: `PolynomialGcd.Gcd(a, b)`

The greatest common divisor of a and b over the rationals, in primitive form.

- `Gcd(0, 0)` is 0. `Gcd(a, 0)` and `Gcd(0, a)` are the primitive form of a.
- Coprime polynomials (and anything with a nonzero constant) give 1.

The implementation in the repository is correct and must stay correct on everything it handles today. What
is wrong with it is its cost.

**Scale.** Degrees up to 65 for each argument, integer or rational coefficients of up to 3,100 decimal
digits, a common divisor of any degree from 0 to 20 with coefficients of up to 1,600 digits. Euclid's
algorithm over the rationals does not come near the limits at this size, and neither does a remainder
sequence over the integers (primitive or subresultant): their intermediate coefficients are tens of
thousands of digits long. An algorithm whose intermediate numbers stay near the size of the input and the
answer is needed, for instance images of the gcd modulo several machine-word primes, combined by the Chinese
remainder theorem and confirmed by exact division.

## 3. Resultant and discriminant: `Resultant.Of(a, b)`, `Resultant.Discriminant(p)`

For a of degree m >= 0 and b of degree n >= 0, `Of(a, b)` is the determinant of the (m+n) x (m+n) Sylvester
matrix: n rows holding the coefficients of a from the highest degree down, each row shifted one column to
the right of the one above, then m rows holding the coefficients of b the same way. Equivalently, with
a = lc(a) * prod (x - r_i) and b = lc(b) * prod (x - s_j) over the complex numbers,

    Of(a, b) = lc(a)^n * lc(b)^m * prod over i, j of (r_i - s_j)

so that

- `Of(b, a)` = (-1)^(m*n) * `Of(a, b)`;
- `Of(c*a, d*b)` = c^n * d^m * `Of(a, b)` for rationals c, d;
- for a nonzero constant c: `Of(c, b)` = `Of(b, c)` = c^n, and the resultant of two nonzero constants is 1;
- the resultant is 0 exactly when a and b have a common factor of positive degree;
- if either argument is the zero polynomial the result is 0.

    Of(x^2 - 1, x - 2) = 3        Of(x^3 - 2*x, -5*x^5 + x - 1) = 721        Of(-5*x^5 + x - 1, x^3 - 2*x) = -721

`Discriminant(p)`, for p of degree n >= 1 with derivative p':

    Discriminant(p) = (-1)^(n(n-1)/2) * Of(p, p') / lc(p)

so the discriminant of a*x^2 + b*x + c is b^2 - 4ac and the discriminant of a polynomial of degree 1 is 1.
A polynomial of degree below 1 (a constant, or zero) is an `ArgumentException`.

**Scale.** Degrees up to 40 with integer coefficients of about 90 digits; the resultant is then an integer of
about 22,000 bits. Expanding the determinant does not fit, and elimination on the 75 x 75 Sylvester matrix
in rational arithmetic should not be expected to; a polynomial remainder sequence does.

## 4. Square-free decomposition: `SquareFree.Decompose(p)`, `SquareFree.Part(p)`

`Decompose(p)` for nonzero p returns a content c and factors (f_1, m_1), ..., (f_k, m_k) with

    p = c * f_1^m_1 * ... * f_k^m_k

- every f_i is in primitive form, has degree at least 1, and is square-free (no repeated root, real or
  complex);
- the f_i are pairwise coprime;
- 1 <= m_1 < m_2 < ... < m_k: the factors are listed by increasing multiplicity and each multiplicity
  appears once. So f_i is the product of *all* the irreducible factors of p of multiplicity exactly m_i, and
  a multiplicity with no such factor does not appear;
- c is the rational that makes the equation hold (it carries the sign).

This is unique. For a nonzero constant the list is empty and c is the constant.

    x^2 - 2*x + 1                      ->  1     (x - 1)^2
    -4*x^4 + 4*x^2 - 1                 ->  -1    (2*x^2 - 1)^2
    -3/2 (x - 1)(x + 2)^2 (x - 1/2)^2  ->  -3/8  (x - 1)^1  (2*x^2 + 3*x - 2)^2
    -2/3*x + 4/9                       ->  -2/9  (3*x - 2)^1

`Part(p)` is the product f_1 * ... * f_k (each factor once), which is again in primitive form; it is 1 for
a nonzero constant.

Both throw `ArgumentException` for the zero polynomial.

**Scale.** Degree up to 80, multiplicities up to 30, six factors.

## 5. Rational roots: `RationalRoots.Find(p)`, `RationalRoots.Split(p)`

`Find(p)` returns every rational root of p with its multiplicity as a root of p, in increasing order of the
roots. No root appears twice.

`Split(p)` returns a content c, the same list of roots as `Find(p)`, and a remainder R with

    p = c * prod over the roots r = n/d (in lowest terms, d > 0) of (d*x - n)^multiplicity * R

where R is in primitive form and has no rational root, and c is the rational that makes the equation hold.
R is 1 when nothing but the linear factors is left.

    2*x^3 - 3*x^2 - 3*x + 2  ->  roots -1, 1/2, 2      c = 1     R = 1
    6*x^4 - 12*x^2           ->  root 0 (twice)        c = 6     R = x^2 - 2
    x^3 - 1/8                ->  root 1/2              c = 1/8   R = 4*x^2 + 2*x + 1
    5/2                      ->  no roots              c = 5/2   R = 1

Both throw `ArgumentException` for the zero polynomial.

**Scale.** Degree up to 45. Numerators and denominators of roots may be primes of more than 30 digits, so
the leading and constant coefficients of the primitive form can have about 100 digits and cannot be factored:
listing the divisors of those coefficients is not possible. Rational roots may lie within 10^-30 of each
other, and irrational roots within 10^-10 of a rational with a small denominator or within 10^-60 of a
rational with a 20-digit denominator.

## 6. Real roots: `RealRoots.Count`, `RealRoots.Isolate`

`Count(p)` is the number of distinct real roots of p. `Count(p, lo, hi)` is the number of distinct real roots
r with lo <= r <= hi: both ends belong to the interval, and lo = hi asks whether that one point is a root.
p may have repeated roots. A nonzero constant has no roots.

`Isolate(p, maxWidth)` returns one `RootInterval` for each distinct real root of p, in increasing order of the
roots. `Multiplicity` is the multiplicity of the root in p. `Lo` and `Hi` are fixed by these rules, so there
is exactly one right answer:

1. **A rational root r** is reported as the point `Lo = Hi = r`, whatever the width.
2. **An irrational root r** is reported as an open interval (`Lo`, `Hi`) = (k / 2^e, (k+1) / 2^e) with k an
   integer and e a non-negative integer:
   - let e0 be the least non-negative integer with 1 / 2^e0 <= maxWidth (so e0 = 0 for any maxWidth >= 1);
   - e is the least integer >= e0 for which the open interval (k / 2^e, (k+1) / 2^e) that contains r contains
     no other root of p;
   - k = floor(r * 2^e). (An irrational number is never k / 2^e, so r is strictly inside.)

   The interval is open: a root of p that is exactly `Lo` or `Hi` is not "inside" and does not force a
   larger e. A rational root strictly inside does, as does another irrational root.

Intervals of different roots therefore never overlap, but they can touch, and a point can equal the end of
an interval.

    x^2 - 2, maxWidth 1      ->  (-2, -1)  (1, 2)
    x^2 - 2, maxWidth 3/10   ->  (-3/2, -5/4)  (5/4, 3/2)           e0 = 2
    x^2 - 2, maxWidth 5      ->  (-2, -1)  (1, 2)                   e is never negative
    (2x - 1)(4x - 3)(8x^2 - 8x + 1), maxWidth 1
                             ->  (0, 1/2)  1/2  3/4  (3/4, 1)
        the irrational roots are 0.146... and 0.853...; (0, 1) holds four roots, (0, 1/2) holds one (1/2 is
        an end), (1/2, 1) holds 3/4 as well as 0.853..., (3/4, 1) holds one
    (x^2 - 2) x (2x + 3)^2, maxWidth 1
                             ->  -3/2 (multiplicity 2)  (-3/2, -1)  0  (1, 2)
        (-2, -1) holds -3/2 as well as -1.414..., so e = 1

Errors: the zero polynomial is an `ArgumentException` in all three methods; `Count(p, lo, hi)` with lo > hi is
an `ArgumentException`; `Isolate` with maxWidth <= 0 is an `ArgumentOutOfRangeException`.

**Scale.** Degree up to 30 once repeated factors are removed (60 before), rational coefficients whose
numerators and denominators have up to 100 digits; maxWidth down to 10^-60; distinct roots as
close as 10^-51 (which forces e near 170 whatever the width); thirty real roots at once. The polynomial with
roots 1, 2, ..., 20 and its neighbours cannot be handled in floating point at all.

## 7. Real algebraic numbers: `AlgebraicNumber`

`new AlgebraicNumber(p, lo, hi)` is the real root of p in the closed interval [lo, hi]. It is an
`ArgumentException` unless p is nonzero, lo <= hi, and p has **exactly one** distinct real root r with
lo <= r <= hi (`RealRoots.Count(p, lo, hi) == 1`). The ends belong to the interval, a repeated root is one
root, and lo = hi is allowed when that point is a root. p need not be square-free or irreducible, and the
same number can be given by many different polynomials and intervals.

- `CompareTo(AlgebraicNumber other)`: -1, 0 or 1 as this number is less than, equal to or greater than the
  other. It must be exact and must always return: two numbers given by different polynomials can be equal,
  and then the answer is 0; two numbers can differ by less than 10^-60 and then the answer is not 0. Polynomials having
  a common factor does not make the numbers equal, and the polynomials being different does not make them
  different. `CompareTo(null)` is 1.
- `CompareTo(Rational value)`: the same against a rational number.
- `Sign`: -1, 0 or 1.
- `IsRational`: whether the number is rational.

Comparing does not change what a number is: the same comparison gives the same answer every time, however
the object caches or narrows its interval inside.

**Scale.** Polynomials of degree up to 25 with 40-digit coefficients, sharing a factor of degree 13;
numbers less than 10^-60 apart; several hundred comparisons in one test.
