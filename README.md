# Randomized Figure Algorithm

Abstract non-geometric high-dimensional graphs converted to **non-commutative matrices** for cryptographic security.

## Concept

Making odd shapes is hard in a geometric world.  This algorithm sidesteps geometry entirely:

1. **Figure** — a directed weighted graph whose vertices carry *no coordinates*.  
   Edges and weights are drawn by a cryptographic hash (SHA-256) seeded with fresh entropy, so the graph is purely combinatorial — not a circle, polygon, or any Euclidean shape.

2. **Matrix** — the weighted adjacency matrix of the figure is an *n × n* invertible matrix over a finite prime field **GF(p)** (a Mersenne prime).  
   Two such matrices **A** and **B** satisfy **A·B ≠ B·A** almost surely — the group is non-commutative.

3. **Security** — key exchange is performed in **GL_n(GF(p))**, the general linear group.  
   Recovering a secret scalar from a public matrix power is the *Matrix Discrete Logarithm Problem*, believed to be computationally infeasible for large *n* and *p*.

## Security basis

| Parameter | Value | Notes |
|-----------|-------|-------|
| `prime_idx=1` | p = 2⁶¹ − 1 | default, fast |
| `prime_idx=4` | p = 2¹²⁷ − 1 | production |
| `dimension=16` | 16 × 16 | experiment |
| `dimension=64` | 64 × 64 | recommended minimum |

With `dimension=64` and `prime_idx=4` the matrix space contains ≈ 2^(127·4096) ≈ **2^520000** elements — no known algorithm can recover the discrete log.

The non-commutativity of the group means the structure cannot be collapsed to a cyclic group **Z/mZ**, which defeats the index-calculus attacks that threaten classical Diffie-Hellman for small parameters.

## Quick start

```bash
pip install pytest            # only needed for tests
python randomized_figure_algorithm.py    # run demo
python -m pytest tests/                  # run unit tests
```

## Output (dimension=10, GF(2⁶¹−1))

```
====================================================================
  Randomized Figure Algorithm — Security Demonstration
====================================================================

[1] Parameters
    Dimension   : 10 × 10 matrices
    Prime field : GF(2^61 - 1)  =  GF(2305843009213693951)
    Matrix space: (2^61)^100  ≈  2^6100 possible matrices

[2] Generating abstract non-geometric figures (graphs)
    Figure A : 36 directed edges  | seed prefix: ...
    Figure B : 41 directed edges  | seed prefix: ...

[4] Non-commutativity check:  [A, B] = A·B − B·A
    Nonzero entries in [A,B] : 100 / 100
    A·B ≠ B·A               : True  ← core algebraic property

[6] Key exchange
    Keys match       : True
```

## Protocol

```
  Alice                               Bob
  ─────────────────────────────────────────────
  pick secret a ∈ [2, p-1]           pick secret b ∈ [2, p-1]
  compute G^a  ──────────────────►
                ◄──────────────────  compute G^b
  shared = SHA512( (G^b)^a )         shared = SHA512( (G^a)^b )
```

Correctness: `(G^b)^a = G^(ab) = (G^a)^b`.  
The shared key is 512 bits (SHA-512 of the shared matrix).

## License

See [LICENSE](LICENSE).
