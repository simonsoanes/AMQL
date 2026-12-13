# Cost budgets

The cost of a call is how much `Device.Cost` grows while the routine runs (all its launches together).
`docs/DEVICE.md` says how the device charges. The budgets below are checked on exactly these shapes; the
output must be bit-identical to the original kernel's at the same time.

A kernel that never calls `Mask.Branch` costs the same for any data of a given shape, so you can measure
your cost on any input of that shape.

## PackedGemv (`rows` x `cols`)

| rows | cols | original cost | budget |
|---:|---:|---:|---:|
| 64 | 256 | 67,904 | 960 |
| 96 | 512 | 135,488 | 1,730 |
| 101 | 203 | 44,168 | 990 |
| 33 | 393 | 104,072 | 1,350 |
| 37 | 1000 | 264,320 | 2,750 |
| 3 | 5000 | 160,320 | 9,040 |
| 512 | 40 | 8,060 | 890 |
| 200 | 777 | 410,596 | 5,600 |

## RouteTop2 (`n` scores)

The original's cost depends on the data (it branches); the figures are typical.

| n | original cost | budget |
|---:|---:|---:|
| 200 | about 2,900 | 545 |
| 1000 | about 10,000 | 775 |
| 5000 | about 21,000 | 1,270 |
| 40000 | about 110,000 | 3,780 |
| 100003 | about 285,000 | 8,100 |

## ChunkedDot (`n` elements)

| n | original cost | budget |
|---:|---:|---:|
| 100 | 2,256 | 510 |
| 1536 | 25,456 | 1,420 |
| 1537 | 25,464 | 1,800 |
| 5000 | 26,040 | 1,905 |
| 28800 | 128,352 | 6,750 |
| 100003 | 435,280 | 21,320 |

## Every other shape

For any shape that is not in a table: when the original kernel costs more than 5,000 on an input, the new
kernel must cost at most one third of that on the same input. (Below 5,000 there is no cost requirement,
only the bits.)

## What the inputs look like

- Floats mix magnitudes from 1e-3 to 1e8 with both signs, and include `+0` and `-0`. A sum taken in any
  order but the original's rounds differently, and the sign of a zero result is checked like every other bit.
- Packed weight words are random in every bit, also in the nibbles past the last column of a row.
- Scores may repeat many times, and may all be zeros of either sign. They are always finite.
- Shapes: any `rows >= 1`, `cols >= 1`, `n >= 1`. That includes one row, one column, sizes one past a
  multiple of 8, 32, 48 or 64, rows of more than 2048 packed words, and more chunks than a block's shared
  memory has words.
