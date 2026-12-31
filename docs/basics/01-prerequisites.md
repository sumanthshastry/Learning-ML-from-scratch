# Stage 1 · Prerequisites: maths and tools

← [Stage 0 · What ML is](./00-what-is-ml.md) · [Roadmap](../BASICS.md) · Next: [Stage 2 · The ML workflow](./02-ml-workflow.md) →

The data structures and statistics every later stage uses.

---

## 1. Tensors

A tensor is a container data structure used to store numbers.

| Tensor | Meaning | Example |
| --- | --- | --- |
| 0D / scalar | A single number with magnitude only, no axes | `64`, `3.14` |
| 1D / vector | An ordered array of numbers along one axis | `[1, 2, 3]` |
| 2D / matrix | A rectangular grid of numbers in rows and columns (two axes) | `[[1, 2, 3], [4, 5, 6]]` |

- Number of dimensions = rank = number of axes.
- Shape = number of items along each axis. Example: a 3x3 matrix has shape 3x3.
- Size = total number of items. Example: 3x3 = 9.

---

## To learn

- Tensors: 3D and higher, and how NumPy arrays map to them.
- Statistics: confidence interval, probability density function (PDF).
- Covariance vs correlation.
