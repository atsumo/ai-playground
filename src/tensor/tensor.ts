// Tensor class - Float32Array-backed multi-dimensional tensor
// All operations return new Tensors (immutable style)

export class Tensor {
  data: Float32Array;
  shape: number[];
  strides: number[];
  grad: Float32Array | null = null;

  constructor(data: Float32Array, shape: number[]) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (data.length !== size) {
      throw new Error(`Data length ${data.length} doesn't match shape [${shape}] (size=${size})`);
    }
    this.data = data;
    this.shape = shape;
    this.strides = Tensor.computeStrides(shape);
  }

  get size(): number {
    return this.data.length;
  }

  get ndim(): number {
    return this.shape.length;
  }

  private static computeStrides(shape: number[]): number[] {
    const strides = new Array(shape.length);
    let stride = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
      strides[i] = stride;
      stride *= shape[i];
    }
    return strides;
  }

  // --- Construction ---

  static zeros(shape: number[]): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    return new Tensor(new Float32Array(size), [...shape]);
  }

  static ones(shape: number[]): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size).fill(1);
    return new Tensor(data, [...shape]);
  }

  static full(shape: number[], value: number): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size).fill(value);
    return new Tensor(data, [...shape]);
  }

  // Uniform random [0, 1)
  static rand(shape: number[]): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      data[i] = Math.random();
    }
    return new Tensor(data, [...shape]);
  }

  // Normal distribution via Box-Muller transform
  static randn(shape: number[], mean = 0, std = 1): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size);
    for (let i = 0; i < size; i += 2) {
      const u1 = Math.random() || 1e-10; // avoid log(0)
      const u2 = Math.random();
      const r = Math.sqrt(-2 * Math.log(u1));
      const theta = 2 * Math.PI * u2;
      data[i] = mean + std * r * Math.cos(theta);
      if (i + 1 < size) {
        data[i + 1] = mean + std * r * Math.sin(theta);
      }
    }
    return new Tensor(data, [...shape]);
  }

  // Kaiming/He initialization: N(0, sqrt(2/fan_in))
  static kaiming(shape: number[]): Tensor {
    const fanIn = shape.length >= 2 ? shape[shape.length - 2] : shape[0];
    return Tensor.randn(shape, 0, Math.sqrt(2 / fanIn));
  }

  static from(array: number[] | number[][]): Tensor {
    if (Array.isArray(array[0])) {
      const rows = array as number[][];
      const shape = [rows.length, rows[0].length];
      const data = new Float32Array(shape[0] * shape[1]);
      for (let i = 0; i < rows.length; i++) {
        for (let j = 0; j < rows[0].length; j++) {
          data[i * shape[1] + j] = rows[i][j];
        }
      }
      return new Tensor(data, shape);
    }
    const flat = array as number[];
    return new Tensor(new Float32Array(flat), [flat.length]);
  }

  // --- Indexing ---

  private flatIndex(...indices: number[]): number {
    let idx = 0;
    for (let i = 0; i < indices.length; i++) {
      idx += indices[i] * this.strides[i];
    }
    return idx;
  }

  get(...indices: number[]): number {
    return this.data[this.flatIndex(...indices)];
  }

  set(value: number, ...indices: number[]): void {
    this.data[this.flatIndex(...indices)] = value;
  }

  // --- Element-wise arithmetic ---

  add(other: Tensor): Tensor {
    this.assertSameShape(other);
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] + other.data[i];
    }
    return new Tensor(result, [...this.shape]);
  }

  sub(other: Tensor): Tensor {
    this.assertSameShape(other);
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] - other.data[i];
    }
    return new Tensor(result, [...this.shape]);
  }

  mul(other: Tensor): Tensor {
    this.assertSameShape(other);
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] * other.data[i];
    }
    return new Tensor(result, [...this.shape]);
  }

  div(other: Tensor): Tensor {
    this.assertSameShape(other);
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] / other.data[i];
    }
    return new Tensor(result, [...this.shape]);
  }

  scale(scalar: number): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] * scalar;
    }
    return new Tensor(result, [...this.shape]);
  }

  addScalar(scalar: number): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] + scalar;
    }
    return new Tensor(result, [...this.shape]);
  }

  // --- Math functions ---

  exp(): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = Math.exp(this.data[i]);
    }
    return new Tensor(result, [...this.shape]);
  }

  log(): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = Math.log(this.data[i]);
    }
    return new Tensor(result, [...this.shape]);
  }

  sqrt(): Tensor {
    const result = new Float32Array(this.size);
    for (let i = 0; i < this.size; i++) {
      result[i] = Math.sqrt(this.data[i]);
    }
    return new Tensor(result, [...this.shape]);
  }

  neg(): Tensor {
    return this.scale(-1);
  }

  // --- Reductions ---

  // Sum along an axis (or all elements if axis is undefined)
  sum(axis?: number): Tensor {
    if (axis === undefined) {
      let s = 0;
      for (let i = 0; i < this.size; i++) s += this.data[i];
      return new Tensor(new Float32Array([s]), [1]);
    }

    if (axis < 0) axis += this.ndim;
    const newShape = this.shape.filter((_, i) => i !== axis);
    if (newShape.length === 0) newShape.push(1);
    const result = Tensor.zeros(newShape);

    const outerSize = this.shape.slice(0, axis).reduce((a, b) => a * b, 1);
    const axisSize = this.shape[axis];
    const innerSize = this.shape.slice(axis + 1).reduce((a, b) => a * b, 1);

    for (let o = 0; o < outerSize; o++) {
      for (let k = 0; k < axisSize; k++) {
        for (let inner = 0; inner < innerSize; inner++) {
          const srcIdx = o * axisSize * innerSize + k * innerSize + inner;
          const dstIdx = o * innerSize + inner;
          result.data[dstIdx] += this.data[srcIdx];
        }
      }
    }
    return result;
  }

  // Max along an axis
  max(axis?: number): Tensor {
    if (axis === undefined) {
      let m = -Infinity;
      for (let i = 0; i < this.size; i++) {
        if (this.data[i] > m) m = this.data[i];
      }
      return new Tensor(new Float32Array([m]), [1]);
    }

    if (axis < 0) axis += this.ndim;
    const newShape = this.shape.filter((_, i) => i !== axis);
    if (newShape.length === 0) newShape.push(1);
    const result = Tensor.full(newShape, -Infinity);

    const outerSize = this.shape.slice(0, axis).reduce((a, b) => a * b, 1);
    const axisSize = this.shape[axis];
    const innerSize = this.shape.slice(axis + 1).reduce((a, b) => a * b, 1);

    for (let o = 0; o < outerSize; o++) {
      for (let k = 0; k < axisSize; k++) {
        for (let inner = 0; inner < innerSize; inner++) {
          const srcIdx = o * axisSize * innerSize + k * innerSize + inner;
          const dstIdx = o * innerSize + inner;
          if (this.data[srcIdx] > result.data[dstIdx]) {
            result.data[dstIdx] = this.data[srcIdx];
          }
        }
      }
    }
    return result;
  }

  mean(axis?: number): Tensor {
    if (axis === undefined) {
      const s = this.sum();
      return s.scale(1 / this.size);
    }
    if (axis < 0) axis += this.ndim;
    const s = this.sum(axis);
    return s.scale(1 / this.shape[axis]);
  }

  // --- Linear algebra ---

  // Matrix multiply: supports 2D (M,K) x (K,N) and 3D batched (B,M,K) x (B,K,N)
  matmul(other: Tensor): Tensor {
    if (this.ndim === 2 && other.ndim === 2) {
      return this.matmul2d(other);
    }
    if (this.ndim === 3 && other.ndim === 3) {
      return this.matmul3d(other);
    }
    // 3D x 2D: broadcast the 2D matrix across batches
    if (this.ndim === 3 && other.ndim === 2) {
      const [B, M, K] = this.shape;
      const [K2, N] = other.shape;
      if (K !== K2) throw new Error(`matmul shape mismatch: [${this.shape}] x [${other.shape}]`);
      const result = new Float32Array(B * M * N);
      for (let b = 0; b < B; b++) {
        for (let i = 0; i < M; i++) {
          for (let j = 0; j < N; j++) {
            let sum = 0;
            for (let k = 0; k < K; k++) {
              sum += this.data[b * M * K + i * K + k] * other.data[k * N + j];
            }
            result[b * M * N + i * N + j] = sum;
          }
        }
      }
      return new Tensor(result, [B, M, N]);
    }
    throw new Error(`matmul not supported for shapes [${this.shape}] and [${other.shape}]`);
  }

  private matmul2d(other: Tensor): Tensor {
    const [M, K] = this.shape;
    const [K2, N] = other.shape;
    if (K !== K2) throw new Error(`matmul shape mismatch: [${M},${K}] x [${K2},${N}]`);
    const result = new Float32Array(M * N);
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < N; j++) {
        let sum = 0;
        for (let k = 0; k < K; k++) {
          sum += this.data[i * K + k] * other.data[k * N + j];
        }
        result[i * N + j] = sum;
      }
    }
    return new Tensor(result, [M, N]);
  }

  private matmul3d(other: Tensor): Tensor {
    const [B, M, K] = this.shape;
    const [B2, K2, N] = other.shape;
    if (B !== B2 || K !== K2) {
      throw new Error(`matmul shape mismatch: [${this.shape}] x [${other.shape}]`);
    }
    const result = new Float32Array(B * M * N);
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
          let sum = 0;
          for (let k = 0; k < K; k++) {
            sum += this.data[b * M * K + i * K + k] * other.data[b * K * N + k * N + j];
          }
          result[b * M * N + i * N + j] = sum;
        }
      }
    }
    return new Tensor(result, [B, M, N]);
  }

  // Transpose last two dimensions
  transpose(): Tensor {
    if (this.ndim === 1) return this.clone();

    if (this.ndim === 2) {
      const [M, N] = this.shape;
      const result = new Float32Array(this.size);
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
          result[j * M + i] = this.data[i * N + j];
        }
      }
      return new Tensor(result, [N, M]);
    }

    // 3D+: transpose last two dims
    const newShape = [...this.shape];
    const n = this.ndim;
    [newShape[n - 2], newShape[n - 1]] = [newShape[n - 1], newShape[n - 2]];

    const batchSize = this.shape.slice(0, -2).reduce((a, b) => a * b, 1);
    const M = this.shape[n - 2];
    const N = this.shape[n - 1];
    const result = new Float32Array(this.size);

    for (let b = 0; b < batchSize; b++) {
      const offset = b * M * N;
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
          result[offset + j * M + i] = this.data[offset + i * N + j];
        }
      }
    }
    return new Tensor(result, newShape);
  }

  // --- Reshaping ---

  reshape(newShape: number[]): Tensor {
    const size = newShape.reduce((a, b) => a * b, 1);
    if (size !== this.size) {
      throw new Error(`Cannot reshape [${this.shape}] (size=${this.size}) to [${newShape}] (size=${size})`);
    }
    return new Tensor(new Float32Array(this.data), [...newShape]);
  }

  // Slice along a specific dimension
  slice(dim: number, start: number, end: number): Tensor {
    if (dim < 0) dim += this.ndim;
    const newShape = [...this.shape];
    newShape[dim] = end - start;

    const outerSize = this.shape.slice(0, dim).reduce((a, b) => a * b, 1);
    const innerSize = this.shape.slice(dim + 1).reduce((a, b) => a * b, 1);
    const sliceLen = end - start;
    const result = new Float32Array(newShape.reduce((a, b) => a * b, 1));

    for (let o = 0; o < outerSize; o++) {
      for (let s = 0; s < sliceLen; s++) {
        const srcStart = (o * this.shape[dim] + start + s) * innerSize;
        const dstStart = (o * sliceLen + s) * innerSize;
        for (let inner = 0; inner < innerSize; inner++) {
          result[dstStart + inner] = this.data[srcStart + inner];
        }
      }
    }
    return new Tensor(result, newShape);
  }

  // Unsqueeze: add a dimension of size 1 at the given axis
  unsqueeze(axis: number): Tensor {
    const newShape = [...this.shape];
    newShape.splice(axis, 0, 1);
    return this.reshape(newShape);
  }

  // Squeeze: remove a dimension of size 1 at the given axis
  squeeze(axis: number): Tensor {
    if (this.shape[axis] !== 1) {
      throw new Error(`Cannot squeeze axis ${axis} with size ${this.shape[axis]}`);
    }
    const newShape = this.shape.filter((_, i) => i !== axis);
    if (newShape.length === 0) newShape.push(1);
    return this.reshape(newShape);
  }

  // --- Softmax (along last dimension) ---

  softmax(): Tensor {
    const lastDim = this.shape[this.ndim - 1];
    const outerSize = this.size / lastDim;
    const result = new Float32Array(this.size);

    for (let o = 0; o < outerSize; o++) {
      const offset = o * lastDim;

      // Find max for numerical stability
      let maxVal = -Infinity;
      for (let i = 0; i < lastDim; i++) {
        if (this.data[offset + i] > maxVal) maxVal = this.data[offset + i];
      }

      // Compute exp and sum
      let sumExp = 0;
      for (let i = 0; i < lastDim; i++) {
        result[offset + i] = Math.exp(this.data[offset + i] - maxVal);
        sumExp += result[offset + i];
      }

      // Normalize
      for (let i = 0; i < lastDim; i++) {
        result[offset + i] /= sumExp;
      }
    }
    return new Tensor(result, [...this.shape]);
  }

  // --- Broadcasting helpers ---

  // Add a tensor that has fewer dimensions (broadcast along missing dims)
  addBroadcast(other: Tensor): Tensor {
    if (other.ndim === this.ndim) return this.add(other);

    // other should be broadcastable to this shape
    // e.g., this: [B, S, D], other: [D] or [1, D]
    const result = new Float32Array(this.size);
    const otherSize = other.size;
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] + other.data[i % otherSize];
    }
    return new Tensor(result, [...this.shape]);
  }

  mulBroadcast(other: Tensor): Tensor {
    if (other.ndim === this.ndim) return this.mul(other);
    const result = new Float32Array(this.size);
    const otherSize = other.size;
    for (let i = 0; i < this.size; i++) {
      result[i] = this.data[i] * other.data[i % otherSize];
    }
    return new Tensor(result, [...this.shape]);
  }

  // --- Gradient support ---

  initGrad(): void {
    if (!this.grad) {
      this.grad = new Float32Array(this.size);
    }
  }

  zeroGrad(): void {
    if (this.grad) {
      this.grad.fill(0);
    }
  }

  // --- Utility ---

  clone(): Tensor {
    return new Tensor(new Float32Array(this.data), [...this.shape]);
  }

  private assertSameShape(other: Tensor): void {
    if (this.shape.length !== other.shape.length ||
        !this.shape.every((s, i) => s === other.shape[i])) {
      throw new Error(`Shape mismatch: [${this.shape}] vs [${other.shape}]`);
    }
  }

  print(label?: string): void {
    if (label) console.log(`${label}:`);
    console.log(`  shape: [${this.shape}]`);
    if (this.size <= 20) {
      console.log(`  data: [${Array.from(this.data).map(v => v.toFixed(4)).join(', ')}]`);
    } else {
      console.log(`  data: [${Array.from(this.data.slice(0, 5)).map(v => v.toFixed(4)).join(', ')}, ... , ${Array.from(this.data.slice(-5)).map(v => v.toFixed(4)).join(', ')}]`);
    }
  }
}
