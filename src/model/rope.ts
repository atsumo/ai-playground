// RoPE: Rotary Position Embedding
// Encodes position information by rotating Q and K vectors
// No learnable parameters - purely geometric encoding
//
// For each pair of dimensions (2i, 2i+1), apply rotation by angle θ_i * position:
//   θ_i = base^(-2i/d_head)
//   [cos(mθ), -sin(mθ)] [q_2i  ]
//   [sin(mθ),  cos(mθ)] [q_2i+1]

import { Tensor } from '../tensor/tensor.js';

// Precompute frequency table for RoPE
export function computeFreqs(headDim: number, maxLen: number, base = 10000): { cos: Float32Array; sin: Float32Array } {
  const halfDim = headDim / 2;
  const cos = new Float32Array(maxLen * halfDim);
  const sin = new Float32Array(maxLen * halfDim);

  for (let pos = 0; pos < maxLen; pos++) {
    for (let i = 0; i < halfDim; i++) {
      const theta = pos / Math.pow(base, (2 * i) / headDim);
      cos[pos * halfDim + i] = Math.cos(theta);
      sin[pos * halfDim + i] = Math.sin(theta);
    }
  }
  return { cos, sin };
}

// Apply RoPE to a tensor of shape [batch, nHeads, seqLen, headDim]
// or [batch, seqLen, nHeads, headDim] (after reshape)
// Works in-place on pairs of dimensions
export function applyRoPE(
  x: Tensor,
  freqsCos: Float32Array,
  freqsSin: Float32Array,
  seqLen: number,
  headDim: number,
): Tensor {
  const result = new Float32Array(x.size);
  const halfDim = headDim / 2;
  const numVectors = x.size / headDim; // total number of head vectors

  for (let v = 0; v < numVectors; v++) {
    const offset = v * headDim;
    // Determine the position index from the sequence dimension
    const posIdx = (v % seqLen);
    const freqOffset = posIdx * halfDim;

    for (let i = 0; i < halfDim; i++) {
      const cosVal = freqsCos[freqOffset + i];
      const sinVal = freqsSin[freqOffset + i];
      const x0 = x.data[offset + 2 * i];
      const x1 = x.data[offset + 2 * i + 1];

      // Apply 2D rotation
      result[offset + 2 * i] = x0 * cosVal - x1 * sinVal;
      result[offset + 2 * i + 1] = x0 * sinVal + x1 * cosVal;
    }
  }
  return new Tensor(result, [...x.shape]);
}

// Backward pass for RoPE: rotation is orthogonal, so inverse = transpose rotation
export function applyRoPEBackward(
  dOut: Tensor,
  freqsCos: Float32Array,
  freqsSin: Float32Array,
  seqLen: number,
  headDim: number,
): Tensor {
  const result = new Float32Array(dOut.size);
  const halfDim = headDim / 2;
  const numVectors = dOut.size / headDim;

  for (let v = 0; v < numVectors; v++) {
    const offset = v * headDim;
    const posIdx = (v % seqLen);
    const freqOffset = posIdx * halfDim;

    for (let i = 0; i < halfDim; i++) {
      const cosVal = freqsCos[freqOffset + i];
      const sinVal = freqsSin[freqOffset + i];
      const d0 = dOut.data[offset + 2 * i];
      const d1 = dOut.data[offset + 2 * i + 1];

      // Inverse rotation (transpose of rotation matrix)
      result[offset + 2 * i] = d0 * cosVal + d1 * sinVal;
      result[offset + 2 * i + 1] = -d0 * sinVal + d1 * cosVal;
    }
  }
  return new Tensor(result, [...dOut.shape]);
}
