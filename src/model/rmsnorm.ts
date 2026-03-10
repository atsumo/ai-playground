// RMSNorm: Root Mean Square Layer Normalization
// Simpler than LayerNorm - no mean subtraction, just RMS scaling
// y = x / RMS(x) * γ, where RMS(x) = sqrt(mean(x²) + ε)

import { Tensor } from '../tensor/tensor.js';

export class RMSNorm {
  weight: Tensor; // γ (scale parameter), shape: [dim]
  eps: number;

  // Saved for backward pass
  private savedInput: Tensor | null = null;
  private savedRmsInv: Float32Array | null = null;

  constructor(dim: number, eps = 1e-5) {
    this.weight = Tensor.ones([dim]);
    this.weight.initGrad();
    this.eps = eps;
  }

  // Input shape: [batch, seqLen, dim] or [seqLen, dim]
  forward(x: Tensor): Tensor {
    this.savedInput = x;
    const dim = this.weight.shape[0];
    const outerSize = x.size / dim;
    const result = new Float32Array(x.size);
    this.savedRmsInv = new Float32Array(outerSize);

    for (let o = 0; o < outerSize; o++) {
      const offset = o * dim;

      // Compute RMS = sqrt(mean(x²) + eps)
      let sumSq = 0;
      for (let i = 0; i < dim; i++) {
        sumSq += x.data[offset + i] * x.data[offset + i];
      }
      const rmsInv = 1 / Math.sqrt(sumSq / dim + this.eps);
      this.savedRmsInv[o] = rmsInv;

      // Normalize and scale: y = (x / RMS) * γ
      for (let i = 0; i < dim; i++) {
        result[offset + i] = x.data[offset + i] * rmsInv * this.weight.data[i];
      }
    }
    return new Tensor(result, [...x.shape]);
  }

  // dOut: gradient from upstream, same shape as forward output
  backward(dOut: Tensor): Tensor {
    const x = this.savedInput!;
    const rmsInv = this.savedRmsInv!;
    const dim = this.weight.shape[0];
    const outerSize = x.size / dim;
    const dInput = new Float32Array(x.size);

    for (let o = 0; o < outerSize; o++) {
      const offset = o * dim;
      const ri = rmsInv[o];

      // Compute sum(dOut * x * γ) for this row
      let dotProduct = 0;
      for (let i = 0; i < dim; i++) {
        dotProduct += dOut.data[offset + i] * x.data[offset + i] * this.weight.data[i];
      }

      for (let i = 0; i < dim; i++) {
        // dWeight (γ gradient)
        this.weight.grad![i] += dOut.data[offset + i] * x.data[offset + i] * ri;

        // dInput: d/dx (x * rmsInv * γ)
        // = γ * rmsInv * (dOut - x * dotProduct * rmsInv² / dim)
        dInput[offset + i] = this.weight.data[i] * ri *
          (dOut.data[offset + i] - x.data[offset + i] * dotProduct * ri * ri / dim);
      }
    }

    return new Tensor(dInput, [...x.shape]);
  }

  params(): Tensor[] {
    return [this.weight];
  }
}
