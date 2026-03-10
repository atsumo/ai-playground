// Optimizers: SGD and Adam

import { Tensor } from '../tensor/tensor.js';

export interface Optimizer {
  step(): void;
  zeroGrad(): void;
}

// Simple SGD (Stochastic Gradient Descent)
export class SGD implements Optimizer {
  constructor(private params: Tensor[], private lr: number) {}

  step(): void {
    for (const p of this.params) {
      if (!p.grad) continue;
      for (let i = 0; i < p.size; i++) {
        p.data[i] -= this.lr * p.grad[i];
      }
    }
  }

  zeroGrad(): void {
    for (const p of this.params) {
      p.zeroGrad();
    }
  }
}

// Adam optimizer with weight decay
export class Adam implements Optimizer {
  private m: Float32Array[]; // First moment (mean of gradients)
  private v: Float32Array[]; // Second moment (mean of squared gradients)
  private t: number = 0;      // Timestep

  constructor(
    private params: Tensor[],
    private lr: number = 3e-4,
    private beta1: number = 0.9,
    private beta2: number = 0.999,
    private eps: number = 1e-8,
    private weightDecay: number = 0.01,
  ) {
    this.m = params.map(p => new Float32Array(p.size));
    this.v = params.map(p => new Float32Array(p.size));
  }

  step(): void {
    this.t++;
    const bc1 = 1 - Math.pow(this.beta1, this.t); // Bias correction 1
    const bc2 = 1 - Math.pow(this.beta2, this.t); // Bias correction 2

    for (let pi = 0; pi < this.params.length; pi++) {
      const p = this.params[pi];
      if (!p.grad) continue;
      const m = this.m[pi];
      const v = this.v[pi];

      for (let i = 0; i < p.size; i++) {
        const g = p.grad[i];

        // Update moments
        m[i] = this.beta1 * m[i] + (1 - this.beta1) * g;
        v[i] = this.beta2 * v[i] + (1 - this.beta2) * g * g;

        // Bias-corrected moments
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;

        // Parameter update with weight decay (AdamW style)
        p.data[i] -= this.lr * (mHat / (Math.sqrt(vHat) + this.eps) + this.weightDecay * p.data[i]);
      }
    }
  }

  zeroGrad(): void {
    for (const p of this.params) {
      p.zeroGrad();
    }
  }
}
