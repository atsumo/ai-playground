// Grouped Query Attention (GQA)
// Q has nHeads heads, K and V have nKvHeads heads
// Multiple Q heads share the same KV head pair
//
// Forward:
//   Q = x @ Wq, K = x @ Wk, V = x @ Wv  (linear projections)
//   Apply RoPE to Q and K
//   Attention scores = softmax(Q @ K^T / sqrt(headDim)) with causal mask
//   Output = scores @ V
//   Final = output @ Wo

import { Tensor } from '../tensor/tensor.js';
import { applyRoPE, applyRoPEBackward } from './rope.js';
import type { ModelConfig } from './config.js';

export class Attention {
  wq: Tensor; // [dModel, nHeads * headDim]
  wk: Tensor; // [dModel, nKvHeads * headDim]
  wv: Tensor; // [dModel, nKvHeads * headDim]
  wo: Tensor; // [nHeads * headDim, dModel]

  private config: ModelConfig;
  private headDim: number;

  // Saved for backward
  private savedInput: Tensor | null = null;
  private savedQ: Tensor | null = null;
  private savedK: Tensor | null = null;
  private savedV: Tensor | null = null;
  private savedAttnWeights: Tensor | null = null;
  private savedAttnOutput: Tensor | null = null;
  private savedFreqsCos: Float32Array | null = null;
  private savedFreqsSin: Float32Array | null = null;

  constructor(config: ModelConfig) {
    this.config = config;
    this.headDim = config.dModel / config.nHeads;

    const qDim = config.nHeads * this.headDim;
    const kvDim = config.nKvHeads * this.headDim;

    this.wq = Tensor.kaiming([config.dModel, qDim]);
    this.wk = Tensor.kaiming([config.dModel, kvDim]);
    this.wv = Tensor.kaiming([config.dModel, kvDim]);
    this.wo = Tensor.kaiming([qDim, config.dModel]);

    this.wq.initGrad();
    this.wk.initGrad();
    this.wv.initGrad();
    this.wo.initGrad();
  }

  // x: [seqLen, dModel]
  // freqsCos, freqsSin: precomputed RoPE frequencies
  forward(x: Tensor, freqsCos: Float32Array, freqsSin: Float32Array): Tensor {
    this.savedInput = x;
    this.savedFreqsCos = freqsCos;
    this.savedFreqsSin = freqsSin;
    const { nHeads, nKvHeads } = this.config;
    const headDim = this.headDim;
    const seqLen = x.shape[0];
    const headsPerGroup = nHeads / nKvHeads;

    // Linear projections: [seqLen, dModel] @ [dModel, dim] -> [seqLen, dim]
    const q = x.matmul(this.wq); // [seqLen, nHeads * headDim]
    const k = x.matmul(this.wk); // [seqLen, nKvHeads * headDim]
    const v = x.matmul(this.wv); // [seqLen, nKvHeads * headDim]

    // Reshape for multi-head: [seqLen, nHeads, headDim] -> [nHeads, seqLen, headDim]
    const qReshaped = q.reshape([seqLen, nHeads, headDim]);
    const kReshaped = k.reshape([seqLen, nKvHeads, headDim]);
    const vReshaped = v.reshape([seqLen, nKvHeads, headDim]);

    // Transpose to [nHeads, seqLen, headDim]
    const qTransposed = this.transposeSeqHead(qReshaped, seqLen, nHeads, headDim);
    const kTransposed = this.transposeSeqHead(kReshaped, seqLen, nKvHeads, headDim);
    const vTransposed = this.transposeSeqHead(vReshaped, seqLen, nKvHeads, headDim);

    // Apply RoPE to Q and K
    const qRoped = applyRoPE(qTransposed, freqsCos, freqsSin, seqLen, headDim);
    const kRoped = applyRoPE(kTransposed, freqsCos, freqsSin, seqLen, headDim);

    this.savedQ = qRoped;
    this.savedK = kRoped;
    this.savedV = vTransposed;

    // Compute attention for each head
    const scale = 1 / Math.sqrt(headDim);
    const output = new Float32Array(nHeads * seqLen * headDim);

    // Attention weights for backward
    const allWeights = new Float32Array(nHeads * seqLen * seqLen);

    for (let h = 0; h < nHeads; h++) {
      const kvHead = Math.floor(h / headsPerGroup); // GQA: map Q head to KV head

      // Q[h]: [seqLen, headDim], K[kvHead]: [seqLen, headDim]
      const qOffset = h * seqLen * headDim;
      const kOffset = kvHead * seqLen * headDim;
      const vOffset = kvHead * seqLen * headDim;

      // scores = Q @ K^T / sqrt(headDim), shape: [seqLen, seqLen]
      for (let i = 0; i < seqLen; i++) {
        // Compute softmax for row i
        let maxScore = -Infinity;

        // First pass: compute scores and find max
        const rowScores = new Float32Array(seqLen);
        for (let j = 0; j <= i; j++) { // Causal mask: only attend to positions <= i
          let score = 0;
          for (let d = 0; d < headDim; d++) {
            score += qRoped.data[qOffset + i * headDim + d] *
                     kRoped.data[kOffset + j * headDim + d];
          }
          rowScores[j] = score * scale;
          if (rowScores[j] > maxScore) maxScore = rowScores[j];
        }

        // Softmax: exp and normalize
        let sumExp = 0;
        for (let j = 0; j <= i; j++) {
          rowScores[j] = Math.exp(rowScores[j] - maxScore);
          sumExp += rowScores[j];
        }
        for (let j = 0; j <= i; j++) {
          rowScores[j] /= sumExp;
        }
        // j > i are already 0 (causal mask)

        // Store attention weights
        for (let j = 0; j < seqLen; j++) {
          allWeights[h * seqLen * seqLen + i * seqLen + j] = rowScores[j];
        }

        // output[h][i] = sum_j weights[j] * V[kvHead][j]
        const outOffset = h * seqLen * headDim + i * headDim;
        for (let d = 0; d < headDim; d++) {
          let val = 0;
          for (let j = 0; j <= i; j++) {
            val += rowScores[j] * vTransposed.data[vOffset + j * headDim + d];
          }
          output[outOffset + d] = val;
        }
      }
    }

    this.savedAttnWeights = new Tensor(allWeights, [nHeads, seqLen, seqLen]);

    // Transpose back: [nHeads, seqLen, headDim] -> [seqLen, nHeads, headDim] -> [seqLen, nHeads*headDim]
    const concatOutput = new Float32Array(seqLen * nHeads * headDim);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          concatOutput[s * nHeads * headDim + h * headDim + d] =
            output[h * seqLen * headDim + s * headDim + d];
        }
      }
    }

    const attnOut = new Tensor(concatOutput, [seqLen, nHeads * headDim]);
    this.savedAttnOutput = attnOut;

    // Output projection: [seqLen, nHeads*headDim] @ [nHeads*headDim, dModel]
    return attnOut.matmul(this.wo);
  }

  backward(dOut: Tensor): Tensor {
    const { nHeads, nKvHeads, dModel } = this.config;
    const headDim = this.headDim;
    const seqLen = dOut.shape[0];
    const headsPerGroup = nHeads / nKvHeads;
    const x = this.savedInput!;
    const qRoped = this.savedQ!;
    const kRoped = this.savedK!;
    const vT = this.savedV!;
    const weights = this.savedAttnWeights!;
    const attnOut = this.savedAttnOutput!;

    // --- Wo backward ---
    // dOut: [seqLen, dModel], attnOut: [seqLen, nHeads*headDim]
    // dWo = attnOut^T @ dOut
    const attnOutT = attnOut.transpose();
    const dWo = attnOutT.matmul(dOut);
    for (let i = 0; i < this.wo.grad!.length; i++) {
      this.wo.grad![i] += dWo.data[i];
    }

    // dAttnOut = dOut @ Wo^T, shape: [seqLen, nHeads*headDim]
    const woT = this.wo.transpose();
    const dAttnOut = dOut.matmul(woT);

    // Transpose dAttnOut: [seqLen, nHeads*headDim] -> [nHeads, seqLen, headDim]
    const dOutput = new Float32Array(nHeads * seqLen * headDim);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          dOutput[h * seqLen * headDim + s * headDim + d] =
            dAttnOut.data[s * nHeads * headDim + h * headDim + d];
        }
      }
    }

    // --- Attention backward ---
    const scale = 1 / Math.sqrt(headDim);
    const dQRoped = new Float32Array(nHeads * seqLen * headDim);
    const dKRoped = new Float32Array(nKvHeads * seqLen * headDim);
    const dV = new Float32Array(nKvHeads * seqLen * headDim);

    for (let h = 0; h < nHeads; h++) {
      const kvHead = Math.floor(h / headsPerGroup);
      const qOff = h * seqLen * headDim;
      const kOff = kvHead * seqLen * headDim;
      const vOff = kvHead * seqLen * headDim;
      const wOff = h * seqLen * seqLen;

      for (let i = 0; i < seqLen; i++) {
        // dWeights[i][j] from dOutput[h][i] and V[kvHead][j]
        const dWeights = new Float32Array(seqLen);
        for (let j = 0; j <= i; j++) {
          let dw = 0;
          for (let d = 0; d < headDim; d++) {
            dw += dOutput[h * seqLen * headDim + i * headDim + d] *
                  vT.data[vOff + j * headDim + d];
          }
          dWeights[j] = dw;
        }

        // dV[kvHead][j] += weights[i][j] * dOutput[h][i]
        for (let j = 0; j <= i; j++) {
          const w = weights.data[wOff + i * seqLen + j];
          for (let d = 0; d < headDim; d++) {
            dV[vOff + j * headDim + d] += w * dOutput[h * seqLen * headDim + i * headDim + d];
          }
        }

        // Softmax backward: dScores = weights * (dWeights - sum(weights * dWeights))
        let dotWD = 0;
        for (let j = 0; j <= i; j++) {
          dotWD += weights.data[wOff + i * seqLen + j] * dWeights[j];
        }

        for (let j = 0; j <= i; j++) {
          const w = weights.data[wOff + i * seqLen + j];
          const dScore = w * (dWeights[j] - dotWD) * scale;

          // dQ[h][i] += dScore * K[kvHead][j]
          // dK[kvHead][j] += dScore * Q[h][i]
          for (let d = 0; d < headDim; d++) {
            dQRoped[qOff + i * headDim + d] += dScore * kRoped.data[kOff + j * headDim + d];
            dKRoped[kOff + j * headDim + d] += dScore * qRoped.data[qOff + i * headDim + d];
          }
        }
      }
    }

    // --- RoPE backward ---
    // RoPE is an orthogonal rotation, so backward = inverse rotation (transpose)
    const freqsCos = this.savedFreqsCos!;
    const freqsSin = this.savedFreqsSin!;
    const dQPreRope = applyRoPEBackward(
      new Tensor(dQRoped, [nHeads, seqLen, headDim]),
      freqsCos, freqsSin, seqLen, headDim
    );
    const dKPreRope = applyRoPEBackward(
      new Tensor(dKRoped, [nKvHeads, seqLen, headDim]),
      freqsCos, freqsSin, seqLen, headDim
    );

    // Transpose back: [nHeads, seqLen, headDim] -> [seqLen, nHeads, headDim] -> [seqLen, nHeads*headDim]
    const dQFlat = new Float32Array(seqLen * nHeads * headDim);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          dQFlat[s * nHeads * headDim + h * headDim + d] =
            dQPreRope.data[h * seqLen * headDim + s * headDim + d];
        }
      }
    }

    const dKFlat = new Float32Array(seqLen * nKvHeads * headDim);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nKvHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          dKFlat[s * nKvHeads * headDim + h * headDim + d] =
            dKPreRope.data[h * seqLen * headDim + s * headDim + d];
        }
      }
    }

    const dVFlat = new Float32Array(seqLen * nKvHeads * headDim);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nKvHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          dVFlat[s * nKvHeads * headDim + h * headDim + d] =
            dV[h * seqLen * headDim + s * headDim + d];
        }
      }
    }

    const dQTensor = new Tensor(dQFlat, [seqLen, nHeads * headDim]);
    const dKTensor = new Tensor(dKFlat, [seqLen, nKvHeads * headDim]);
    const dVTensor = new Tensor(dVFlat, [seqLen, nKvHeads * headDim]);

    // --- Weight gradients for Wq, Wk, Wv ---
    // dW = x^T @ dProjection
    const xT = x.transpose();
    const dWq = xT.matmul(dQTensor);
    const dWk = xT.matmul(dKTensor);
    const dWv = xT.matmul(dVTensor);

    for (let i = 0; i < this.wq.grad!.length; i++) this.wq.grad![i] += dWq.data[i];
    for (let i = 0; i < this.wk.grad!.length; i++) this.wk.grad![i] += dWk.data[i];
    for (let i = 0; i < this.wv.grad!.length; i++) this.wv.grad![i] += dWv.data[i];

    // --- Input gradient ---
    // dX = dQ @ Wq^T + dK @ Wk^T + dV @ Wv^T
    const wqT = this.wq.transpose();
    const wkT = this.wk.transpose();
    const wvT = this.wv.transpose();

    const dX1 = dQTensor.matmul(wqT);
    const dX2 = dKTensor.matmul(wkT);
    const dX3 = dVTensor.matmul(wvT);

    return dX1.add(dX2).add(dX3);
  }

  // Helper: [seqLen, nHeads, headDim] -> [nHeads, seqLen, headDim]
  private transposeSeqHead(t: Tensor, seqLen: number, nHeads: number, headDim: number): Tensor {
    const result = new Float32Array(t.size);
    for (let s = 0; s < seqLen; s++) {
      for (let h = 0; h < nHeads; h++) {
        for (let d = 0; d < headDim; d++) {
          result[h * seqLen * headDim + s * headDim + d] =
            t.data[s * nHeads * headDim + h * headDim + d];
        }
      }
    }
    return new Tensor(result, [nHeads, seqLen, headDim]);
  }

  params(): Tensor[] {
    return [this.wq, this.wk, this.wv, this.wo];
  }
}
