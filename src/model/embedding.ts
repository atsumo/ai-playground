// Token Embedding: maps token IDs to dense vectors
// No positional embedding here - that's handled by RoPE

import { Tensor } from '../tensor/tensor.js';

export class Embedding {
  weight: Tensor; // shape: [vocabSize, dModel]
  private vocabSize: number;
  private dModel: number;

  // Saved for backward
  private savedIds: number[] | null = null;

  constructor(vocabSize: number, dModel: number) {
    this.vocabSize = vocabSize;
    this.dModel = dModel;
    // Initialize with small random values
    this.weight = Tensor.randn([vocabSize, dModel], 0, 0.02);
    this.weight.initGrad();
  }

  // ids: array of token IDs, length = seqLen
  // Returns tensor of shape [seqLen, dModel]
  forward(ids: number[]): Tensor {
    this.savedIds = ids;
    const seqLen = ids.length;
    const result = new Float32Array(seqLen * this.dModel);

    for (let s = 0; s < seqLen; s++) {
      const id = ids[s];
      const srcOffset = id * this.dModel;
      const dstOffset = s * this.dModel;
      for (let d = 0; d < this.dModel; d++) {
        result[dstOffset + d] = this.weight.data[srcOffset + d];
      }
    }
    return new Tensor(result, [seqLen, this.dModel]);
  }

  // dOut shape: [seqLen, dModel]
  backward(dOut: Tensor): void {
    const ids = this.savedIds!;
    for (let s = 0; s < ids.length; s++) {
      const id = ids[s];
      const gradOffset = id * this.dModel;
      const dOutOffset = s * this.dModel;
      for (let d = 0; d < this.dModel; d++) {
        this.weight.grad![gradOffset + d] += dOut.data[dOutOffset + d];
      }
    }
  }

  params(): Tensor[] {
    return [this.weight];
  }
}
