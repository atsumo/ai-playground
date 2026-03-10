// GPT Model: Full decoder-only transformer with modern architecture
// Components: Token Embedding + N x TransformerBlock + RMSNorm + Output Linear

import { Tensor } from '../tensor/tensor.js';
import { Embedding } from './embedding.js';
import { TransformerBlock } from './transformer-block.js';
import { RMSNorm } from './rmsnorm.js';
import { computeFreqs } from './rope.js';
import type { ModelConfig } from './config.js';

export class GPT {
  config: ModelConfig;
  embedding: Embedding;
  blocks: TransformerBlock[];
  finalNorm: RMSNorm;
  outputWeight: Tensor; // [dModel, vocabSize] - language model head

  // Precomputed RoPE frequencies
  private freqsCos: Float32Array;
  private freqsSin: Float32Array;

  // Saved for backward
  private savedIds: number[] | null = null;
  private savedEmbedOut: Tensor | null = null;
  private savedBlockOutputs: Tensor[] = [];
  private savedNormOut: Tensor | null = null;

  constructor(config: ModelConfig) {
    this.config = config;
    const headDim = config.dModel / config.nHeads;

    this.embedding = new Embedding(config.vocabSize, config.dModel);

    this.blocks = [];
    for (let i = 0; i < config.nLayers; i++) {
      this.blocks.push(new TransformerBlock(config));
    }

    this.finalNorm = new RMSNorm(config.dModel, config.rmsNormEps);

    // Output projection (tied with embedding in some models, but separate here)
    this.outputWeight = Tensor.kaiming([config.dModel, config.vocabSize]);
    this.outputWeight.initGrad();

    // Precompute RoPE frequencies
    const freqs = computeFreqs(headDim, config.contextLen, config.ropeBase);
    this.freqsCos = freqs.cos;
    this.freqsSin = freqs.sin;
  }

  // ids: token IDs, shape: [seqLen]
  // Returns logits: [seqLen, vocabSize]
  forward(ids: number[]): Tensor {
    this.savedIds = ids;

    // Token embeddings
    let x = this.embedding.forward(ids);
    this.savedEmbedOut = x;
    this.savedBlockOutputs = [];

    // Pass through transformer blocks
    for (const block of this.blocks) {
      x = block.forward(x, this.freqsCos, this.freqsSin);
      this.savedBlockOutputs.push(x);
    }

    // Final normalization
    const normOut = this.finalNorm.forward(x);
    this.savedNormOut = normOut;

    // Output logits: [seqLen, dModel] @ [dModel, vocabSize] -> [seqLen, vocabSize]
    return normOut.matmul(this.outputWeight);
  }

  // dLogits: [seqLen, vocabSize]
  backward(dLogits: Tensor): void {
    const normOut = this.savedNormOut!;

    // Output weight gradient: normOut^T @ dLogits
    const normOutT = normOut.transpose();
    const dOutputWeight = normOutT.matmul(dLogits);
    for (let i = 0; i < this.outputWeight.grad!.length; i++) {
      this.outputWeight.grad![i] += dOutputWeight.data[i];
    }

    // dNormOut = dLogits @ outputWeight^T
    const outputWeightT = this.outputWeight.transpose();
    let dX = dLogits.matmul(outputWeightT);

    // Final norm backward
    dX = this.finalNorm.backward(dX);

    // Transformer blocks backward (reverse order)
    for (let i = this.blocks.length - 1; i >= 0; i--) {
      dX = this.blocks[i].backward(dX);
    }

    // Embedding backward
    this.embedding.backward(dX);
  }

  params(): Tensor[] {
    const p: Tensor[] = [
      ...this.embedding.params(),
    ];
    for (const block of this.blocks) {
      p.push(...block.params());
    }
    p.push(...this.finalNorm.params());
    p.push(this.outputWeight);
    return p;
  }

  zeroGrad(): void {
    for (const p of this.params()) {
      p.zeroGrad();
    }
  }

  // Count total number of parameters
  paramCount(): number {
    return this.params().reduce((sum, p) => sum + p.size, 0);
  }
}
