// Transformer Block (Pre-norm style, like Llama)
// x -> RMSNorm -> Attention -> + residual -> RMSNorm -> FFN -> + residual

import { Tensor } from '../tensor/tensor.js';
import { RMSNorm } from './rmsnorm.js';
import { Attention } from './attention.js';
import { FeedForward } from './feedforward.js';
import type { ModelConfig } from './config.js';

export class TransformerBlock {
  attnNorm: RMSNorm;
  attn: Attention;
  ffnNorm: RMSNorm;
  ffn: FeedForward;

  // Saved for backward
  private savedInput: Tensor | null = null;
  private savedAttnNormOut: Tensor | null = null;
  private savedAttnOut: Tensor | null = null;
  private savedFfnNormOut: Tensor | null = null;

  constructor(config: ModelConfig) {
    this.attnNorm = new RMSNorm(config.dModel, config.rmsNormEps);
    this.attn = new Attention(config);
    this.ffnNorm = new RMSNorm(config.dModel, config.rmsNormEps);
    this.ffn = new FeedForward(config.dModel, config.ffnDim);
  }

  // x: [seqLen, dModel]
  forward(x: Tensor, freqsCos: Float32Array, freqsSin: Float32Array): Tensor {
    this.savedInput = x;

    // Attention sub-layer with residual connection
    const attnNormOut = this.attnNorm.forward(x);
    this.savedAttnNormOut = attnNormOut;
    const attnOut = this.attn.forward(attnNormOut, freqsCos, freqsSin);
    this.savedAttnOut = attnOut;
    const afterAttn = x.add(attnOut); // residual

    // FFN sub-layer with residual connection
    const ffnNormOut = this.ffnNorm.forward(afterAttn);
    this.savedFfnNormOut = ffnNormOut;
    const ffnOut = this.ffn.forward(ffnNormOut);
    const output = afterAttn.add(ffnOut); // residual

    return output;
  }

  backward(dOut: Tensor): Tensor {
    // FFN backward
    // dOut flows through residual (identity) and through FFN path
    const dFfnOut = dOut; // gradient through FFN path
    const dFfnNormOut = this.ffn.backward(dFfnOut);
    const dAfterAttn = dOut.add(this.ffnNorm.backward(dFfnNormOut)); // residual adds gradients

    // Attention backward
    const dAttnOut = dAfterAttn; // gradient through attention path
    const dAttnNormOut = this.attn.backward(dAttnOut);
    const dInput = dAfterAttn.add(this.attnNorm.backward(dAttnNormOut)); // residual adds gradients

    return dInput;
  }

  params(): Tensor[] {
    return [
      ...this.attnNorm.params(),
      ...this.attn.params(),
      ...this.ffnNorm.params(),
      ...this.ffn.params(),
    ];
  }
}
