// Cross-Entropy Loss for language modeling
// Given logits [seqLen, vocabSize] and target token IDs [seqLen],
// compute negative log-likelihood of correct tokens

import { Tensor } from '../tensor/tensor.js';

export interface LossResult {
  loss: number;
  dLogits: Tensor; // gradient w.r.t. logits
}

// Forward + backward combined (common pattern for loss functions)
export function crossEntropyLoss(logits: Tensor, targets: number[]): LossResult {
  const [seqLen, vocabSize] = logits.shape;
  const dLogits = new Float32Array(logits.size);

  let totalLoss = 0;

  for (let s = 0; s < seqLen; s++) {
    const offset = s * vocabSize;
    const target = targets[s];

    // Numerically stable softmax
    let maxLogit = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (logits.data[offset + v] > maxLogit) {
        maxLogit = logits.data[offset + v];
      }
    }

    let sumExp = 0;
    const probs = new Float32Array(vocabSize);
    for (let v = 0; v < vocabSize; v++) {
      probs[v] = Math.exp(logits.data[offset + v] - maxLogit);
      sumExp += probs[v];
    }

    for (let v = 0; v < vocabSize; v++) {
      probs[v] /= sumExp;
    }

    // Loss = -log(prob of correct token)
    totalLoss -= Math.log(probs[target] + 1e-10);

    // Gradient: dL/dLogit = prob - 1(target)
    for (let v = 0; v < vocabSize; v++) {
      dLogits[offset + v] = probs[v] / seqLen; // average over sequence
    }
    dLogits[offset + target] -= 1 / seqLen;
  }

  return {
    loss: totalLoss / seqLen,
    dLogits: new Tensor(dLogits, [...logits.shape]),
  };
}
