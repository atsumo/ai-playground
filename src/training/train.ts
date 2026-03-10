// Training loop: orchestrates forward pass, loss computation, backward pass, and optimization

import { GPT } from '../model/gpt.js';
import { crossEntropyLoss } from './loss.js';
import { Adam } from './optimizer.js';
import { DataLoader } from './dataloader.js';
import type { ModelConfig } from '../model/config.js';
import type { Tokenizer } from '../tokenizer/tokenizer.js';

export interface TrainConfig {
  steps: number;
  batchSize: number;
  learningRate: number;
  evalInterval: number; // Print loss every N steps
  evalSamples: number;  // Number of samples for eval loss
}

export const defaultTrainConfig: TrainConfig = {
  steps: 200,
  batchSize: 4,
  learningRate: 3e-4,
  evalInterval: 20,
  evalSamples: 4,
};

export function train(
  model: GPT,
  dataLoader: DataLoader,
  tokenizer: Tokenizer,
  trainConfig: TrainConfig = defaultTrainConfig,
): void {
  const optimizer = new Adam(model.params(), trainConfig.learningRate);

  console.log(`Training for ${trainConfig.steps} steps...`);
  console.log(`Model parameters: ${model.paramCount().toLocaleString()}`);
  console.log(`Training tokens: ${dataLoader.totalTokens.toLocaleString()}`);
  console.log('---');

  for (let step = 0; step < trainConfig.steps; step++) {
    const batches = dataLoader.getBatch(trainConfig.batchSize);
    let totalLoss = 0;

    optimizer.zeroGrad();

    for (const batch of batches) {
      // Forward pass
      const logits = model.forward(batch.input);

      // Compute loss
      const { loss, dLogits } = crossEntropyLoss(logits, batch.target);
      totalLoss += loss;

      // Backward pass
      model.backward(dLogits);
    }

    // Average gradients over batch
    const avgScale = 1 / trainConfig.batchSize;
    for (const p of model.params()) {
      if (p.grad) {
        for (let i = 0; i < p.grad.length; i++) {
          p.grad[i] *= avgScale;
        }
      }
    }

    // Update parameters
    optimizer.step();

    // Log progress
    if (step % trainConfig.evalInterval === 0 || step === trainConfig.steps - 1) {
      const avgLoss = totalLoss / trainConfig.batchSize;

      // Eval loss (on different data)
      let evalLoss = 0;
      for (let e = 0; e < trainConfig.evalSamples; e++) {
        const evalBatch = dataLoader.getEvalBatch(e * model.config.contextLen * 7);
        const evalLogits = model.forward(evalBatch.input);
        const { loss } = crossEntropyLoss(evalLogits, evalBatch.target);
        evalLoss += loss;
      }
      evalLoss /= trainConfig.evalSamples;

      console.log(`step ${step.toString().padStart(4)}: train_loss=${avgLoss.toFixed(4)}, eval_loss=${evalLoss.toFixed(4)}`);
    }
  }

  console.log('---');
  console.log('Training complete!');
}
