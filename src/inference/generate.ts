// Text generation: given a prompt, generate continuation token by token

import { GPT } from '../model/gpt.js';
import type { Tokenizer } from '../tokenizer/tokenizer.js';

export interface GenerateConfig {
  maxTokens: number;
  temperature: number;  // 0 = greedy, >0 = sampling with temperature
  topK: number;         // 0 = no top-k filtering, >0 = keep top K tokens
}

export const defaultGenerateConfig: GenerateConfig = {
  maxTokens: 200,
  temperature: 0.8,
  topK: 40,
};

export function generate(
  model: GPT,
  tokenizer: Tokenizer,
  prompt: string,
  config: GenerateConfig = defaultGenerateConfig,
): string {
  const contextLen = model.config.contextLen;

  // Encode prompt
  let ids = tokenizer.encode(prompt);
  const generated: number[] = [...ids];

  for (let t = 0; t < config.maxTokens; t++) {
    // Use only the last contextLen tokens if sequence is too long
    const inputIds = ids.length > contextLen ? ids.slice(-contextLen) : ids;

    // Forward pass (no gradient needed for inference)
    const logits = model.forward(inputIds);

    // Get logits for the last position
    const vocabSize = model.config.vocabSize;
    const lastLogits = new Float32Array(vocabSize);
    const lastOffset = (inputIds.length - 1) * vocabSize;
    for (let v = 0; v < vocabSize; v++) {
      lastLogits[v] = logits.data[lastOffset + v];
    }

    // Sample next token
    const nextId = sampleToken(lastLogits, config.temperature, config.topK);
    generated.push(nextId);
    ids = [...ids, nextId];
  }

  return tokenizer.decode(generated);
}

function sampleToken(logits: Float32Array, temperature: number, topK: number): number {
  const vocabSize = logits.length;

  if (temperature === 0) {
    // Greedy: pick highest logit
    let maxIdx = 0;
    let maxVal = logits[0];
    for (let i = 1; i < vocabSize; i++) {
      if (logits[i] > maxVal) {
        maxVal = logits[i];
        maxIdx = i;
      }
    }
    return maxIdx;
  }

  // Apply temperature
  const scaled = new Float32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    scaled[i] = logits[i] / temperature;
  }

  // Top-K filtering
  if (topK > 0 && topK < vocabSize) {
    // Find the top-K threshold
    const sorted = Array.from(scaled).sort((a, b) => b - a);
    const threshold = sorted[topK - 1];
    for (let i = 0; i < vocabSize; i++) {
      if (scaled[i] < threshold) scaled[i] = -Infinity;
    }
  }

  // Softmax
  let maxLogit = -Infinity;
  for (let i = 0; i < vocabSize; i++) {
    if (scaled[i] > maxLogit) maxLogit = scaled[i];
  }

  let sumExp = 0;
  const probs = new Float32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    probs[i] = Math.exp(scaled[i] - maxLogit);
    sumExp += probs[i];
  }

  for (let i = 0; i < vocabSize; i++) {
    probs[i] /= sumExp;
  }

  // Sample from distribution
  const r = Math.random();
  let cumulative = 0;
  for (let i = 0; i < vocabSize; i++) {
    cumulative += probs[i];
    if (r <= cumulative) return i;
  }
  return vocabSize - 1;
}
