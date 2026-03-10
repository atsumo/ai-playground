// Model hyperparameters - Llama/Mistral style architecture
export interface ModelConfig {
  vocabSize: number;      // Number of tokens in vocabulary
  dModel: number;         // Hidden dimension
  nLayers: number;        // Number of transformer blocks
  nHeads: number;         // Number of query attention heads
  nKvHeads: number;       // Number of key-value heads (GQA)
  contextLen: number;     // Maximum sequence length
  ffnDim: number;         // Feed-forward intermediate dimension (SwiGLU)
  rmsNormEps: number;     // RMSNorm epsilon
  ropeBase: number;       // RoPE base frequency
}

export const defaultConfig: ModelConfig = {
  vocabSize: 65,          // ~65 unique chars in tiny Shakespeare
  dModel: 128,
  nLayers: 4,
  nHeads: 4,
  nKvHeads: 2,            // GQA: 2 KV heads shared by 4 query heads
  contextLen: 128,
  ffnDim: 352,            // ~(4 * 128 * 2/3) rounded to multiple of 32
  rmsNormEps: 1e-5,
  ropeBase: 10000,
};
