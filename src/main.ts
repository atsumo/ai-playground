// CLI entry point for training and text generation

import { readFileSync } from 'fs';
import { GPT } from './model/gpt.js';
import { defaultConfig } from './model/config.js';
import { CharTokenizer } from './tokenizer/char-tokenizer.js';
import { DataLoader } from './training/dataloader.js';
import { train, defaultTrainConfig } from './training/train.js';
import { generate, defaultGenerateConfig } from './inference/generate.js';

const command = process.argv[2];

if (!command || !['train', 'generate'].includes(command)) {
  console.log('Usage:');
  console.log('  npx tsx src/main.ts train [steps]');
  console.log('  npx tsx src/main.ts generate [prompt] [maxTokens]');
  process.exit(1);
}

// Load training data and create tokenizer
const corpus = readFileSync('data/input.txt', 'utf-8');
const tokenizer = new CharTokenizer(corpus);
console.log(`Vocab size: ${tokenizer.vocabSize}`);

// Create model with config matching the tokenizer
const config = { ...defaultConfig, vocabSize: tokenizer.vocabSize };
const model = new GPT(config);
console.log(`Model parameters: ${model.paramCount().toLocaleString()}`);

if (command === 'train') {
  const steps = parseInt(process.argv[3] || '200');

  // Tokenize the entire corpus
  const tokens = tokenizer.encode(corpus);
  const dataLoader = new DataLoader(tokens, config.contextLen);

  // Train
  const trainConfig = { ...defaultTrainConfig, steps };
  train(model, dataLoader, tokenizer, trainConfig);

  // Generate sample after training
  console.log('\n--- Sample generation after training ---');
  const prompt = 'ROMEO:';
  const output = generate(model, tokenizer, prompt, {
    ...defaultGenerateConfig,
    maxTokens: 200,
  });
  console.log(output);

} else if (command === 'generate') {
  const prompt = process.argv[3] || 'ROMEO:';
  const maxTokens = parseInt(process.argv[4] || '200');

  console.log('Note: Generating from an untrained model (random weights)');
  console.log('---');

  const output = generate(model, tokenizer, prompt, {
    ...defaultGenerateConfig,
    maxTokens,
  });
  console.log(output);
}
