// DataLoader: creates training batches from tokenized text
// Generates random windows of (input, target) pairs
// where target is input shifted by 1 position

export interface Batch {
  input: number[];   // Token IDs, length = contextLen
  target: number[];  // Target IDs (shifted by 1), length = contextLen
}

export class DataLoader {
  private data: number[];
  private contextLen: number;

  constructor(data: number[], contextLen: number) {
    this.data = data;
    this.contextLen = contextLen;
  }

  get totalTokens(): number {
    return this.data.length;
  }

  // Get a random batch of training sequences
  getBatch(batchSize: number): Batch[] {
    const batches: Batch[] = [];
    const maxStart = this.data.length - this.contextLen - 1;

    for (let b = 0; b < batchSize; b++) {
      const start = Math.floor(Math.random() * maxStart);
      batches.push({
        input: this.data.slice(start, start + this.contextLen),
        target: this.data.slice(start + 1, start + 1 + this.contextLen),
      });
    }
    return batches;
  }

  // Get a sequential batch for evaluation (deterministic)
  getEvalBatch(offset: number): Batch {
    const start = offset % (this.data.length - this.contextLen - 1);
    return {
      input: this.data.slice(start, start + this.contextLen),
      target: this.data.slice(start + 1, start + 1 + this.contextLen),
    };
  }
}
