// SwiGLU Feed-Forward Network
// Replaces standard FFN (GELU(xW1)W2) with gated version:
//   output = (SiLU(x @ Wgate) ⊙ (x @ Wup)) @ Wdown
// where SiLU(x) = x * sigmoid(x), also known as Swish
// No bias terms (following modern LLM convention)

import { Tensor } from '../tensor/tensor.js';

export class FeedForward {
  wGate: Tensor; // [dModel, ffnDim]
  wUp: Tensor;   // [dModel, ffnDim]
  wDown: Tensor; // [ffnDim, dModel]

  private dModel: number;
  private ffnDim: number;

  // Saved for backward
  private savedInput: Tensor | null = null;
  private savedGate: Tensor | null = null;  // After SiLU
  private savedUp: Tensor | null = null;
  private savedGateLinear: Tensor | null = null; // Before SiLU

  constructor(dModel: number, ffnDim: number) {
    this.dModel = dModel;
    this.ffnDim = ffnDim;

    this.wGate = Tensor.kaiming([dModel, ffnDim]);
    this.wUp = Tensor.kaiming([dModel, ffnDim]);
    this.wDown = Tensor.kaiming([ffnDim, dModel]);

    this.wGate.initGrad();
    this.wUp.initGrad();
    this.wDown.initGrad();
  }

  // x: [seqLen, dModel]
  forward(x: Tensor): Tensor {
    this.savedInput = x;

    // gate = x @ Wgate, up = x @ Wup
    const gateLinear = x.matmul(this.wGate); // [seqLen, ffnDim]
    const up = x.matmul(this.wUp);           // [seqLen, ffnDim]
    this.savedGateLinear = gateLinear;
    this.savedUp = up;

    // SiLU(gate) = gate * sigmoid(gate)
    const gate = this.silu(gateLinear);
    this.savedGate = gate;

    // gate ⊙ up (element-wise multiply)
    const hidden = gate.mul(up);

    // down projection: hidden @ Wdown
    return hidden.matmul(this.wDown);
  }

  backward(dOut: Tensor): Tensor {
    const x = this.savedInput!;
    const gate = this.savedGate!;
    const up = this.savedUp!;
    const gateLinear = this.savedGateLinear!;
    const seqLen = x.shape[0];

    // dHidden = dOut @ Wdown^T
    const wDownT = this.wDown.transpose();
    const dHidden = dOut.matmul(wDownT);

    // dWdown = hidden^T @ dOut
    const hidden = gate.mul(up);
    const hiddenT = hidden.transpose();
    const dWdown = hiddenT.matmul(dOut);
    for (let i = 0; i < this.wDown.grad!.length; i++) {
      this.wDown.grad![i] += dWdown.data[i];
    }

    // dGate = dHidden ⊙ up
    // dUp = dHidden ⊙ gate
    const dGate = dHidden.mul(up);
    const dUp = dHidden.mul(gate);

    // dGateLinear = dGate ⊙ silu_derivative(gateLinear)
    // silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    const dGateLinear = new Float32Array(gateLinear.size);
    for (let i = 0; i < gateLinear.size; i++) {
      const x_val = gateLinear.data[i];
      const sig = 1 / (1 + Math.exp(-x_val));
      const siluDeriv = sig * (1 + x_val * (1 - sig));
      dGateLinear[i] = dGate.data[i] * siluDeriv;
    }
    const dGateLinearTensor = new Tensor(dGateLinear, [...gateLinear.shape]);

    // Weight gradients
    const xT = x.transpose();
    const dWgate = xT.matmul(dGateLinearTensor);
    const dWup = xT.matmul(dUp);

    for (let i = 0; i < this.wGate.grad!.length; i++) this.wGate.grad![i] += dWgate.data[i];
    for (let i = 0; i < this.wUp.grad!.length; i++) this.wUp.grad![i] += dWup.data[i];

    // Input gradient
    const wGateT = this.wGate.transpose();
    const wUpT = this.wUp.transpose();
    const dX = dGateLinearTensor.matmul(wGateT).add(dUp.matmul(wUpT));

    return dX;
  }

  // SiLU activation: x * sigmoid(x)
  private silu(x: Tensor): Tensor {
    const result = new Float32Array(x.size);
    for (let i = 0; i < x.size; i++) {
      const sigmoid = 1 / (1 + Math.exp(-x.data[i]));
      result[i] = x.data[i] * sigmoid;
    }
    return new Tensor(result, [...x.shape]);
  }

  params(): Tensor[] {
    return [this.wGate, this.wUp, this.wDown];
  }
}
