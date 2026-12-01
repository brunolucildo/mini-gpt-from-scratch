import { Tensor } from "./tensor";

export class Dense {
    private lastInput?: Tensor;
    gradWeights?: Tensor;
    gradBias?: Tensor;

    constructor(
        public weights: Tensor, // O tensor de pesos da camada densa
        public bias: Tensor // O tensor de bias da camada densa
    ) { }

    forward(input: Tensor): Tensor {
        const x = input.rank === 1
            ? input.reshape([1, input.data.length])
            : input;
        this.lastInput = x;

        const out = x.matmul(this.weights);
        const [n, outF] = out.shape as [number, number];

        for (let i = 0; i < n; i++) {
            for (let o = 0; o < outF; o++) {
                out.set(out.get(i, o) + this.bias.data[o], i, o);
            }
        }

        return out;
    }

    backward(gradOutput: Tensor): Tensor {
        const x = this.lastInput!;

        this.gradWeights = x.transpose().matmul(gradOutput);
        this.gradBias = Tensor.zeros(this.bias.shape);

        for (let i = 0; i < gradOutput.shape[0]; i++) {
            for (let o = 0; o < gradOutput.shape[1]; o++) {
                this.gradBias.data[o] += gradOutput.get(i, o);
            }
        }

        return gradOutput.matmul(this.weights.transpose());
    }
}