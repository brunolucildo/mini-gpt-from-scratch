import { Tensor } from "./tensor";
import { randomMatrix } from "./utils";

// Soma um vetor de posição a cada vetor de token.
// Sem isso "dog bit man" === "man bit dog" ficam iguais
export class PositionalEmbedding {
    /** Shape [maxLen, dim] — a linha t é o vetor da posição t. */
    weight: Tensor;
    gradWeight: Tensor | null = null;
    private lastLen = 0;  // comprimento T do último forward

    constructor(maxLen: number, dim: number, seed = 7) {
        this.weight = randomMatrix(maxLen, dim, seed);
    }

    /**
     * ANTES: embeddings de token [T, dim]
     * DEPOIS: token + posição     [T, dim]
     */
    forward(tokenEmb: Tensor): Tensor {
        const T = tokenEmb.shape[0]!;
        const dim = tokenEmb.shape[1]!;
        // Sequência maior que maxLen = contexto estourado
        if (T > this.weight.shape[0]!) {
            throw new Error(
                `Sequence length ${T} exceeds max positional length ${this.weight.shape[0]}.`,
            );
        }
        this.lastLen = T;
        const out = tokenEmb.clone();  // começa com o vetor do token
        // Soma elemento a elemento: out[t] = token[t] + posição[t]
        for (let t = 0; t < T; t++) {
            for (let d = 0; d < dim; d++) {
                out.set(out.get(t, d) + this.weight.get(t, d), t, d);
            }
        }
        return out;
    }

    backward(gradOutput: Tensor): Tensor {
        const T = this.lastLen;
        const dim = gradOutput.shape[1]!;
        this.gradWeight = Tensor.zeros(this.weight.shape);
        // Gradiente da posição = o que chegou nesta posição (adição)
        for (let t = 0; t < T; t++) {
            for (let d = 0; d < dim; d++) {
                this.gradWeight.set(gradOutput.get(t, d), t, d);
            }
        }
        // Gradiente w.r.t. embeddings de token é o mesmo (adição)
        return gradOutput.clone();
    }
}
