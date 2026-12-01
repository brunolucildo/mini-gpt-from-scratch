import { Tensor } from "./tensor";
import { Nullable } from "./types";
import { randomMatrix } from "./utils";

// Tabela de lookup: tokenId -> vetor
// Cada token tem um vetor
export class Embedding {
    lastIds: Nullable<number[]> = null;
    weight: Tensor;
    gradWeight: Nullable<Tensor> = null;

    constructor(
        vocabSize: number,
        dim: number,
        seed = 42,
    ) {
        this.weight = randomMatrix(vocabSize, dim, seed);
    }

    // ANTES ids = [2, 0, 1] (comprimento T)
    // DEPOIS tensor shape [T, dim] (um vetor por token)
    // Busca as linhas de cada ID na sequência
    forward(ids: number[]): Tensor {
        this.lastIds = ids; // guardamos para chamar backward
        const dim = this.weight.shape[1];
        const out = Tensor.zeros([ids.length, dim]);

        for (let t = 0; t < ids.length; t++) {
            const id = ids[t];

            // ID fora de range = bug no tokenizador ou vocab dessincronizado
            if (id < 0 || id >= this.weight.shape[0]) {
                throw new Error(`Token id ${id} out of range.`);
            }

            // Copiando a linha `id` da tabela para a posição t de saída
            for (let d = 0; d < dim; d++) {
                out.set(this.weight.get(id, d), t, d);
            }
        }

        return out;
    }

    // Espalha os gradientes nas linhas correspondentes
    backward(gradOutput: Tensor): void {
        if (this.lastIds === null) {
            throw new Error("Must call forward() before backward().");
        }

        const dim = this.weight.shape[1];
        this.gradWeight = Tensor.zeros(this.weight.shape);

        for (let t = 0; t < this.lastIds.length; t++) {
            const id = this.lastIds[t];

            for (let d = 0; d < dim; d++) {
                this.gradWeight.set(
                    this.gradWeight.get(id, d) + gradOutput.get(t, d),
                    id,
                    d
                )
            }
        }
    }
}
