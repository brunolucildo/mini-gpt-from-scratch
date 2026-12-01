export class CharTokenizer {
    readonly stoi: Map<string, number>;
    readonly itos: Map<number, string>;

    constructor(vocab: string[]) {
        this.stoi = new Map();
        this.itos = new Map();

        for (let i = 0; i < vocab.length; i++) {
            const ch = vocab[i]

            if (this.stoi.has(ch)) {
                throw new Error(`Duplicated vocab entry: ${ch}`)
            }

            this.stoi.set(ch, i);
            this.itos.set(i, ch);
        }
    }

    get vocabSize() {
        return this.stoi.size;
    }

    static fromText(text: string): CharTokenizer {
        const unique = [...new Set(text.split(""))].sort()
        return new CharTokenizer(unique);
    }

    encode(text: string): number[] {
        const ids: number[] = []

        for (const c of text) {
            const id = this.stoi.get(c);

            if (id === undefined) {
                throw new Error(
                    `Unknown character ${c}. Rebuild vocab from training text.`
                );
            }

            ids.push(id);
        }

        return ids;
    }

    decode(ids: number[]): string {
        return ids.map((id) => {
            const c = this.itos.get(id);

            if (c === undefined) {
                throw new Error(
                    `Unknown token id ${id}`
                );
            }

            return c;
        }).join("");
    }

    /** Serializa o vocab em ordem de id (necessário para reload estável). */
    toJSON(): { vocab: string[] } {
        const vocab: string[] = [];
        for (let i = 0; i < this.vocabSize; i++) {
            vocab.push(this.itos.get(i)!);
        }
        return { vocab };
    }

    static fromJSON(json: { vocab: string[] }): CharTokenizer {
        return new CharTokenizer(json.vocab);
    }
}
