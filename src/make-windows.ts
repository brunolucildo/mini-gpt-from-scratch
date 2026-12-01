import { Window } from "./types";

export function makeWindows(
    tokenIds: number[],
    contextSize: number
): Window[] {
    if (contextSize <= 0) {
        throw new Error(`Invalid context size: ${contextSize}`);
    }

    const windows: Window[] = [];

    for (let i = 0; i + contextSize < tokenIds.length; i++) {
        // contextSize + 1 tokens: input = os primeiros N, target = os mesmos
        // deslocados em 1 (próximo token em cada posição). Ambos têm tamanho N.
        const slice = tokenIds.slice(i, i + contextSize + 1);
        windows.push({
            input: slice.slice(0, contextSize),
            target: slice.slice(1)
        });
    }

    return windows;
}