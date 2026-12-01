# Mini ChatGPT — Transformer from Scratch

Um mini modelo de linguagem (GPT) escrito do zero em TypeScript, **sem bibliotecas de machine learning**. Treina em texto, gera continuações e recupera trechos de uma base de conhecimento (RAG simples).

Tensores, embeddings, atenção causal, camadas densas, backpropagation, cross-entropy e o otimizador Adam foram implementados à mão com fins educacionais.

## Requisitos

- Node.js 18 ou superior (desenvolvido com Node 24)
- npm

## Instalação

```powershell
npm install
```

## Como usar

### Demo rápida (dialogo de brinquedo)

```powershell
npx tsx src/index.ts
```

### Treinar o mini-gpt

```powershell
npx tsx cli/mini-gpt/train.ts
npx tsx cli/mini-gpt/train.ts --epochs=100
```

Lê os textos de `dataset/mini-gpt/` (`train`, `validation`, `test` e `knowledge`) e salva `models/mini-gpt.json` e `models/doc-store.json`.

### Gerar texto

```powershell
npx tsx cli/mini-gpt/generate.ts
```

## Estrutura do código

| Arquivo | O que faz |
|---|---|
| [src/tensor.ts](src/tensor.ts) | Tensor multidimensional |
| [src/tokenizer.ts](src/tokenizer.ts) | Tokenizador por caractere |
| [src/text-dataset.ts](src/text-dataset.ts), [src/make-windows.ts](src/make-windows.ts) | Splits de texto e janelas (input / próximo token) |
| [src/embeddings.ts](src/embeddings.ts), [src/positional-embeddings.ts](src/positional-embeddings.ts) | Embeddings de token e de posição |
| [src/attention.ts](src/attention.ts) | Self-attention causal |
| [src/dense.ts](src/dense.ts), [src/activation.ts](src/activation.ts) | Camada densa e ativações |
| [src/cel.ts](src/cel.ts) | Cross-entropy, softmax e amostragem |
| [src/adam.ts](src/adam.ts), [src/sgd.ts](src/sgd.ts) | Otimizadores |
| [src/tiny-gpt.ts](src/tiny-gpt.ts) | O modelo (bloco transformer + cabeça de linguagem) |
| [src/train-gpt.ts](src/train-gpt.ts) | Treino, avaliação e geração |
| [src/mini-gpt.ts](src/mini-gpt.ts) | Treino em documentos, salvar e carregar o modelo |
| [src/rag.ts](src/rag.ts) | Base de conhecimento e recuperação de trechos |
| [cli/mini-gpt/](cli/mini-gpt) | Scripts de linha de comando |

Os arquivos `neuron.ts`, `back-propagation.ts`, `finite-difference.ts` e `trainable-mlp.ts` são experimentos anteriores com neurônios e uma MLP pequena.
