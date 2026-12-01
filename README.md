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
npm run demo
```

### Treinar o mini-gpt

```powershell
npm run train:mini-gpt
npm run train:mini-gpt -- --epochs=100
```

Lê os textos de `dataset/mini-gpt/` (`train`, `validation`, `test` e `knowledge`) e salva `models/mini-gpt.json` e `models/doc-store.json`.

### Gerar texto

```powershell
npm run generate:mini-gpt
```

## Como reproduzir

Saídas reais, geradas neste repositório com Node 24 no Windows. O treino é **determinístico**: pesos iniciais e ordem de embaralhamento usam semente fixa (`42`). Retreinar com o mesmo código e os mesmos dados gerou arquivos **idênticos byte a byte** aos de `models/` (verificado com `git status` após o treino).

**1. Instalar**

```powershell
npm install
```

**2. Treinar** (60 épocas no máximo, com parada antecipada; cerca de 4m20s no teste)

```powershell
npm run train:mini-gpt
```

Equivale a `npx tsx cli/mini-gpt/train.ts`. Para mudar o limite de épocas: `npm run train:mini-gpt -- --epochs=100`. Os demais hiperparâmetros (`learningRate: 0.004`, `contextSize: 96`, `dim: 64`) ficam em [cli/mini-gpt/train.ts](cli/mini-gpt/train.ts).

Log de treino (resumido; o log completo está em [logs/train-output.txt](logs/train-output.txt)):

```
TinyGPT
  vocab:    29
  dim:      64
  context:  96
  blocks:   1 (single-head attention + FFN)
  params:   43101
Train examples: 460 (from 23 document sentences)
Epoch 1/60 loss=1.1441
Epoch 2/60 loss=0.2126
Epoch 5/60 loss=0.0393
Epoch 9/60 loss=0.3889
Epoch 12/60 loss=0.0351
Early stop at epoch 12 (loss < 0.06)
Validation loss: 0.0341
Test loss:       0.0341
```

O treino para quando a loss média da época fica abaixo de 0,06 (a partir da época 8). Foi o que aconteceu na época 12, então o checkpoint salvo é o da época 12.

**3. Gerar**

Com `--temperature=0` a geração é gulosa e determinística, então sua saída deve ser igual à abaixo.

```powershell
npm run generate:mini-gpt -- --prompt="attention lets" --temperature=0
```

| Prompt | Saída (`--temperature=0`) |
|---|---|
| `attention lets` | `attention lets each token look at other tokens in the context window.` |
| `acme allows` | `acme allows remote work from home up to three days per week.` |
| `the river bridge` | `the river bridge will open monday when repairs finish.` |
| `pizza is` (fora do corpus) | `pizza is twsh s topritstio a se ong futoke tokens hiddece.` |

Com `--temperature` maior a saída varia entre as paráfrases vistas no treino. Exemplo (temperatura 0,8, aleatório, pode mudar a cada execução): `the river bridge opens on monday after two years of repair.`

## Limitações

- **A validação e o teste não medem generalização.** Em `dataset/mini-gpt/`, os arquivos `validation/documents.txt` e `test/documents.txt` são cópias idênticas de `train/documents.txt` (1247 ids nos três, conforme o log). Por isso `Validation loss` e `Test loss` são só a loss de treino medida de novo.
- **O modelo memoriza as frases do treino.** Ele completa bem prefixos que aparecem no corpus, mas gera lixo fora dele (exemplo `pizza is`, na tabela acima).
- **Corpus minúsculo:** 23 frases (cerca de 1,2 mil caracteres, vocabulário de 29 caracteres), tokenizador por caractere e um único bloco transformer com 43 mil parâmetros. É um projeto didático, não um modelo de conversa.
- **A loss oscila** (por exemplo, sobe de 0,0368 na época 7 para 0,3889 na época 9) por causa do Adam com taxa fixa e um passo por exemplo, sem mini-batch.
- **Não há testes automatizados.** Hoje a verificação é `npm run typecheck` e reproduzir o treino acima.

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
