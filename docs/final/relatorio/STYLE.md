# Estilo do relatório (réplica da "Proposta de trabalho - Processamento de Sinais 2")

Medido a partir do PDF original (pdfTeX/MiKTeX, `pdffonts` + fluxo de conteúdo do PDF) e reproduzido em `relatorio.cls`.
Compile **sempre com pdflatex** (`make`): é a engine do original (fontes Type 1 do Latin Modern e `microtype` com expansion + protrusion).

## Como compilar e onde editar

```
make              # pdflatex + bibtex + pdflatex x2  ->  relatorio.pdf   (latexmk não está instalado)
make clean        # remove auxiliares
make verificacao  # recompila verificacao/replica.pdf (réplica da proposta original, usada na conferência visual)
```

Editar apenas `relatorio.tex` (conteúdo), `referencias.bib` (bibliografia) e a pasta `figuras/` (imagens).
Não mexa em `relatorio.cls` / `relatorio.bst` para manter o visual.

## Fontes e tamanhos (Latin Modern, T1, UTF-8, `babel` brazilian)

| Elemento | Fonte / tamanho | Comando |
|---|---|---|
| Texto | LMRoman10, 10 pt, entrelinha 12,48 pt (12 pt x `\linespread{1.04}`), justificado | normal |
| Título de seção | LMRoman12-Bold, 12 pt (`\large\bfseries`) | `\section` |
| Subseção | LMRoman10-Bold, 10 pt | `\subsection` |
| Subsubseção | LMRoman10 bold itálico | `\subsubsection` |
| Parágrafo com título | negrito, na linha do texto | `\paragraph{Título.}` |
| Cabeçalho | LMRoman7, 7 pt (`\scriptsize`) | automático |
| Nº da página | LMRoman9, 9 pt (`\small`), centralizado | automático |
| Legendas | LMRoman7, 7 pt (`\scriptsize`), centralizadas | `\caption` |
| Código/arquivos em linha | LMMono10 | `\arq{nome-do-arquivo}` (= `\texttt`) |
| Itálico / ênfase | LMRoman10-Italic | `\textit{}` / `\emph{}` |
| Capa: bloco institucional | LMRoman9-Bold, 9 pt | `\instituicao`, `\professor` |
| Capa: título | LMRoman12-Bold ampliada a 17,28 pt (`\LARGE\bfseries`), caixa alta | `\title` |
| Capa: autor | LMRoman12, 12 pt | `\author` |
| Capa: local e data | LMRoman10, 10 pt | `\localcapa`, `\date` |
| Gráfico Gantt | texto de 7 pt (LMRoman7 / LMRoman7-Bold) ampliado x1,426 (≈10 pt efetivos) | `cronograma` |

## Página

- A4, coluna única. Margens: esquerda/direita 2,2 cm (largura de texto 16,6 cm), superior/inferior 2 cm.
- `headheight` 12 pt, `headsep` 25 pt, `footskip` 30 pt. `\raggedbottom`.
- Cabeçalho: texto à esquerda e à direita (7 pt), filete de 0,3 pt abaixo (largura total do texto). Rodapé: só o número da página, centralizado.
- A capa não tem cabeçalho nem número; a numeração começa em 1 na página seguinte.

## Parágrafos e títulos

- Recuo de primeira linha 1,25 cm; o primeiro parágrafo depois de um título e o parágrafo logo após equação (sem linha em branco) não têm recuo.
- Espaço entre parágrafos 0,12 cm (3,414 pt) — por isso o texto tem "respiro" sem linha em branco visível.
- Títulos **sem numeração** (igual ao original). Para numerar (1, 1.1, ...): `\documentclass[numerado]{relatorio}`.
- Distância de linha de base: parágrafo -> título = 22,48 pt; título -> 1a linha do texto = 18,09 pt (via `\@startsection` com antes 4,5 pt, depois 2,2 pt e `\strut` na 1a linha do título, para o topo da página cair a 2 cm).

## Listas

- `itemize`/`enumerate`: `leftmargin` 12,5 pt, marcador `•` (LMMathSymbols10) alinhado à esquerda do texto, `topsep` 0,8 pt, `parsep` 0,12 cm, `itemsep` 0,283 pt (espaço entre itens 3,7 pt; antes/depois da lista 4,2 pt). Linha em branco antes/depois da lista (o parágrafo seguinte é recuado, como no original).

## Figuras, tabelas, referências

- **Figura sem legenda** (como o mapa mental): `\begin{center}\includegraphics[width=0.98\textwidth]{arquivo.png}\end{center}`.
- **Figura com legenda**: `\begin{figure}[h] \centering \includegraphics[width=0.68\textwidth]{amostras.jpg} \caption{Texto} \label{fig:x} \end{figure}`.
  Legenda 7 pt centralizada abaixo da imagem, "Figura N: texto". O original não tem rótulo "Figura N"; para ficar idêntico use `\documentclass[legendasemrotulo]{relatorio}`.
  Referenciar com `Figura~\ref{fig:x}` ou `\autoref{fig:x}`. Imagens ficam em `figuras/` (`\graphicspath` já aponta para lá).
- **Tabela** (o original não tem tabelas; estilo derivado do traço do filete de 0,3 pt): `booktabs` (`\toprule`/`\midrule`/`\bottomrule`, filetes de 0,6/0,3 pt, sem linhas verticais), `\small`, legenda **acima** em 7 pt:
  `\begin{table}[h] \centering \caption{...} \label{tab:x} \small \begin{tabular}{@{}lccc@{}} \toprule ... \bottomrule \end{tabular} \end{table}`.
- **Equação**: `\begin{equation} ... \label{eq:x} \end{equation}` (numeração à direita, `\autoref{eq:x}` -> "Equação 1").
- **Cronograma (pgfgantt)**: `\begin{cronograma}[8] \gantttitle{Semanas}{8} \\ \gantttitlelist{1,...,8}{1} \\ \ganttbar{Tarefa}{ini}{fim} \\ ... \end{cronograma}`.
  Parâmetros embutidos: `x unit=0.64cm`, `y unit chart=0.28cm`, `title height=0.7`, `bar height=.24`, `hgrid`, `vgrid` (pontilhadas), fontes `\scriptsize`; o conjunto é redimensionado para 0,72 `\linewidth` e centralizado.
- **Citações**: `natbib` autor-ano: `\citet{chave}` -> Autor (2026); `\citep{chave}` -> (Autor, 2026). Entradas em `referencias.bib`, estilo `relatorio.bst`
  (derivado de plainnat): `Autor. “Título”. *Periódico*, v. 1, n. 1, p. 10–16, 2026.` — mesmo formato da citação em linha da proposta. A seção "Referências" usa o estilo de título de seção, itens com recuo deslocado de 12,5 pt e 0,12 cm entre itens.

## Capa

Definida por macros no preâmbulo (veja `relatorio.tex`); `\maketitle` posiciona cada linha de base na mesma coordenada do original (a 98,5 pt do topo da folha, etc.).
Linhas do bloco institucional e do título separadas por `\\` (o título usa uma quebra maior após a 1a linha, como no original).
Cabeçalho corrente: `\cabecalhoesq{...}` / `\cabecalhodir{...}`.

## Verificação visual (pasta `verificacao/`)

`replica.tex` recompõe a proposta original (mesmos textos, com as 2 mudanças pedidas na capa e no cabeçalho esquerdo) com `relatorio.cls`.
`comparacao-*.png`: original (esquerda) x réplica (direita), renderizados a 150 dpi.

- Posições de linha de base e extensões x de **todas** as linhas das páginas de corpo: diferença <= 0,05 pt (exceto o texto trocado do cabeçalho).
- Mesmo conjunto de fontes embutidas (LMRoman7/9/10/12, Bold e Italic, LMMono10, LMMathSymbols10).
- Diferença de pixels (150 dpi, limiar 40/255): corpo = 69 e 60 pixels em ~2,2 Mpx (anti-aliasing sub-pixel) além do texto do cabeçalho; capa = só as linhas cujo texto mudou (instituição, data) e 1a linha do título (0,37 pt de deslocamento por protrusão).

### Diferenças residuais conhecidas

1. Cabeçalho esquerdo, linhas "UNIVERSIDADE ... / UFCIRJ" e data da capa: mudaram de propósito.
2. 1a linha do título da capa: 0,37 pt mais à esquerda que no original (o original usa protrusão de margem; a capa aqui usa `\hbox` centralizado). Demais linhas da capa: <= 0,2 pt.
3. Legendas saem com "Figura N:" por padrão (o original não tem rótulo); `[legendasemrotulo]` remove.
4. Seções são numeradas só com `[numerado]` (padrão = sem número, como o original).
5. Tabelas, equações e bibliografia não existem no original; o estilo foi derivado (fontes/filetes) e não pôde ser conferido pixel a pixel.
6. Espaçamentos de listas e de figura+legenda foram calibrados empiricamente para reproduzir as posições medidas (não derivam de valores "redondos" do LaTeX); funcionam como no original quando o contexto é o mesmo (lista após parágrafo, figura `[h]` seguida de título de seção). Em outros contextos podem variar alguns décimos de ponto.
7. A página 3 do original só comporta o gráfico por encolhimento da cola do `center`; a classe reproduz isso, mas em relatórios novos o LaTeX decide a quebra de página normalmente (pode empurrar o cronograma para a página seguinte).
