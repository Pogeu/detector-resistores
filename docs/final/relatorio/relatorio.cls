%% relatorio.cls
%% Classe LaTeX para relatorios tecnicos, reproduzindo o estilo visual da
%% "Proposta de trabalho - Processamento de Sinais 2" (pdfLaTeX, 10 pt, A4).
%%
%% Compilar SEMPRE com pdflatex (mesma engine do documento original: fontes
%% Latin Modern Type 1 + microtype com expansion/protrusion).
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{relatorio}[2026/12/10 v1.0 Relatorio tecnico (estilo da Proposta PS2)]

%% ------------------------------------------------------------------ opcoes
\newif\if@rel@numerado      \@rel@numeradofalse
\newif\if@rel@rotulo        \@rel@rotulotrue
\DeclareOption{numerado}{\@rel@numeradotrue}          % secoes numeradas (1, 1.1, ...)
\DeclareOption{legendasemrotulo}{\@rel@rotulofalse}   % legenda sem "Figura N:" (como no original)
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[10pt,a4paper]{article}

%% ------------------------------------------------------------------ pacotes
\RequirePackage[T1]{fontenc}
\RequirePackage[utf8]{inputenc}
\RequirePackage{lmodern}                 % Latin Modern (LMRoman10/12/9/7, LMMono10)
\RequirePackage[brazilian]{babel}
\RequirePackage[a4paper,
  left=2.2cm,right=2.2cm,top=2cm,bottom=2cm,
  headheight=12pt,headsep=25pt,footskip=30pt]{geometry}
\RequirePackage{microtype}               % padroes: expansion + protrusion
\RequirePackage{amsmath,amssymb}
\RequirePackage{graphicx}
\RequirePackage{xcolor}
\RequirePackage{array}
\RequirePackage{booktabs}
\RequirePackage{enumitem}
\RequirePackage{caption}
\RequirePackage{fancyhdr}
\RequirePackage{pgfgantt}
\RequirePackage{etoolbox}
\RequirePackage[authoryear,round,comma]{natbib}
\RequirePackage[hidelinks]{hyperref}

%% -------------------------------------------------------- texto e paragrafos
\linespread{1.04}                         % entrelinha 12,48 pt (10/12 x 1,04)
\setlength{\parindent}{1.25cm}
\setlength{\parskip}{0.12cm}              % 3,414 pt entre paragrafos
\raggedbottom

%% ------------------------------------------------------- cabecalho e rodape
\newcommand{\cabecalhoesq}[1]{\gdef\@rel@hl{#1}}
\newcommand{\cabecalhodir}[1]{\gdef\@rel@hr{#1}}
\cabecalhoesq{Relat\'orio final - Processamento de Sinais 2}
\cabecalhodir{}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\scriptsize\@rel@hl}
\fancyhead[R]{\scriptsize\@rel@hr}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\renewcommand{\footrulewidth}{0pt}
\fancypagestyle{plain}{%
  \fancyhf{}%
  \fancyhead[L]{\scriptsize\@rel@hl}%
  \fancyhead[R]{\scriptsize\@rel@hr}%
  \fancyfoot[C]{\small\thepage}%
  \renewcommand{\headrulewidth}{0.3pt}}

%% ---------------------------------------------------------------- secoes
\if@rel@numerado
  \setcounter{secnumdepth}{3}
\else
  \setcounter{secnumdepth}{0}
\fi
\renewcommand\section{\@startsection{section}{1}{\z@}%
  {-4.5pt}{2.2pt}{\normalfont\large\bfseries}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}%
  {-4.5pt}{2.2pt}{\normalfont\normalsize\bfseries}}
\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}%
  {-4.5pt}{2.2pt}{\normalfont\normalsize\bfseries\itshape}}
\renewcommand\paragraph{\@startsection{paragraph}{4}{\z@}%
  {3.25ex \@plus1ex \@minus.2ex}{-1em}{\normalfont\normalsize\bfseries}}
\renewcommand\thesection{\arabic{section}}
\renewcommand\thesubsection{\thesection.\arabic{subsection}}
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}}
\def\@seccntformat#1{\csname the#1\endcsname\quad}
%% \strut dentro do paragrafo do titulo (altura da 1a linha = 0,7 x entrelinha do \large)
\def\@hangfrom#1{\setbox\@tempboxa\hbox{{#1}}\hangindent\wd\@tempboxa
  \noindent\box\@tempboxa\strut}

%% ------------------------------------------------------------ listas (bullets)
\setlist[itemize]{leftmargin=12.5pt,labelsep=5pt,
  topsep=0.8pt,partopsep=0pt,parsep=0.12cm,itemsep=0.283pt}
\setlist[enumerate]{leftmargin=12.5pt,labelsep=5pt,
  topsep=0.8pt,partopsep=0pt,parsep=0.12cm,itemsep=0.283pt}

%% -------------------------------------------------- figuras, tabelas, legendas
\setlength{\intextsep}{4.71pt}
\setlength{\textfloatsep}{12pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\captionsetup{font=scriptsize,justification=centering,singlelinecheck=false,strut=no,labelsep=colon,
  skip=6.231pt,belowskip=0.386pt,position=below}
\if@rel@rotulo\else\captionsetup{labelformat=empty}\fi
\captionsetup[table]{position=above,skip=4pt}
\renewcommand{\arraystretch}{1.1}
\setlength{\heavyrulewidth}{0.6pt}
\setlength{\lightrulewidth}{0.3pt}
\setlength{\cmidrulewidth}{0.3pt}

%% Lista de referencias (natbib): espaco entre itens = parskip; recuo deslocado = recuo das listas
\AtBeginDocument{\setlength{\bibsep}{0.12cm}\setlength{\bibhang}{12.5pt}}

%% Macro para nomes de arquivos/codigo em linha (LMMono10)
\newcommand{\arq}[1]{\texttt{#1}}

%% ------------------------------------------------------------- cronograma
%% \begin{cronograma}[N semanas] ... comandos pgfgantt ... \end{cronograma}
\ganttset{x unit=0.64cm,y unit chart=0.28cm,title height=0.7,bar height=.24,
  hgrid,vgrid,title label font=\bfseries\scriptsize,bar label font=\scriptsize}
\newsavebox{\@rel@ganttbox}
\newenvironment{cronograma}[1][8]
  {\begin{lrbox}{\@rel@ganttbox}%
   \begin{ganttchart}{1}{#1}}
  {\end{ganttchart}\end{lrbox}%
   \begin{center}\resizebox{0.72\linewidth}{!}{\usebox{\@rel@ganttbox}}\end{center}}

%% ------------------------------------------------------------------ capa
\newcommand{\instituicao}[1]{\gdef\@rel@inst{#1}}   % linhas separadas por \\ (negrito, 9 pt)
\newcommand{\professor}[1]{\gdef\@rel@prof{#1}}
\newcommand{\localcapa}[1]{\gdef\@rel@local{#1}}
\instituicao{}\professor{}\localcapa{}
\def\@rel@line#1#2#3{%                       % #1 distancia entre linhas de base, #2 fonte, #3 texto
  \baselineskip=#1\relax \lineskiplimit=-\maxdimen \lineskip=\z@
  \setbox\z@\hbox to\hsize{\hss{#2 \ignorespaces #3\unskip\ }\hss}%  % espaco final como no original (linha deslocada meio espaco p/ a esquerda)
  \ht\z@=10bp \dp\z@=\z@ \box\z@}
%% laco sobre texto separado por \\ :
%% \@rel@each{dist. linha 1}{dist. linha 2}{dist. demais}{fonte}{texto}
\long\def\@rel@each#1#2#3#4#5{\expandafter\@rel@eachx\expandafter{#5}{#1}{#2}{#3}{#4}}
\long\def\@rel@eachx#1#2#3#4#5{\@rel@eachloop{#2}{#3}{#4}{#5}#1\\\@nil}
\long\def\@rel@eachloop#1#2#3#4#5\\#6\@nil{%
  \@rel@line{#1}{#4}{#5}%
  \ifblank{#6}{}{\@rel@eachloop{#2}{#3}{#3}{#4}#6\@nil}}

\renewcommand{\maketitle}{%
  \hypersetup{pageanchor=false}%              % evita ancora "page.1" duplicada (capa = pagina 0)
  \begin{titlepage}%
  \thispagestyle{empty}%
  \vbox{%
    \kern 31.769bp                            % 1a linha de base a 98,46 bp do topo da folha
    \@rel@each{0bp}{13.39bp}{13.39bp}{\small\bfseries}{\@rel@inst}%
    \@rel@line{14.425bp}{\small\bfseries}{\@rel@prof}%
    \@rel@each{198.081bp}{26.78bp}{16.418bp}{\LARGE\bfseries}{\@title}%
    \@rel@line{187.719bp}{\large}{\@author}%
    \@rel@line{187.72bp}{\normalsize}{\@rel@local}%
    \@rel@line{15.422bp}{\normalsize}{\@date}%
  }%
  \end{titlepage}%
  \hypersetup{pageanchor=true}%
  \global\let\maketitle\relax}

\pdfstringdefDisableCommands{\def\\{ }}    % "\\" do titulo vira espaco nos metadados do PDF
\AtBeginDocument{%
  \hypersetup{pdftitle={\@title},pdfauthor={\@author}}}
\endinput
