# Notebooks executados

- Preserve as saídas reais dos notebooks nos próprios arquivos `.ipynb` e envie os notebooks executados à branch de trabalho no Git remoto.
- Informe falhas e dependências ausentes; não associe saídas antigas a células cujo código foi alterado.
- Antes de publicar saídas, retire credenciais e dados privados. Dados originais e pesos permanecem fora do Git, conforme a documentação do projeto.
- Em testes com câmera conectada a este computador, prefira a GPU local quando disponível. Preserve os pesos locais em `data/results/camera-local/`; mantenha treinos pesados na pedrogpu, conforme as instruções do usuário.
- Não publique quadros da câmera nem imagens privadas nos notebooks ou no Git; registre somente resultados que possam ser compartilhados.
